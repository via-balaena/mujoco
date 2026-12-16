// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Passive forces (`mj_passive`), joint/DOF/flex/tendon spring-dampers (`mj_springdamper`),
//! gravity compensation (`mj_gravcomp`), fluid models (`mj_fluid`), passive adhesion, and
//! potential/kinetic energy (`mj_energyPos`, `mj_energyVel`).

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::similar_names,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{
    DisableFlags, EnableFlags, GeomType, JointType, MJ_MINVAL, MJ_NFLUID, MJ_NPOLY, MJ_PI,
    MjContact, MjData, MjModel, MjSize, ObjType, Real, SleepState,
};

use crate::core_util::{
    JacSumScratch, MJ_MAX_FLEX_INTERP_W, MJ_ROD_HINGE_SIZE, MJ_SHELL_BEND_SIZE, actuator_damping,
    contact_body_weight, flex_body_simple, flex_cage_edge_num, flex_cage_elem_num, flex_dphi,
    flex_gather_state, flex_gather_with_scratch, flex_has_stiffness, flex_node_gather,
    flex_node_scatter, flex_phi, flex_scatter_with_scratch, geom_semi_axes, is_sparse, is_zero,
    jac_dif_pair, jac_sum_with_scratch, model_disabled, model_enabled, object_velocity, poly_force,
    poly_potential, read_fluid_geom_interaction, rod_chain_twist_jnt, rod_clamped_ends,
    rod_has_twist, tendon_spring_damper, wrap_angle,
};
use crate::flex_util::{
    FlexCageTopoScratch, RodScratch, dihedral_angle_grad, flex_cage_edge_len0,
    flex_cage_topo_model_into, flex_hessian, flex_hessian_mul,
    rod_chain_into_qfrc_spring_with_scratch, rod_chain_with_scratch, rod_contact_jac,
    rod_energy_with_scratch, rod_hinge, rod_hinge_vert, rod_hinge_weights, rod_pair, rod_pair_prm,
    rod_pair_weights, rod_single_kb0, snh_cubic, snh_volume, stretch_edge_vectors, stretch_force,
    stretch_tension3, stretch_tension6,
};
use crate::math::{
    add, add_scl3, add_to, add_to_scl, dot, dot3, mju_max, mju_min, mul_mat_mat, mul_mat_t_vec3,
    mul_mat_vec, mul_mat_vec3, norm3, normalize4, scl, scl_in_place, scl3, sub_from3, sub3, zero,
    zero_ind,
};
use crate::scratch::{SLOT_PASSIVE, reuse_fill, reuse_zero, with_slot};
use crate::sleep::{sleep_state_or_awake, tendon_sleep_state};
use crate::spatial::{cross, mat_2_rot, neg_quat, rot_vec_quat, sub_quat, transform_spatial};
use crate::support::{apply_ft, mul_m};

#[derive(Default)]
struct PassiveScratch {
    xpos_g: Vec<Real>,
    vel_g: Vec<Real>,
    frc_g: Vec<Real>,
    dmp_g: Vec<Real>,
    xpos_e: Vec<Real>,
    vel_e: Vec<Real>,
    xpos0_e: Vec<Real>,
    displ_e: Vec<Real>,
    frc_e: Vec<Real>,
    dmp_e: Vec<Real>,
    gindices: Vec<usize>,
    cage_topo: FlexCageTopoScratch,
    cage_xpos: Vec<Real>,
    cage_deformed: Vec<Real>,
    cage_vel: Vec<Real>,
    cage_ref: Vec<Real>,
    vvel: Vec<Real>,
    frc: Vec<Real>,
    dmp: Vec<Real>,
    dtheta: Vec<Real>,
    dtheta_dot: Vec<Real>,
    tau_spring: Vec<Real>,
    tau_damp: Vec<Real>,
    grads: Vec<[[Real; 3]; 4]>,
    valid: Vec<bool>,
    wd_chain: Vec<Real>,
    edge_dsq: Vec<Real>,
    edge_damp: Vec<Real>,
    node_buf: Vec<Real>,
    rod: RodScratch,
    adh_jac: Vec<Real>,
    adh_jacdif: Vec<Real>,
    adh_jac1p: Vec<Real>,
    adh_jac2p: Vec<Real>,
    adh_qfrc: Vec<Real>,
    adh_chain: Vec<i32>,
    jac_sum: JacSumScratch,
    energy_vec: Vec<Real>,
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
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn real_to_usize(x: Real) -> usize {
    if x > 0.0 { x as usize } else { 0 }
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
#[allow(clippy::cast_sign_loss)]
fn add_ind(res: &mut [Real], vec1: &[Real], vec2: &[Real], ind: &[i32]) {
    for &i in ind {
        let k = i as usize;
        res[k] = vec1[k] + vec2[k];
    }
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn add_to_ind(res: &mut [Real], vec: &[Real], ind: &[i32]) {
    for &i in ind {
        let k = i as usize;
        res[k] += vec[k];
    }
}

// ------------------------------ Flex interpolation cell helpers ------------------------------

pub(crate) fn def_gradient(res: &mut [Real; 9], p: &[Real; 3], dof: &[Real], order: i32) {
    *res = [0.0; 9];
    if order == 1 {
        const DP: [Real; 2] = [-1.0, 1.0];
        let p0 = [1.0 - p[0], p[0]];
        let p1 = [1.0 - p[1], p[1]];
        let p2 = [1.0 - p[2], p[2]];
        let mut node = 0_usize;
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let g0 = DP[i] * p1[j] * p2[k];
                    let g1 = p0[i] * DP[j] * p2[k];
                    let g2 = p0[i] * p1[j] * DP[k];
                    let x = &dof[3 * node..3 * node + 3];
                    res[0] += x[0] * g0;
                    res[1] += x[0] * g1;
                    res[2] += x[0] * g2;
                    res[3] += x[1] * g0;
                    res[4] += x[1] * g1;
                    res[5] += x[1] * g2;
                    res[6] += x[2] * g0;
                    res[7] += x[2] * g1;
                    res[8] += x[2] * g2;
                    node += 1;
                }
            }
        }
        return;
    }

    let order_u = idx(order);
    let mut node = 0_usize;
    for i in 0..=order_u {
        for j in 0..=order_u {
            for k in 0..=order_u {
                let g0 =
                    flex_dphi(p[0], i, order) * flex_phi(p[1], j, order) * flex_phi(p[2], k, order);
                let g1 =
                    flex_phi(p[0], i, order) * flex_dphi(p[1], j, order) * flex_phi(p[2], k, order);
                let g2 =
                    flex_phi(p[0], i, order) * flex_phi(p[1], j, order) * flex_dphi(p[2], k, order);
                let x = &dof[3 * node..3 * node + 3];
                res[0] += x[0] * g0;
                res[1] += x[0] * g1;
                res[2] += x[0] * g2;
                res[3] += x[1] * g0;
                res[4] += x[1] * g1;
                res[5] += x[1] * g2;
                res[6] += x[2] * g0;
                res[7] += x[2] * g1;
                res[8] += x[2] * g2;
                node += 1;
            }
        }
    }
}

fn flex_interp_rotation(
    order: i32,
    xpos_c: &[Real],
    dref: &[Real; 3],
    local: &[Real; 3],
) -> [Real; 4] {
    let mut mat = [0.0 as Real; 9];
    if order > 0 {
        def_gradient(&mut mat, local, xpos_c, order);
        for col in 0..3 {
            if dref[col] > MJ_MINVAL {
                let inv = 1.0 / dref[col];
                mat[col] *= inv;
                mat[3 + col] *= inv;
                mat[6 + col] *= inv;
            }
        }
    } else {
        mat[0] = 1.0;
        mat[4] = 1.0;
        mat[8] = 1.0;
    }

    let mut quat: [Real; 4] = [1.0, 0.0, 0.0, 0.0];
    let _ = mat_2_rot(&mut quat, &mat);
    neg_quat(&quat)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn flex_gather_cell_state(
    order: i32,
    cy: usize,
    cz: usize,
    ci: usize,
    cj: usize,
    ck: usize,
    xpos_g: &[Real],
    vel_g: Option<&[Real]>,
    xpos0_g: &[Real],
    xpos_c: &mut [Real],
    mut vel_c: Option<&mut [Real]>,
    xpos0_c: &mut [Real],
    nodeindices: &mut [usize],
) -> [Real; 4] {
    let order_u = idx(order);
    let ny_g = cy * order_u + 1;
    let nz_g = cz * order_u + 1;

    let mut local = 0_usize;
    for li in 0..=order_u {
        for lj in 0..=order_u {
            for lk in 0..=order_u {
                let gi = ci * order_u + li;
                let gj = cj * order_u + lj;
                let gk = ck * order_u + lk;
                let gidx = gi * ny_g * nz_g + gj * nz_g + gk;

                xpos_c[3 * local..3 * local + 3].copy_from_slice(&xpos_g[3 * gidx..3 * gidx + 3]);
                if let (Some(vc), Some(vg)) = (vel_c.as_deref_mut(), vel_g) {
                    vc[3 * local..3 * local + 3].copy_from_slice(&vg[3 * gidx..3 * gidx + 3]);
                }
                xpos0_c[3 * local..3 * local + 3].copy_from_slice(&xpos0_g[3 * gidx..3 * gidx + 3]);
                nodeindices[local] = gidx;
                local += 1;
            }
        }
    }

    let p: [Real; 3] = [0.5, 0.5, 0.5];
    let dref = if order > 0 {
        let gidx0 = (ci * order_u) * ny_g * nz_g + (cj * order_u) * nz_g + (ck * order_u);
        let gidx1 =
            ((ci + 1) * order_u) * ny_g * nz_g + ((cj + 1) * order_u) * nz_g + ((ck + 1) * order_u);
        sub3(&slice3(xpos0_g, 3 * gidx1), &slice3(xpos0_g, 3 * gidx0))
    } else {
        [1.0, 1.0, 1.0]
    };
    flex_interp_rotation(order, xpos_c, &dref, &p)
}

// ------------------------------ Flex passive force stages ------------------------------

#[allow(clippy::too_many_lines)]
fn flex_passive_interp(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    enbl_spring: bool,
    mut enbl_damper: bool,
    sc: &mut PassiveScratch,
) {
    if model.flex_edgeequality[f] == 3 || !flex_has_stiffness(model, f) {
        return;
    }
    enbl_damper = enbl_damper && (model.flex_damping[f] != 0.0);
    if !enbl_spring && !enbl_damper {
        return;
    }

    let order = model.flex_interp[f];
    if order <= 0 {
        return;
    }

    let k_adr = idx(model.flex_stiffnessadr[f]);
    let k = &model.flex_stiffness[k_adr..];
    let nodenum = idx(model.flex_nodenum[f]);
    let nadr = idx(model.flex_nodeadr[f]);

    let cx = idx(model.flex_cellnum[3 * f]);
    let cy = idx(model.flex_cellnum[3 * f + 1]);
    let cz = idx(model.flex_cellnum[3 * f + 2]);
    let order_u = idx(order);
    let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
    let nelem_fe = cx * cy * cz;

    reuse_zero(&mut sc.xpos_g, 3 * nodenum);
    reuse_zero(&mut sc.vel_g, 3 * nodenum);
    reuse_zero(&mut sc.frc_g, 3 * nodenum);
    reuse_zero(&mut sc.dmp_g, 3 * nodenum);

    flex_gather_state(
        model,
        data,
        f,
        &mut sc.xpos_g,
        if enbl_damper {
            Some(&mut sc.vel_g)
        } else {
            None
        },
    );

    let xpos0 = &model.flex_node0[3 * nadr..3 * (nadr + nodenum)];
    let bodyid = &model.flex_nodebodyid[nadr..nadr + nodenum];

    reuse_zero(&mut sc.xpos_e, 3 * npe);
    reuse_zero(&mut sc.vel_e, 3 * npe);
    reuse_zero(&mut sc.xpos0_e, 3 * npe);
    reuse_zero(&mut sc.displ_e, 3 * npe);
    reuse_zero(&mut sc.frc_e, 3 * npe);
    reuse_zero(&mut sc.dmp_e, 3 * npe);
    reuse_zero(&mut sc.gindices, npe);

    let elem_stride = 9 * npe * npe;
    for fe in 0..nelem_fe {
        let k_elem = &k[fe * elem_stride..(fe + 1) * elem_stride];
        if k_elem[0] == 0.0 {
            continue;
        }

        let ci = fe / (cy * cz);
        let cj = (fe / cz) % cy;
        let ck = fe % cz;
        let mut quat = flex_gather_cell_state(
            order,
            cy,
            cz,
            ci,
            cj,
            ck,
            &sc.xpos_g,
            if enbl_damper { Some(&sc.vel_g) } else { None },
            xpos0,
            &mut sc.xpos_e,
            if enbl_damper {
                Some(&mut sc.vel_e)
            } else {
                None
            },
            &mut sc.xpos0_e,
            &mut sc.gindices,
        );

        if enbl_spring {
            for n in 0..npe {
                let v = slice3(&sc.xpos_e, 3 * n);
                let rot = rot_vec_quat(&v, &quat);
                sc.xpos_e[3 * n..3 * n + 3].copy_from_slice(&rot);
            }
        }
        if enbl_damper {
            for n in 0..npe {
                let v = slice3(&sc.vel_e, 3 * n);
                let rot = rot_vec_quat(&v, &quat);
                sc.vel_e[3 * n..3 * n + 3].copy_from_slice(&rot);
            }
        }

        for n in 0..npe {
            let disp = add_scl3(
                &slice3(&sc.xpos_e, 3 * n),
                &slice3(&sc.xpos0_e, 3 * n),
                -1.0,
            );
            sc.displ_e[3 * n..3 * n + 3].copy_from_slice(&disp);
        }

        if let Ok(padr) = usize::try_from(model.flex_plasticadr[f]) {
            let sp = &data.plastic[padr + 6 * fe..padr + 6 * fe + 6];
            let base0 = slice3(&sc.xpos0_e, 0);
            for n in 0..npe {
                let dx0 = sub3(&slice3(&sc.xpos0_e, 3 * n), &base0);
                sc.displ_e[3 * n] -= sp[0] * dx0[0] + sp[3] * dx0[1] / 2.0 + sp[4] * dx0[2] / 2.0;
                sc.displ_e[3 * n + 1] -=
                    sp[3] * dx0[0] / 2.0 + sp[1] * dx0[1] + sp[5] * dx0[2] / 2.0;
                sc.displ_e[3 * n + 2] -=
                    sp[4] * dx0[0] / 2.0 + sp[5] * dx0[1] / 2.0 + sp[2] * dx0[2];
            }
        }

        if enbl_spring {
            mul_mat_vec(&mut sc.frc_e, k_elem, &sc.displ_e, 3 * npe, 3 * npe);
        }
        if enbl_damper {
            mul_mat_vec(&mut sc.dmp_e, k_elem, &sc.vel_e, 3 * npe, 3 * npe);
        }

        quat = neg_quat(&quat);
        for n in 0..npe {
            let gidx = sc.gindices[n];
            if enbl_spring {
                let qfrc = rot_vec_quat(&slice3(&sc.frc_e, 3 * n), &quat);
                sc.frc_g[3 * gidx] += qfrc[0];
                sc.frc_g[3 * gidx + 1] += qfrc[1];
                sc.frc_g[3 * gidx + 2] += qfrc[2];
            }
            if enbl_damper {
                let qdmp = rot_vec_quat(&slice3(&sc.dmp_e, 3 * n), &quat);
                sc.dmp_g[3 * gidx] += qdmp[0];
                sc.dmp_g[3 * gidx + 1] += qdmp[1];
                sc.dmp_g[3 * gidx + 2] += qdmp[2];
            }
        }
    }

    let damp_coef = model.flex_damping[f];
    let mut qfrc_spring = core::mem::take(&mut data.qfrc_spring);
    let mut qfrc_damper = core::mem::take(&mut data.qfrc_damper);

    for i in 0..nodenum {
        let d_scaled = scl3(&slice3(&sc.dmp_g, 3 * i), damp_coef);
        sc.dmp_g[3 * i..3 * i + 3].copy_from_slice(&d_scaled);

        let bid = idx(bodyid[i]);
        let nidx = i + nadr;
        let fast_path = model.body_dofnum[bid] == 3
            && flex_body_simple(model, bid)
            && (model.flex_centered[f]
                || (model.flex_node[3 * nidx] == 0.0
                    && model.flex_node[3 * nidx + 1] == 0.0
                    && model.flex_node[3 * nidx + 2] == 0.0));

        if fast_path {
            let xmat = slice9(&data.xmat, 9 * bid);
            let dadr = idx(model.body_dofadr[bid]);
            if enbl_spring {
                let qfrc_loc = mul_mat_t_vec3(&xmat, &slice3(&sc.frc_g, 3 * i));
                qfrc_spring[dadr] += qfrc_loc[0];
                qfrc_spring[dadr + 1] += qfrc_loc[1];
                qfrc_spring[dadr + 2] += qfrc_loc[2];
            }
            if enbl_damper {
                let qdmp_loc = mul_mat_t_vec3(&xmat, &slice3(&sc.dmp_g, 3 * i));
                qfrc_damper[dadr] += qdmp_loc[0];
                qfrc_damper[dadr + 1] += qdmp_loc[1];
                qfrc_damper[dadr + 2] += qdmp_loc[2];
            }
        } else {
            let pt = slice3(&sc.xpos_g, 3 * i);
            if enbl_spring {
                let f_vec = slice3(&sc.frc_g, 3 * i);
                let _ = apply_ft(model, data, Some(&f_vec), None, &pt, bid, &mut qfrc_spring);
            }
            if enbl_damper {
                let d_vec = slice3(&sc.dmp_g, 3 * i);
                let _ = apply_ft(model, data, Some(&d_vec), None, &pt, bid, &mut qfrc_damper);
            }
        }
    }

    data.qfrc_spring = qfrc_spring;
    data.qfrc_damper = qfrc_damper;
}

#[allow(clippy::too_many_lines)]
fn flex_passive_bend(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    enbl_spring: bool,
    mut enbl_damper: bool,
    sc: &mut PassiveScratch,
) {
    let is_cage = model.flex_interp[f] < 0;
    if !is_cage && model.flex_dim[f] != 2 {
        return;
    }

    let Ok(bendingadr) = usize::try_from(model.flex_bendingadr[f]) else {
        return;
    };
    let damp = if enbl_damper {
        model.flex_damping[f]
    } else {
        0.0
    };
    enbl_damper = damp != 0.0;
    if !enbl_spring && !enbl_damper {
        return;
    }

    let vertnum = if is_cage {
        idx(model.flex_nodenum[f])
    } else {
        idx(model.flex_vertnum[f])
    };
    let edgenum = if is_cage {
        flex_cage_edge_num(model, f)
    } else {
        idx(model.flex_edgenum[f])
    };
    let elemnum = if is_cage {
        flex_cage_elem_num(model, f)
    } else {
        idx(model.flex_elemnum[f])
    };

    let b = &model.flex_bending[bendingadr..];
    let m_base = &b[edgenum..];
    let bend_plastic_adr = if model.flex_plasticadr[f] >= 0 && (model.flex_plasticmode[f] & 1) != 0
    {
        let stretch_pnum = if (model.flex_plasticmode[f] & 2) != 0 {
            3 * elemnum
        } else {
            0
        };
        Some(idx(model.flex_plasticadr[f]) + stretch_pnum)
    } else {
        None
    };

    let (fedge, fflap, eedges): (&[i32], &[i32], &[i32]) = if is_cage {
        flex_cage_topo_model_into(model, f, true, &mut sc.cage_topo);
        (
            &sc.cage_topo.topo.edge,
            &sc.cage_topo.topo.edgeflap,
            &sc.cage_topo.topo.elemedge,
        )
    } else {
        let edge_adr = idx(model.flex_edgeadr[f]);
        let elemedge_adr = idx(model.flex_elemedgeadr[f]);
        (
            &model.flex_edge[2 * edge_adr..2 * (edge_adr + edgenum)],
            &model.flex_edgeflap[2 * edge_adr..2 * (edge_adr + edgenum)],
            &model.flex_elemedge[elemedge_adr..elemedge_adr + 3 * elemnum],
        )
    };

    let xpos: &[Real] = if is_cage {
        reuse_zero(&mut sc.cage_xpos, 3 * vertnum);
        flex_gather_state(model, data, f, &mut sc.cage_xpos, None);
        &sc.cage_xpos
    } else {
        let vadr = idx(model.flex_vertadr[f]);
        &data.flexvert_xpos[3 * vadr..3 * (vadr + vertnum)]
    };

    if enbl_damper {
        reuse_zero(&mut sc.vvel, 3 * vertnum);
        if is_cage {
            flex_node_gather(model, data, f, &mut sc.vvel, &data.qvel);
        } else {
            flex_gather_with_scratch(model, data, f, &mut sc.vvel, &data.qvel, &mut sc.node_buf);
        }
    }

    if enbl_spring {
        reuse_zero(&mut sc.frc, 3 * vertnum);
        reuse_zero(&mut sc.dtheta, edgenum);
        reuse_zero(&mut sc.tau_spring, edgenum);
    }
    if enbl_damper {
        reuse_zero(&mut sc.dmp, 3 * vertnum);
        reuse_zero(&mut sc.dtheta_dot, edgenum);
        reuse_zero(&mut sc.tau_damp, edgenum);
    }
    reuse_fill(&mut sc.grads, edgenum, [[0.0 as Real; 3]; 4]);
    reuse_fill(&mut sc.valid, edgenum, false);

    // Pass 1: dihedral angles, angle rates, and vertex gradients per interior edge.
    for e in 0..edgenum {
        if fflap[2 * e + 1] == -1 {
            continue;
        }
        let v = [
            idx(fedge[2 * e]),
            idx(fedge[2 * e + 1]),
            idx(fflap[2 * e]),
            idx(fflap[2 * e + 1]),
        ];
        let mut grad = [[0.0 as Real; 3]; 4];
        let Some(theta) = dihedral_angle_grad(
            &slice3(xpos, 3 * v[0]),
            &slice3(xpos, 3 * v[1]),
            &slice3(xpos, 3 * v[2]),
            &slice3(xpos, 3 * v[3]),
            &mut grad,
        ) else {
            continue;
        };
        sc.valid[e] = true;
        sc.grads[e] = grad;
        if enbl_spring {
            let ref_angle = b[e] + bend_plastic_adr.map_or(0.0, |padr| data.plastic[padr + e]);
            sc.dtheta[e] = wrap_angle(theta - ref_angle);
        }
        if enbl_damper {
            let mut rate: Real = 0.0;
            for i in 0..4 {
                rate += dot3(&grad[i], &slice3(&sc.vvel, 3 * v[i]));
            }
            sc.dtheta_dot[e] = rate;
        }
    }

    // Pass 2: accumulate edge torques tau_e += (M_T * q_T)_k per triangle.
    for t in 0..elemnum {
        let mt = &m_base[MJ_SHELL_BEND_SIZE * t..MJ_SHELL_BEND_SIZE * (t + 1)];
        let e0 = idx(eedges[3 * t]);
        let e1 = idx(eedges[3 * t + 1]);
        let e2 = idx(eedges[3 * t + 2]);
        if enbl_spring {
            let (q0, q1, q2) = (sc.dtheta[e0], sc.dtheta[e1], sc.dtheta[e2]);
            sc.tau_spring[e0] += mt[0] * q0 + mt[1] * q1 + mt[2] * q2;
            sc.tau_spring[e1] += mt[1] * q0 + mt[3] * q1 + mt[4] * q2;
            sc.tau_spring[e2] += mt[2] * q0 + mt[4] * q1 + mt[5] * q2;
        }
        if enbl_damper {
            let (r0, r1, r2) = (sc.dtheta_dot[e0], sc.dtheta_dot[e1], sc.dtheta_dot[e2]);
            sc.tau_damp[e0] += mt[0] * r0 + mt[1] * r1 + mt[2] * r2;
            sc.tau_damp[e1] += mt[1] * r0 + mt[3] * r1 + mt[4] * r2;
            sc.tau_damp[e2] += mt[2] * r0 + mt[4] * r1 + mt[5] * r2;
        }
    }

    // Pass 3: scatter edge torques to the 4 flap vertices.
    for e in 0..edgenum {
        if !sc.valid[e] {
            continue;
        }
        let v = [
            idx(fedge[2 * e]),
            idx(fedge[2 * e + 1]),
            idx(fflap[2 * e]),
            idx(fflap[2 * e + 1]),
        ];
        let g = &sc.grads[e];
        if enbl_spring && sc.tau_spring[e] != 0.0 {
            let ts = sc.tau_spring[e];
            for i in 0..4 {
                sc.frc[3 * v[i]] += g[i][0] * ts;
                sc.frc[3 * v[i] + 1] += g[i][1] * ts;
                sc.frc[3 * v[i] + 2] += g[i][2] * ts;
            }
        }
        if enbl_damper && sc.tau_damp[e] != 0.0 {
            let td = sc.tau_damp[e];
            for i in 0..4 {
                sc.dmp[3 * v[i]] += g[i][0] * td;
                sc.dmp[3 * v[i] + 1] += g[i][1] * td;
                sc.dmp[3 * v[i] + 2] += g[i][2] * td;
            }
        }
    }

    if enbl_spring {
        let mut qfrc_spring = core::mem::take(&mut data.qfrc_spring);
        if is_cage {
            flex_node_scatter(model, data, f, &mut qfrc_spring, &sc.frc, -1.0);
        } else {
            flex_scatter_with_scratch(
                model,
                data,
                f,
                &mut qfrc_spring,
                &sc.frc,
                -1.0,
                &mut sc.node_buf,
            );
        }
        data.qfrc_spring = qfrc_spring;
    }
    if enbl_damper {
        let mut qfrc_damper = core::mem::take(&mut data.qfrc_damper);
        if is_cage {
            flex_node_scatter(model, data, f, &mut qfrc_damper, &sc.dmp, -damp);
        } else {
            flex_scatter_with_scratch(
                model,
                data,
                f,
                &mut qfrc_damper,
                &sc.dmp,
                -damp,
                &mut sc.node_buf,
            );
        }
        data.qfrc_damper = qfrc_damper;
    }
}

#[allow(clippy::too_many_lines)]
fn flex_passive_bend_1d(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    enbl_spring: bool,
    mut enbl_damper: bool,
    sc: &mut PassiveScratch,
) {
    let Ok(bendingadr) = usize::try_from(model.flex_bendingadr[f]) else {
        return;
    };
    let damp = if enbl_damper {
        model.flex_damping[f]
    } else {
        0.0
    };
    enbl_damper = damp != 0.0;
    if !enbl_spring && !enbl_damper {
        return;
    }

    let nhinge = real_to_usize(model.flex_bending[bendingadr]);
    if nhinge == 0 {
        return;
    }
    let vertnum = idx(model.flex_vertnum[f]);
    let vadr = idx(model.flex_vertadr[f]);

    if enbl_damper {
        reuse_zero(&mut sc.vvel, 3 * vertnum);
        flex_gather_with_scratch(model, data, f, &mut sc.vvel, &data.qvel, &mut sc.node_buf);
    }
    reuse_zero(&mut sc.frc, 3 * vertnum);
    reuse_zero(&mut sc.dmp, 3 * vertnum);
    if enbl_damper {
        reuse_zero(&mut sc.wd_chain, 9 * nhinge);
    }

    let handled_chain = if enbl_spring {
        rod_chain_into_qfrc_spring_with_scratch(
            model,
            data,
            f,
            &mut sc.frc,
            if enbl_damper {
                Some(&mut sc.wd_chain)
            } else {
                None
            },
            &mut sc.rod,
        )
    } else {
        rod_chain_with_scratch(
            model,
            data,
            f,
            None,
            Some(&mut sc.frc),
            None,
            None,
            if enbl_damper {
                Some(&mut sc.wd_chain)
            } else {
                None
            },
            None,
            None,
            &mut sc.rod.work,
        )
    };

    if handled_chain {
        if enbl_damper {
            let b = &model.flex_bending[bendingadr..];
            let b0 = idx(model.flex_vertbodyid[vadr + real_to_usize(b[1])]);
            let bt = idx(model.flex_vertbodyid
                [vadr + real_to_usize(b[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1) + 2])]);
            let (root_clamped, tail_clamped) = rod_clamped_ends(model, f);
            let xpos = &data.flexvert_xpos[3 * vadr..3 * (vadr + vertnum)];

            for h in 0..nhinge {
                let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..1 + MJ_ROD_HINGE_SIZE * (h + 1)];
                let v = [
                    real_to_usize(hinge[0]),
                    real_to_usize(hinge[1]),
                    real_to_usize(hinge[2]),
                ];
                let mut kb = [0.0 as Real; 3];
                let mut jac = [0.0 as Real; 27];
                if !rod_hinge(
                    &slice3(xpos, 3 * v[0]),
                    &slice3(xpos, 3 * v[1]),
                    &slice3(xpos, 3 * v[2]),
                    &mut kb,
                    Some(&mut jac),
                ) {
                    continue;
                }

                let mut udot = [0.0 as Real; 3];
                for r in 0..3 {
                    for i in 0..3 {
                        udot[r] += dot3(&slice3(&jac, 9 * r + 3 * i), &slice3(&sc.vvel, 3 * v[i]));
                    }
                }
                let wd = mul_mat_vec3(&slice9(&sc.wd_chain, 9 * h), &udot);
                for i in 0..3 {
                    for c in 0..3 {
                        for r in 0..3 {
                            sc.dmp[3 * v[i] + c] -= jac[9 * r + 3 * i + c] * wd[r];
                        }
                    }
                }

                // Frame-indifferent torsional Rayleigh damping on relative material twist rate.
                let kt = hinge[8];
                let jnt1 = rod_chain_twist_jnt(model, f, h + 1);
                let jnt0 = rod_chain_twist_jnt(model, f, h);
                if kt > 0.0 && (jnt0.is_some() || jnt1.is_some()) {
                    let e0 = sub3(&slice3(xpos, 3 * v[1]), &slice3(xpos, 3 * v[0]));
                    let e1 = sub3(&slice3(xpos, 3 * v[2]), &slice3(xpos, 3 * v[1]));
                    let l0 = norm3(&e0);
                    let l1 = norm3(&e1);
                    if l0 >= MJ_MINVAL && l1 >= MJ_MINVAL {
                        let w0 = if let Some(j0) = jnt0 {
                            data.qvel[idx(model.jnt_dofadr[j0])]
                        } else if h == 0 && root_clamped && b0 > 0 {
                            dot3(&slice3(&data.cvel, 6 * b0), &e0) / l0
                        } else {
                            0.0
                        };
                        let tail = h == nhinge - 1 && tail_clamped && bt > 0;
                        let w1 = if let Some(j1) = jnt1 {
                            data.qvel[idx(model.jnt_dofadr[j1])]
                        } else if tail {
                            dot3(&slice3(&data.cvel, 6 * bt), &e1) / l1
                        } else {
                            0.0
                        };

                        let dv0 = sub3(&slice3(&sc.vvel, 3 * v[1]), &slice3(&sc.vvel, 3 * v[0]));
                        let dv1 = sub3(&slice3(&sc.vvel, 3 * v[2]), &slice3(&sc.vvel, 3 * v[1]));
                        let gamma_dot =
                            (w1 - w0) + dot3(&kb, &dv0) / (2.0 * l0) + dot3(&kb, &dv1) / (2.0 * l1);
                        let tau_unscaled = 2.0 * kt * gamma_dot;
                        let tau_d = damp * tau_unscaled;

                        if let Some(j1) = jnt1 {
                            data.qfrc_damper[idx(model.jnt_dofadr[j1])] -= tau_d;
                        } else if tail {
                            let tau_bt = scl3(&e1, -tau_d / l1);
                            let bw = idx(model.body_weldid[bt]);
                            let mut dof = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
                            while dof >= 0 {
                                let du = idx(dof);
                                data.qfrc_damper[du] += dot3(&slice3(&data.cdof, 6 * du), &tau_bt);
                                dof = model.dof_parentid[du];
                            }
                        }

                        if let Some(j0) = jnt0 {
                            data.qfrc_damper[idx(model.jnt_dofadr[j0])] += tau_d;
                        } else if h == 0 && root_clamped && b0 > 0 {
                            let tau_b0 = scl3(&e0, tau_d / l0);
                            let bw = idx(model.body_weldid[b0]);
                            let mut dof = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
                            while dof >= 0 {
                                let du = idx(dof);
                                data.qfrc_damper[du] += dot3(&slice3(&data.cdof, 6 * du), &tau_b0);
                                dof = model.dof_parentid[du];
                            }
                        }

                        let s0 = tau_unscaled / (2.0 * l0);
                        let s1 = -tau_unscaled / (2.0 * l0) + tau_unscaled / (2.0 * l1);
                        let s2 = -tau_unscaled / (2.0 * l1);
                        sc.dmp[3 * v[0]] += kb[0] * s0;
                        sc.dmp[3 * v[0] + 1] += kb[1] * s0;
                        sc.dmp[3 * v[0] + 2] += kb[2] * s0;
                        sc.dmp[3 * v[1]] += kb[0] * s1;
                        sc.dmp[3 * v[1] + 1] += kb[1] * s1;
                        sc.dmp[3 * v[1] + 2] += kb[2] * s1;
                        sc.dmp[3 * v[2]] += kb[0] * s2;
                        sc.dmp[3 * v[2] + 1] += kb[1] * s2;
                        sc.dmp[3 * v[2] + 2] += kb[2] * s2;
                    }
                }
            }
        }

        if enbl_spring {
            let mut qfrc_spring = core::mem::take(&mut data.qfrc_spring);
            flex_scatter_with_scratch(
                model,
                data,
                f,
                &mut qfrc_spring,
                &sc.frc,
                1.0,
                &mut sc.node_buf,
            );
            data.qfrc_spring = qfrc_spring;
        }
        if enbl_damper {
            let mut qfrc_damper = core::mem::take(&mut data.qfrc_damper);
            flex_scatter_with_scratch(
                model,
                data,
                f,
                &mut qfrc_damper,
                &sc.dmp,
                damp,
                &mut sc.node_buf,
            );
            data.qfrc_damper = qfrc_damper;
        }
        return;
    }

    // Non-DER single-hinge / curved-pair rod bending path.
    let has_twist = rod_has_twist(model, f);
    let b = &model.flex_bending[bendingadr..];
    let xpos = &data.flexvert_xpos[3 * vadr..3 * (vadr + vertnum)];

    for h in 0..nhinge {
        let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..1 + MJ_ROD_HINGE_SIZE * (h + 1)];
        let nvrt = rod_hinge_vert(hinge);
        let v = [
            real_to_usize(hinge[0]),
            real_to_usize(hinge[1]),
            real_to_usize(hinge[2]),
            real_to_usize(hinge[3]),
        ];

        let mut jac48 = [0.0 as Real; 48];
        let mut w = [0.0 as Real; 4];
        let mut wd_mat = [0.0 as Real; 16];

        if nvrt == 3 {
            let mut kb = [0.0 as Real; 3];
            let mut jac27 = [0.0 as Real; 27];
            if !rod_hinge(
                &slice3(xpos, 3 * v[0]),
                &slice3(xpos, 3 * v[1]),
                &slice3(xpos, 3 * v[2]),
                &mut kb,
                Some(&mut jac27),
            ) {
                continue;
            }
            jac48[..27].copy_from_slice(&jac27);
            let kb0 = rod_single_kb0(model, data, f, hinge, has_twist);
            let mut g3 = [0.0 as Real; 3];
            let mut wd9 = [0.0 as Real; 9];
            rod_hinge_weights(
                if enbl_spring { Some(&mut g3) } else { None },
                None,
                if enbl_damper { Some(&mut wd9) } else { None },
                &kb,
                hinge[4],
                kb0,
            );
            w[..3].copy_from_slice(&g3);
            wd_mat[..9].copy_from_slice(&wd9);
        } else {
            let mut om = [0.0 as Real; 4];
            if !rod_pair(
                &slice3(xpos, 3 * v[0]),
                &slice3(xpos, 3 * v[1]),
                &slice3(xpos, 3 * v[2]),
                &slice3(xpos, 3 * v[3]),
                &mut om,
                Some(&mut jac48),
            ) {
                continue;
            }
            let prm = rod_pair_prm(model, data, f, h, hinge, has_twist);
            rod_pair_weights(
                if enbl_spring { Some(&mut w) } else { None },
                None,
                if enbl_damper { Some(&mut wd_mat) } else { None },
                &om,
                hinge[4],
                hinge[5],
                &prm,
            );
        }

        let mut wd = [0.0 as Real; 4];
        if enbl_damper {
            let mut udot = [0.0 as Real; 4];
            for r in 0..nvrt {
                for i in 0..nvrt {
                    udot[r] += dot3(
                        &slice3(&jac48, 3 * nvrt * r + 3 * i),
                        &slice3(&sc.vvel, 3 * v[i]),
                    );
                }
            }
            mul_mat_vec(
                &mut wd[..nvrt],
                &wd_mat[..nvrt * nvrt],
                &udot[..nvrt],
                nvrt,
                nvrt,
            );
        }

        for i in 0..nvrt {
            for c in 0..3 {
                for r in 0..nvrt {
                    let j_val = jac48[3 * nvrt * r + 3 * i + c];
                    sc.frc[3 * v[i] + c] -= j_val * w[r];
                    sc.dmp[3 * v[i] + c] -= j_val * wd[r];
                }
            }
        }
    }

    if enbl_spring {
        let mut qfrc_spring = core::mem::take(&mut data.qfrc_spring);
        flex_scatter_with_scratch(
            model,
            data,
            f,
            &mut qfrc_spring,
            &sc.frc,
            1.0,
            &mut sc.node_buf,
        );
        data.qfrc_spring = qfrc_spring;
    }
    if enbl_damper {
        let mut qfrc_damper = core::mem::take(&mut data.qfrc_damper);
        flex_scatter_with_scratch(
            model,
            data,
            f,
            &mut qfrc_damper,
            &sc.dmp,
            damp,
            &mut sc.node_buf,
        );
        data.qfrc_damper = qfrc_damper;
    }
}

#[allow(clippy::too_many_lines)]
fn flex_passive_stretch(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    enbl_spring: bool,
    enbl_damper: bool,
    sc: &mut PassiveScratch,
) {
    let Ok(stiffnessadr) = usize::try_from(model.flex_stiffnessadr[f]) else {
        return;
    };
    if !flex_has_stiffness(model, f) {
        return;
    }

    let kd = if enbl_damper && model.opt.timestep > 0.0 {
        model.flex_damping[f] / model.opt.timestep
    } else {
        0.0
    };
    if !enbl_spring && kd == 0.0 {
        return;
    }

    let is_cage = model.flex_interp[f] < 0;
    let dim = if is_cage { 2 } else { idx(model.flex_dim[f]) };
    let snh = !is_cage && dim == 3 && model.flex_stiffness[stiffnessadr + 21] != 0.0;
    let vertnum = if is_cage {
        idx(model.flex_nodenum[f])
    } else {
        idx(model.flex_vertnum[f])
    };
    let elemnum = if is_cage {
        flex_cage_elem_num(model, f)
    } else {
        idx(model.flex_elemnum[f])
    };
    let edgenum = if is_cage {
        flex_cage_edge_num(model, f)
    } else {
        idx(model.flex_edgenum[f])
    };
    let plastic_adr = if model.flex_plasticadr[f] >= 0 && (model.flex_plasticmode[f] & 2) != 0 {
        Some(idx(model.flex_plasticadr[f]))
    } else {
        None
    };

    reuse_zero(&mut sc.frc, 3 * vertnum);
    reuse_zero(&mut sc.dmp, 3 * vertnum);

    // Scope immutable borrows of `data` so `flex_hessian(model, data, f)` can run below for SNH.
    {
        let k = &model.flex_stiffness[stiffnessadr..];
        let (elem, edgeelem): (&[i32], &[i32]) = if is_cage {
            flex_cage_topo_model_into(model, f, true, &mut sc.cage_topo);
            (&sc.cage_topo.topo.elem, &sc.cage_topo.topo.elemedge)
        } else {
            let elem_adr = idx(model.flex_elemdataadr[f]);
            let elemedge_adr = idx(model.flex_elemedgeadr[f]);
            (
                &model.flex_elem[elem_adr..],
                &model.flex_elemedge[elemedge_adr..],
            )
        };

        let (xpos, deformed, vel, reference): (&[Real], &[Real], &[Real], &[Real]) = if is_cage {
            let topo_edge = &sc.cage_topo.topo.edge;
            reuse_zero(&mut sc.cage_xpos, 3 * vertnum);
            flex_gather_state(model, data, f, &mut sc.cage_xpos, None);
            if kd != 0.0 {
                reuse_zero(&mut sc.vvel, 3 * vertnum);
                flex_node_gather(model, data, f, &mut sc.vvel, &data.qvel);
            }
            reuse_zero(&mut sc.cage_deformed, edgenum);
            if kd != 0.0 {
                reuse_zero(&mut sc.cage_vel, edgenum);
            }
            reuse_zero(&mut sc.cage_ref, edgenum);
            flex_cage_edge_len0(model, f, topo_edge, edgenum, &mut sc.cage_ref);
            for e in 0..edgenum {
                let n0 = idx(topo_edge[2 * e]);
                let n1 = idx(topo_edge[2 * e + 1]);
                let dif = sub3(
                    &slice3(&sc.cage_xpos, 3 * n1),
                    &slice3(&sc.cage_xpos, 3 * n0),
                );
                let len = norm3(&dif);
                sc.cage_deformed[e] = len;
                if kd != 0.0 {
                    let dv = sub3(&slice3(&sc.vvel, 3 * n1), &slice3(&sc.vvel, 3 * n0));
                    sc.cage_vel[e] = if len > MJ_MINVAL {
                        dot3(&dif, &dv) / len
                    } else {
                        0.0
                    };
                }
            }
            (&sc.cage_xpos, &sc.cage_deformed, &sc.cage_vel, &sc.cage_ref)
        } else {
            let edge_adr = idx(model.flex_edgeadr[f]);
            let vadr = idx(model.flex_vertadr[f]);
            (
                &data.flexvert_xpos[3 * vadr..3 * (vadr + vertnum)],
                &data.flexedge_length[edge_adr..edge_adr + edgenum],
                &data.flexedge_velocity[edge_adr..edge_adr + edgenum],
                &model.flexedge_length0[edge_adr..edge_adr + edgenum],
            )
        };

        if enbl_spring && edgenum > 0 {
            reuse_zero(&mut sc.edge_dsq, edgenum);
            for e in 0..edgenum {
                sc.edge_dsq[e] = deformed[e] * deformed[e] - reference[e] * reference[e];
            }
        }

        let use_edge_damp = !snh && kd != 0.0 && edgenum > 0;
        if use_edge_damp {
            let dt = model.opt.timestep;
            reuse_zero(&mut sc.edge_damp, edgenum);
            for e in 0..edgenum {
                let dl = vel[e] * dt;
                sc.edge_damp[e] = dl * (2.0 * deformed[e] - dl) * kd;
            }
        }

        if dim == 3 && !snh {
            for t in 0..elemnum {
                let vert = &elem[4 * t..4 * (t + 1)];
                let te = &edgeelem[6 * t..6 * (t + 1)];
                let packed = &k[24 * t..24 * (t + 1)];
                let edgevec = stretch_edge_vectors(xpos, vert, 3);

                if enbl_spring {
                    let mut elongation = [0.0 as Real; 6];
                    if let Some(padr) = plastic_adr {
                        let ep = &data.plastic[padr + 6 * t..padr + 6 * (t + 1)];
                        for e in 0..6 {
                            elongation[e] = sc.edge_dsq[idx(te[e])] - ep[e];
                        }
                    } else {
                        for e in 0..6 {
                            elongation[e] = sc.edge_dsq[idx(te[e])];
                        }
                    }
                    let tension = stretch_tension6(packed, &elongation);
                    stretch_force(&mut sc.frc, vert, &tension, &edgevec, 3);
                }

                if use_edge_damp {
                    let mut elongation = [0.0 as Real; 6];
                    for e in 0..6 {
                        elongation[e] = sc.edge_damp[idx(te[e])];
                    }
                    let tension = stretch_tension6(packed, &elongation);
                    stretch_force(&mut sc.dmp, vert, &tension, &edgevec, 3);
                }
            }
        } else if dim == 2 {
            for t in 0..elemnum {
                let vert = &elem[3 * t..3 * (t + 1)];
                let te = &edgeelem[3 * t..3 * (t + 1)];
                let packed = &k[21 * t..21 * (t + 1)];
                let edgevec = stretch_edge_vectors(xpos, vert, 2);

                if enbl_spring {
                    let mut elongation = [0.0 as Real; 3];
                    if let Some(padr) = plastic_adr {
                        let ep = &data.plastic[padr + 3 * t..padr + 3 * (t + 1)];
                        for e in 0..3 {
                            elongation[e] = sc.edge_dsq[idx(te[e])] - ep[e];
                        }
                    } else {
                        for e in 0..3 {
                            elongation[e] = sc.edge_dsq[idx(te[e])];
                        }
                    }
                    let t3 = stretch_tension3(packed, &elongation);
                    let tension = [t3[0], t3[1], t3[2], 0.0, 0.0, 0.0];
                    stretch_force(&mut sc.frc, vert, &tension, &edgevec, 2);
                }

                if use_edge_damp {
                    let mut elongation = [0.0 as Real; 3];
                    for e in 0..3 {
                        elongation[e] = sc.edge_damp[idx(te[e])];
                    }
                    let t3 = stretch_tension3(packed, &elongation);
                    let tension = [t3[0], t3[1], t3[2], 0.0, 0.0, 0.0];
                    stretch_force(&mut sc.dmp, vert, &tension, &edgevec, 2);
                }
            }
        } else if enbl_spring {
            // SNH 3D spring forces (SNH damping uses cached PSD Hessian below).
            for t in 0..elemnum {
                let vert = &elem[4 * t..4 * (t + 1)];
                let te = &edgeelem[6 * t..6 * (t + 1)];
                let packed = &k[24 * t..24 * (t + 1)];
                let edgevec = stretch_edge_vectors(xpos, vert, 3);
                let mut elongation = [0.0 as Real; 6];
                if let Some(padr) = plastic_adr {
                    let ep = &data.plastic[padr + 6 * t..padr + 6 * (t + 1)];
                    for e in 0..6 {
                        elongation[e] = sc.edge_dsq[idx(te[e])] - ep[e];
                    }
                } else {
                    for e in 0..6 {
                        elongation[e] = sc.edge_dsq[idx(te[e])];
                    }
                }
                let mut tension = stretch_tension6(packed, &elongation);
                snh_cubic(&mut tension, &elongation, packed[21]);
                let mut grad = [[0.0 as Real; 3]; 4];
                let pressure = 2.0 * packed[22] * (snh_volume(&mut grad, &edgevec, packed) - 1.0);
                stretch_force(&mut sc.frc, vert, &tension, &edgevec, 3);
                for v in 0..4 {
                    let vi = idx(vert[v]);
                    sc.frc[3 * vi] += grad[v][0] * (-pressure);
                    sc.frc[3 * vi + 1] += grad[v][1] * (-pressure);
                    sc.frc[3 * vi + 2] += grad[v][2] * (-pressure);
                }
            }
        }
    }

    if snh && kd != 0.0 {
        reuse_zero(&mut sc.vvel, 3 * vertnum);
        flex_gather_with_scratch(model, data, f, &mut sc.vvel, &data.qvel, &mut sc.node_buf);
        flex_hessian(model, data, f);
        flex_hessian_mul(
            model,
            data,
            f,
            &mut sc.dmp,
            &sc.vvel,
            -model.flex_damping[f],
        );
    }

    if enbl_spring {
        let mut qfrc_spring = core::mem::take(&mut data.qfrc_spring);
        if is_cage {
            flex_node_scatter(model, data, f, &mut qfrc_spring, &sc.frc, 1.0);
        } else {
            flex_scatter_with_scratch(
                model,
                data,
                f,
                &mut qfrc_spring,
                &sc.frc,
                1.0,
                &mut sc.node_buf,
            );
        }
        data.qfrc_spring = qfrc_spring;
    }
    if kd != 0.0 {
        let mut qfrc_damper = core::mem::take(&mut data.qfrc_damper);
        if is_cage {
            flex_node_scatter(model, data, f, &mut qfrc_damper, &sc.dmp, 1.0);
        } else {
            flex_scatter_with_scratch(
                model,
                data,
                f,
                &mut qfrc_damper,
                &sc.dmp,
                1.0,
                &mut sc.node_buf,
            );
        }
        data.qfrc_damper = qfrc_damper;
    }
}

// ------------------------------ Spring-dampers, gravcomp, fluid, adhesion ------------------------------

#[allow(clippy::too_many_lines)]
fn springdamper_with_scratch(model: &MjModel, data: &mut MjData, sc: &mut PassiveScratch) {
    let nv = mjsize_usize(model.nv);
    let ntendon = mjsize_usize(model.ntendon);
    let nflex = mjsize_usize(model.nflex);
    let enbl_spring = !model_disabled(model, DisableFlags::SPRING);
    let enbl_damper = !model_disabled(model, DisableFlags::DAMPER);
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.ntree_awake) < model.ntree;
    let nbody = if sleep_filter {
        idx(data.nbody_awake)
    } else {
        mjsize_usize(model.nbody)
    };

    // Joint-level springs.
    if enbl_spring {
        for b in 0..nbody {
            let body_id = if sleep_filter {
                idx(data.body_awake_ind[b])
            } else {
                b
            };
            let jnt_num = idx(model.body_jntnum[body_id]);
            if jnt_num == 0 {
                continue;
            }
            let jnt_start = idx(model.body_jntadr[body_id]);
            let jnt_end = jnt_start + jnt_num;
            for j in jnt_start..jnt_end {
                let stiffness = model.jnt_stiffness[j];
                let spoly = &model.jnt_stiffnesspoly[MJ_NPOLY * j..MJ_NPOLY * (j + 1)];
                if stiffness == 0.0 && is_zero(spoly) {
                    continue;
                }

                let mut padr = idx(model.jnt_qposadr[j]);
                let mut dadr = idx(model.jnt_dofadr[j]);
                let plastic_adr = usize::try_from(model.jnt_plasticadr[j]).ok();

                match JointType::try_from(model.jnt_type[j]) {
                    Ok(JointType::Free) => {
                        let qspring_lin = plastic_adr.map_or_else(
                            || slice3(&model.qpos_spring, padr),
                            |pa| slice3(&data.plastic, pa),
                        );
                        let dif = sub3(&slice3(&data.qpos, padr), &qspring_lin);
                        let r = norm3(&dif);
                        let k = poly_force(stiffness, spoly, r, false);
                        data.qfrc_spring[dadr] += dif[0] * (-k);
                        data.qfrc_spring[dadr + 1] += dif[1] * (-k);
                        data.qfrc_spring[dadr + 2] += dif[2] * (-k);

                        dadr += 3;
                        padr += 3;
                        let qspring_rot = plastic_adr.map_or_else(
                            || slice4(&model.qpos_spring, padr),
                            |pa| slice4(&data.plastic, pa + 3),
                        );
                        let mut quat = slice4(&data.qpos, padr);
                        let _ = normalize4(&mut quat);
                        let rot_dif = sub_quat(&quat, &qspring_rot);
                        let rot_r = norm3(&rot_dif);
                        let rot_k = poly_force(stiffness, spoly, rot_r, false);
                        data.qfrc_spring[dadr] += rot_dif[0] * (-rot_k);
                        data.qfrc_spring[dadr + 1] += rot_dif[1] * (-rot_k);
                        data.qfrc_spring[dadr + 2] += rot_dif[2] * (-rot_k);
                    }
                    Ok(JointType::Ball) => {
                        let qspring_rot = plastic_adr.map_or_else(
                            || slice4(&model.qpos_spring, padr),
                            |pa| slice4(&data.plastic, pa),
                        );
                        let mut quat = slice4(&data.qpos, padr);
                        let _ = normalize4(&mut quat);
                        let dif = sub_quat(&quat, &qspring_rot);
                        let r = norm3(&dif);
                        let k = poly_force(stiffness, spoly, r, false);
                        data.qfrc_spring[dadr] += dif[0] * (-k);
                        data.qfrc_spring[dadr + 1] += dif[1] * (-k);
                        data.qfrc_spring[dadr + 2] += dif[2] * (-k);
                    }
                    Ok(JointType::Slide | JointType::Hinge) => {
                        let qspring0 = plastic_adr
                            .map_or_else(|| model.qpos_spring[padr], |pa| data.plastic[pa]);
                        let x = data.qpos[padr] - qspring0;
                        data.qfrc_spring[dadr] = -x * poly_force(stiffness, spoly, x, false);
                    }
                    Err(_) => {}
                }
            }
        }
    }

    // DOF-level dampers.
    if enbl_damper {
        let nv_awake = if sleep_filter { idx(data.nv_awake) } else { nv };
        for j in 0..nv_awake {
            let i = if sleep_filter {
                idx(data.dof_awake_ind[j])
            } else {
                j
            };
            let mut poly = [
                model.dof_dampingpoly[MJ_NPOLY * i],
                model.dof_dampingpoly[MJ_NPOLY * i + 1],
            ];
            let damping = model.dof_damping[i]
                + actuator_damping(model, ObjType::Joint, idx(model.dof_jntid[i]), &mut poly);
            if damping != 0.0 || !is_zero(&poly) {
                let v = data.qvel[i];
                data.qfrc_damper[i] = -v * poly_force(damping, &poly, v, true);
            }
        }
    }

    // Flex elasticity.
    for f in 0..nflex {
        if model.flex_rigid[f]
            || (sleep_filter
                && sleep_state_or_awake(model, data, ObjType::Flex, f) != SleepState::Awake)
        {
            continue;
        }

        if model.flex_dim[f] == 1 {
            flex_passive_bend_1d(model, data, f, enbl_spring, enbl_damper, sc);
            continue;
        }

        if model.flex_interp[f] > 0 {
            flex_passive_interp(model, data, f, enbl_spring, enbl_damper, sc);
        } else {
            flex_passive_bend(model, data, f, enbl_spring, enbl_damper, sc);
            flex_passive_stretch(model, data, f, enbl_spring, enbl_damper, sc);
        }
    }

    // Flexedge-level spring-dampers.
    for f in 0..nflex {
        let stiffness = if enbl_spring {
            model.flex_edgestiffness[f]
        } else {
            0.0
        };
        let damping = if enbl_damper {
            model.flex_edgedamping[f]
        } else {
            0.0
        };
        if model.flex_rigid[f] || (stiffness == 0.0 && damping == 0.0) {
            continue;
        }
        if sleep_filter && sleep_state_or_awake(model, data, ObjType::Flex, f) != SleepState::Awake
        {
            continue;
        }

        let edge_num = idx(model.flex_edgenum[f]);
        if edge_num == 0 {
            continue;
        }
        let edge_start = idx(model.flex_edgeadr[f]);
        let edge_end = edge_start + edge_num;
        for e in edge_start..edge_end {
            if model.flexedge_rigid[e] {
                continue;
            }
            let frc_spring = stiffness * (model.flexedge_length0[e] - data.flexedge_length[e]);
            let frc_damper = -damping * data.flexedge_velocity[e];
            let j_start = idx(model.flexedge_J_rowadr[e]);
            let j_end = j_start + idx(model.flexedge_J_rownnz[e]);
            for j in j_start..j_end {
                let colind = idx(model.flexedge_J_colind[j]);
                let jac_val = data.flexedge_J[j];
                data.qfrc_spring[colind] += jac_val * frc_spring;
                data.qfrc_damper[colind] += jac_val * frc_damper;
            }
        }
    }

    // Tendon-level spring-dampers.
    for i in 0..ntendon {
        if sleep_filter && tendon_sleep_state(model, data, i) != SleepState::Awake {
            continue;
        }
        let (frc_spring, frc_damper) = tendon_spring_damper(model, data, i);
        if frc_spring != 0.0 || frc_damper != 0.0 {
            let j_start = idx(model.ten_J_rowadr[i]);
            let j_end = j_start + idx(model.ten_J_rownnz[i]);
            for j in j_start..j_end {
                let k = idx(model.ten_J_colind[j]);
                let jac_val = data.ten_J[j];
                data.qfrc_spring[k] += jac_val * frc_spring;
                data.qfrc_damper[k] += jac_val * frc_damper;
            }
        }
    }
}

/// Evaluate joint, DOF, flex, flex-edge, and tendon spring and damper forces into
/// `data.qfrc_spring` and `data.qfrc_damper` (`mj_springdamper`).
pub fn springdamper(model: &MjModel, data: &mut MjData) {
    with_slot::<PassiveScratch, _>(data, SLOT_PASSIVE, |data, sc| {
        springdamper_with_scratch(model, data, sc);
    });
}

/// Evaluate body-level gravity compensation forces into `data.qfrc_gravcomp`, returning `true` if
/// any body received gravity compensation (`mj_gravcomp`).
pub fn gravcomp(model: &MjModel, data: &mut MjData) -> bool {
    if !model.flg_gravcomp
        || model_disabled(model, DisableFlags::GRAVITY)
        || norm3(&model.opt.gravity) == 0.0
    {
        return false;
    }

    let mut has_gravcomp = false;
    let torque = [0.0 as Real; 3];
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nbody_awake) < model.nbody;
    let nbody = if sleep_filter {
        idx(data.nbody_awake)
    } else {
        mjsize_usize(model.nbody)
    };

    let mut qfrc_gravcomp = core::mem::take(&mut data.qfrc_gravcomp);
    for b in 1..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        if model.body_gravcomp[i] != 0.0 {
            has_gravcomp = true;
            let force = scl3(
                &model.opt.gravity,
                -(model.body_mass[i] * model.body_gravcomp[i]),
            );
            let pt = slice3(&data.xipos, 3 * i);
            let _ = apply_ft(
                model,
                data,
                Some(&force),
                Some(&torque),
                &pt,
                i,
                &mut qfrc_gravcomp,
            );
        }
    }
    data.qfrc_gravcomp = qfrc_gravcomp;

    has_gravcomp
}

// ------------------------------ Fluid models ------------------------------

#[inline]
fn pow2(val: Real) -> Real {
    val * val
}

#[inline]
fn pow4(val: Real) -> Real {
    (val * val) * (val * val)
}

#[inline]
fn ellipsoid_max_moment(size: &[Real; 3], dir: usize) -> Real {
    let d0 = size[dir];
    let d1 = size[(dir + 1) % 3];
    let d2 = size[(dir + 2) % 3];
    let eight_fifteenths: Real = 8.0 / 15.0;
    eight_fifteenths * MJ_PI * d0 * pow4(mju_max(d1, d2))
}

fn added_mass_forces(
    local_vels: &[Real; 6],
    local_accels: Option<&[Real; 6]>,
    fluid_density: Real,
    virtual_mass: &[Real; 3],
    virtual_inertia: &[Real; 3],
    local_force: &mut [Real; 6],
) {
    let lin_vel = [local_vels[3], local_vels[4], local_vels[5]];
    let ang_vel = [local_vels[0], local_vels[1], local_vels[2]];
    let virtual_lin_mom = [
        fluid_density * virtual_mass[0] * lin_vel[0],
        fluid_density * virtual_mass[1] * lin_vel[1],
        fluid_density * virtual_mass[2] * lin_vel[2],
    ];
    let virtual_ang_mom = [
        fluid_density * virtual_inertia[0] * ang_vel[0],
        fluid_density * virtual_inertia[1] * ang_vel[1],
        fluid_density * virtual_inertia[2] * ang_vel[2],
    ];

    if let Some(acc) = local_accels {
        local_force[0] -= fluid_density * virtual_inertia[0] * acc[0];
        local_force[1] -= fluid_density * virtual_inertia[1] * acc[1];
        local_force[2] -= fluid_density * virtual_inertia[2] * acc[2];
        local_force[3] -= fluid_density * virtual_mass[0] * acc[3];
        local_force[4] -= fluid_density * virtual_mass[1] * acc[4];
        local_force[5] -= fluid_density * virtual_mass[2] * acc[5];
    }

    let added_mass_force = cross(&virtual_lin_mom, &ang_vel);
    let added_mass_torque1 = cross(&virtual_lin_mom, &lin_vel);
    let added_mass_torque2 = cross(&virtual_ang_mom, &ang_vel);

    local_force[0] += added_mass_torque1[0];
    local_force[1] += added_mass_torque1[1];
    local_force[2] += added_mass_torque1[2];
    local_force[0] += added_mass_torque2[0];
    local_force[1] += added_mass_torque2[1];
    local_force[2] += added_mass_torque2[2];
    local_force[3] += added_mass_force[0];
    local_force[4] += added_mass_force[1];
    local_force[5] += added_mass_force[2];
}

#[allow(clippy::too_many_arguments)]
fn viscous_forces(
    local_vels: &[Real; 6],
    fluid_density: Real,
    fluid_viscosity: Real,
    size: &[Real; 3],
    magnus_lift_coef: Real,
    kutta_lift_coef: Real,
    blunt_drag_coef: Real,
    slender_drag_coef: Real,
    ang_drag_coef: Real,
    local_force: &mut [Real; 6],
) {
    let lin_vel = [local_vels[3], local_vels[4], local_vels[5]];
    let ang_vel = [local_vels[0], local_vels[1], local_vels[2]];
    let pi: Real = MJ_PI;
    let four_thirds: Real = 4.0 / 3.0;
    let two_thirds: Real = 2.0 / 3.0;
    let eight_fifteenths: Real = 8.0 / 15.0;

    let volume = four_thirds * pi * size[0] * size[1] * size[2];
    let d_max = mju_max(mju_max(size[0], size[1]), size[2]);
    let d_min = mju_min(mju_min(size[0], size[1]), size[2]);
    let d_mid = size[0] + size[1] + size[2] - d_max - d_min;
    let a_max = pi * d_max * d_mid;

    let mut magnus_force = cross(&ang_vel, &lin_vel);
    magnus_force[0] *= magnus_lift_coef * fluid_density * volume;
    magnus_force[1] *= magnus_lift_coef * fluid_density * volume;
    magnus_force[2] *= magnus_lift_coef * fluid_density * volume;

    let speed = norm3(&lin_vel);
    let inv_speed = if speed > MJ_MINVAL { 1.0 / speed } else { 0.0 };
    let v = [
        lin_vel[0] * inv_speed,
        lin_vel[1] * inv_speed,
        lin_vel[2] * inv_speed,
    ];
    let inv_dmax = if d_max > MJ_MINVAL { 1.0 / d_max } else { 0.0 };
    let s = [size[0] * inv_dmax, size[1] * inv_dmax, size[2] * inv_dmax];

    let a_raw = pow2(s[1] * s[2]);
    let b_raw = pow2(s[2] * s[0]);
    let c_raw = pow2(s[0] * s[1]);
    let proj_num = a_raw * v[0] * v[0] + b_raw * v[1] * v[1] + c_raw * v[2] * v[2];
    let inv_proj_num = if proj_num > MJ_MINVAL {
        1.0 / proj_num
    } else {
        0.0
    };
    let a = a_raw * inv_proj_num;
    let b = b_raw * inv_proj_num;
    let c = c_raw * inv_proj_num;
    let proj_denom = a * a * v[0] * v[0] + b * b * v[1] * v[1] + c * c * v[2] * v[2];

    let a_proj = pi * d_max * d_max * (proj_num * proj_denom).sqrt();
    let norm = [a * v[0], b * v[1], c * v[2]];
    let cos_alpha = if proj_denom > MJ_MINVAL {
        1.0 / proj_denom
    } else {
        0.0
    };

    let mut kutta_circ = cross(&norm, &lin_vel);
    kutta_circ[0] *= kutta_lift_coef * fluid_density * cos_alpha * a_proj;
    kutta_circ[1] *= kutta_lift_coef * fluid_density * cos_alpha * a_proj;
    kutta_circ[2] *= kutta_lift_coef * fluid_density * cos_alpha * a_proj;
    let kutta_force = cross(&kutta_circ, &lin_vel);

    let eq_sphere_d = two_thirds * (size[0] + size[1] + size[2]);
    let lin_visc_force_coef = 3.0 * pi * eq_sphere_d;
    let lin_visc_torq_coef = pi * eq_sphere_d * eq_sphere_d * eq_sphere_d;

    let i_max = eight_fifteenths * pi * d_mid * pow4(d_max);
    let ii = [
        ellipsoid_max_moment(size, 0),
        ellipsoid_max_moment(size, 1),
        ellipsoid_max_moment(size, 2),
    ];
    let mom_visc = [
        ang_vel[0] * (ang_drag_coef * ii[0] + slender_drag_coef * (i_max - ii[0])),
        ang_vel[1] * (ang_drag_coef * ii[1] + slender_drag_coef * (i_max - ii[1])),
        ang_vel[2] * (ang_drag_coef * ii[2] + slender_drag_coef * (i_max - ii[2])),
    ];

    let drag_lin_coef = fluid_viscosity * lin_visc_force_coef
        + fluid_density * speed * (a_proj * blunt_drag_coef + slender_drag_coef * (a_max - a_proj));
    let drag_ang_coef = fluid_viscosity * lin_visc_torq_coef + fluid_density * norm3(&mom_visc);

    local_force[0] -= drag_ang_coef * ang_vel[0];
    local_force[1] -= drag_ang_coef * ang_vel[1];
    local_force[2] -= drag_ang_coef * ang_vel[2];
    local_force[3] += magnus_force[0] + kutta_force[0] - drag_lin_coef * lin_vel[0];
    local_force[4] += magnus_force[1] + kutta_force[1] - drag_lin_coef * lin_vel[1];
    local_force[5] += magnus_force[2] + kutta_force[2] - drag_lin_coef * lin_vel[2];
}

fn inertia_box_fluid_model(model: &MjModel, data: &MjData, i: usize, qfrc_fluid: &mut [Real]) {
    let inertia = slice3(&model.body_inertia, 3 * i);
    let mass = model.body_mass[i];
    let box_sz = [
        (mju_max(MJ_MINVAL, inertia[1] + inertia[2] - inertia[0]) / mass * 6.0).sqrt(),
        (mju_max(MJ_MINVAL, inertia[0] + inertia[2] - inertia[1]) / mass * 6.0).sqrt(),
        (mju_max(MJ_MINVAL, inertia[0] + inertia[1] - inertia[2]) / mass * 6.0).sqrt(),
    ];

    let mut lvel = object_velocity(model, data, ObjType::Body, i, true).unwrap_or([0.0; 6]);

    let wind = [
        0.0,
        0.0,
        0.0,
        model.opt.wind[0],
        model.opt.wind[1],
        model.opt.wind[2],
    ];
    let xipos = slice3(&data.xipos, 3 * i);
    let ximat = slice9(&data.ximat, 9 * i);
    let root_com = slice3(&data.subtree_com, 3 * idx(model.body_rootid[i]));
    let lwind = transform_spatial(&wind, false, &xipos, &root_com, Some(&ximat));

    let mut lvel_lin = [lvel[3], lvel[4], lvel[5]];
    sub_from3(&mut lvel_lin, &[lwind[3], lwind[4], lwind[5]]);
    lvel[3] = lvel_lin[0];
    lvel[4] = lvel_lin[1];
    lvel[5] = lvel_lin[2];

    let mut lfrc = [0.0 as Real; 6];

    if model.opt.viscosity > 0.0 {
        let diam = (box_sz[0] + box_sz[1] + box_sz[2]) / 3.0;
        let ang_visc = scl3(
            &[lvel[0], lvel[1], lvel[2]],
            -MJ_PI * diam * diam * diam * model.opt.viscosity,
        );
        let lin_visc = scl3(
            &[lvel[3], lvel[4], lvel[5]],
            -3.0 * MJ_PI * diam * model.opt.viscosity,
        );
        lfrc[0..3].copy_from_slice(&ang_visc);
        lfrc[3..6].copy_from_slice(&lin_visc);
    }

    if model.opt.density > 0.0 {
        let rho = model.opt.density;
        lfrc[3] -= rho * box_sz[1] * box_sz[2] * lvel[3].abs() * lvel[3] / 2.0;
        lfrc[4] -= rho * box_sz[0] * box_sz[2] * lvel[4].abs() * lvel[4] / 2.0;
        lfrc[5] -= rho * box_sz[0] * box_sz[1] * lvel[5].abs() * lvel[5] / 2.0;

        let b0_4 = box_sz[0] * box_sz[0] * box_sz[0] * box_sz[0];
        let b1_4 = box_sz[1] * box_sz[1] * box_sz[1] * box_sz[1];
        let b2_4 = box_sz[2] * box_sz[2] * box_sz[2] * box_sz[2];
        lfrc[0] -= rho * box_sz[0] * (b1_4 + b2_4) * lvel[0].abs() * lvel[0] / 64.0;
        lfrc[1] -= rho * box_sz[1] * (b0_4 + b2_4) * lvel[1].abs() * lvel[1] / 64.0;
        lfrc[2] -= rho * box_sz[2] * (b0_4 + b1_4) * lvel[2].abs() * lvel[2] / 64.0;
    }

    let bfrc_torq = mul_mat_vec3(&ximat, &[lfrc[0], lfrc[1], lfrc[2]]);
    let bfrc_frc = mul_mat_vec3(&ximat, &[lfrc[3], lfrc[4], lfrc[5]]);
    let _ = apply_ft(
        model,
        data,
        Some(&bfrc_frc),
        Some(&bfrc_torq),
        &xipos,
        i,
        qfrc_fluid,
    );
}

fn ellipsoid_fluid_model(model: &MjModel, data: &MjData, bodyid: usize, qfrc_fluid: &mut [Real]) {
    let geom_num = idx(model.body_geomnum[bodyid]);
    if geom_num == 0 {
        return;
    }
    let geom_start = idx(model.body_geomadr[bodyid]);
    let root_com = slice3(&data.subtree_com, 3 * idx(model.body_rootid[bodyid]));

    for j in 0..geom_num {
        let geomid = geom_start + j;
        let gtype = GeomType::try_from(model.geom_type[geomid]).unwrap_or(GeomType::Box);
        let semiaxes = geom_semi_axes(&slice3(&model.geom_size, 3 * geomid), gtype);
        let inter = read_fluid_geom_interaction(
            &model.geom_fluid[MJ_NFLUID * geomid..MJ_NFLUID * (geomid + 1)],
        );
        if inter.interaction_coef == 0.0 {
            continue;
        }

        let mut lvel =
            object_velocity(model, data, ObjType::Geom, geomid, true).unwrap_or([0.0; 6]);
        let wind = [
            0.0,
            0.0,
            0.0,
            model.opt.wind[0],
            model.opt.wind[1],
            model.opt.wind[2],
        ];
        let gpos = slice3(&data.geom_xpos, 3 * geomid);
        let gmat = slice9(&data.geom_xmat, 9 * geomid);
        let lwind = transform_spatial(&wind, false, &gpos, &root_com, Some(&gmat));

        let mut lvel_lin = [lvel[3], lvel[4], lvel[5]];
        sub_from3(&mut lvel_lin, &[lwind[3], lwind[4], lwind[5]]);
        lvel[3] = lvel_lin[0];
        lvel[4] = lvel_lin[1];
        lvel[5] = lvel_lin[2];

        let mut lfrc = [0.0 as Real; 6];
        added_mass_forces(
            &lvel,
            None,
            model.opt.density,
            &inter.virtual_mass,
            &inter.virtual_inertia,
            &mut lfrc,
        );
        viscous_forces(
            &lvel,
            model.opt.density,
            model.opt.viscosity,
            &semiaxes,
            inter.magnus_lift_coef,
            inter.kutta_lift_coef,
            inter.blunt_drag_coef,
            inter.slender_drag_coef,
            inter.ang_drag_coef,
            &mut lfrc,
        );
        scl_in_place(&mut lfrc, inter.interaction_coef);

        let bfrc_torq = mul_mat_vec3(&gmat, &[lfrc[0], lfrc[1], lfrc[2]]);
        let bfrc_frc = mul_mat_vec3(&gmat, &[lfrc[3], lfrc[4], lfrc[5]]);
        let _ = apply_ft(
            model,
            data,
            Some(&bfrc_frc),
            Some(&bfrc_torq),
            &gpos,
            bodyid,
            qfrc_fluid,
        );
    }
}

/// Evaluate inertia-box and ellipsoid fluid drag, lift, and added-mass forces into
/// `data.qfrc_fluid`, returning `true` when fluid density or viscosity is active (`mj_fluid`).
pub fn fluid(model: &MjModel, data: &mut MjData) -> bool {
    if model.opt.viscosity == 0.0 && model.opt.density == 0.0 {
        return false;
    }

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nbody_awake) < model.nbody;
    let nbody = if sleep_filter {
        idx(data.nbody_awake)
    } else {
        mjsize_usize(model.nbody)
    };

    let mut qfrc_fluid = core::mem::take(&mut data.qfrc_fluid);
    for b in 0..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        if model.body_mass[i] < MJ_MINVAL {
            continue;
        }

        let geom_num = idx(model.body_geomnum[i]);
        let use_ellipsoid = if geom_num > 0 {
            let geom_start = idx(model.body_geomadr[i]);
            (0..geom_num).any(|j| model.geom_fluid[MJ_NFLUID * (geom_start + j)] > 0.0)
        } else {
            false
        };

        if use_ellipsoid {
            ellipsoid_fluid_model(model, data, i, &mut qfrc_fluid);
        } else {
            inertia_box_fluid_model(model, data, i, &mut qfrc_fluid);
        }
    }
    data.qfrc_fluid = qfrc_fluid;

    true
}

// ------------------------------ Passive contact & adhesion ------------------------------

fn no_dofs(model: &MjModel, body: &[i32]) -> bool {
    if body.is_empty() {
        return true;
    }
    let b0 = idx(body[0]);
    let wid0 = if model.body_treeid[b0] >= 0 {
        model.body_weldid[b0]
    } else {
        0
    };
    for &b_raw in &body[1..] {
        let bu = idx(b_raw);
        let wid = if model.body_treeid[bu] >= 0 {
            model.body_weldid[bu]
        } else {
            0
        };
        if wid != wid0 {
            return false;
        }
    }
    true
}

fn contact_single_body(model: &MjModel, con: &MjContact) -> Option<[usize; 2]> {
    let mut bid = [0_usize; 2];
    for side in 0..2 {
        if con.geom[side] >= 0 {
            bid[side] = idx(model.geom_bodyid[idx(con.geom[side])]);
        } else if con.vert[side] >= 0 {
            let f = idx(con.flex[side]);
            if model.flex_interp[f] == 0 && !rod_has_twist(model, f) {
                bid[side] = idx(model.flex_vertbodyid[idx(model.flex_vertadr[f] + con.vert[side])]);
            } else {
                return None;
            }
        } else {
            return None;
        }
    }
    Some(bid)
}

#[allow(clippy::too_many_arguments)]
fn contact_jacobian_normal(
    model: &MjModel,
    data: &MjData,
    con: &MjContact,
    jacdifp: &mut [Real],
    jac1p: &mut [Real],
    jac2p: &mut [Real],
    chain: &mut [i32],
    issparse: bool,
    jac_sum_sc: &mut JacSumScratch,
) -> usize {
    if let Some([b0, b1]) = contact_single_body(model, con) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let pair = [b0 as i32, b1 as i32];
        if no_dofs(model, &pair) {
            return 0;
        }
        return jac_dif_pair(
            model,
            data,
            if issparse { Some(chain) } else { None },
            b0,
            b1,
            &con.pos,
            &con.pos,
            Some(jac1p),
            Some(jac2p),
            Some(jacdifp),
            None,
            None,
            None,
            issparse,
            true,
        );
    }

    let mut bid = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
    let mut bweight = [0.0 as Real; 2 * MJ_MAX_FLEX_INTERP_W];
    let nb0 = contact_body_weight(model, data, con, 0, &mut bid, Some(&mut bweight));
    scl_in_place(&mut bweight[..nb0], -1.0);
    let nb1 = contact_body_weight(
        model,
        data,
        con,
        1,
        &mut bid[nb0..],
        Some(&mut bweight[nb0..]),
    );
    let nb = nb0 + nb1;
    if nb == 0 || no_dofs(model, &bid[..nb]) {
        return 0;
    }
    let nv_sum = jac_sum_with_scratch(
        model,
        data,
        chain,
        &bid[..nb],
        &bweight[..nb],
        &con.pos,
        jacdifp,
        None,
        false,
        jac_sum_sc,
    );
    if nv_sum > 0 {
        for side in 0..2 {
            if con.flex[side] >= 0 && rod_has_twist(model, idx(con.flex[side])) {
                rod_contact_jac(
                    model,
                    data,
                    con,
                    side,
                    nv_sum,
                    if issparse { &chain[..nv_sum] } else { &[] },
                    Some(jacdifp),
                    None,
                );
            }
        }
    }
    nv_sum
}

fn contact_passive(model: &MjModel, data: &mut MjData) -> bool {
    if model_disabled(model, DisableFlags::CONTACT) || data.ncon == 0 || model.nv == 0 {
        return false;
    }
    if data.efm_active == 0 || data.nefmcon == 0 {
        return false;
    }
    crate::metric::eff_contact_passive(model, data);
    true
}

fn adhesion_with_scratch(model: &MjModel, data: &mut MjData, sc: &mut PassiveScratch) -> bool {
    let ncon = usize::try_from(data.ncon.max(0)).unwrap_or(0);
    let nv = mjsize_usize(model.nv);
    if !model.flg_adhesion || model_disabled(model, DisableFlags::CONTACT) || ncon == 0 || nv == 0 {
        return false;
    }

    let has_adhesion = data.contact[..ncon]
        .iter()
        .any(|c| c.adhesion != 0.0 && c.exclude <= 1);
    if !has_adhesion {
        return false;
    }

    let issparse = is_sparse(model);
    reuse_zero(&mut sc.adh_jac, nv);
    reuse_zero(&mut sc.adh_jacdif, 3 * nv);
    reuse_zero(&mut sc.adh_jac1p, 3 * nv);
    reuse_zero(&mut sc.adh_jac2p, 3 * nv);
    reuse_zero(&mut sc.adh_qfrc, nv);
    reuse_zero(&mut sc.adh_chain, if issparse { nv } else { 0 });

    let mut qfrc_adhesion = core::mem::take(&mut data.qfrc_adhesion);
    for &con in &data.contact[..ncon] {
        if con.adhesion == 0.0 || con.exclude > 1 {
            continue;
        }
        let nv_con = contact_jacobian_normal(
            model,
            data,
            &con,
            &mut sc.adh_jacdif,
            &mut sc.adh_jac1p,
            &mut sc.adh_jac2p,
            &mut sc.adh_chain,
            issparse,
            &mut sc.jac_sum,
        );
        if nv_con == 0 {
            continue;
        }
        mul_mat_mat(
            &mut sc.adh_jac[..nv_con],
            &con.frame[..3],
            &sc.adh_jacdif[..3 * nv_con],
            1,
            3,
            nv_con,
        );

        if issparse {
            scl(
                &mut sc.adh_qfrc[..nv_con],
                &sc.adh_jac[..nv_con],
                -con.adhesion,
            );
            for j in 0..nv_con {
                qfrc_adhesion[idx(sc.adh_chain[j])] += sc.adh_qfrc[j];
            }
        } else {
            add_to_scl(&mut qfrc_adhesion[..nv], &sc.adh_jac[..nv], -con.adhesion);
        }
    }
    data.qfrc_adhesion = qfrc_adhesion;

    true
}

// ------------------------------ Top-level passive forces ------------------------------

/// Compute all passive forces (`qfrc_spring`, `qfrc_damper`, `qfrc_gravcomp`, `qfrc_fluid`,
/// `qfrc_adhesion`, and `qfrc_passive`) and invoke `model.callbacks.passive` if registered (`mj_passive`).
pub fn passive(model: &MjModel, data: &mut MjData) {
    let full_nv = mjsize_usize(model.nv);
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nv_awake) < model.nv;
    let nv = if sleep_filter {
        idx(data.nv_awake)
    } else {
        full_nv
    };

    if sleep_filter {
        let awake = &data.dof_awake_ind[..nv];
        zero_ind(&mut data.qfrc_spring, awake);
        zero_ind(&mut data.qfrc_damper, awake);
        zero_ind(&mut data.qfrc_gravcomp, awake);
        zero_ind(&mut data.qfrc_fluid, awake);
        zero_ind(&mut data.qfrc_adhesion, awake);
        zero_ind(&mut data.qfrc_passive, awake);
    } else {
        zero(&mut data.qfrc_spring[..nv]);
        zero(&mut data.qfrc_damper[..nv]);
        zero(&mut data.qfrc_gravcomp[..nv]);
        zero(&mut data.qfrc_fluid[..nv]);
        zero(&mut data.qfrc_adhesion[..nv]);
        zero(&mut data.qfrc_passive[..nv]);
    }

    if model_disabled(model, DisableFlags::SPRING) && model_disabled(model, DisableFlags::DAMPER) {
        return;
    }

    let (has_gravcomp, has_fluid, has_adhesion) =
        with_slot::<PassiveScratch, _>(data, SLOT_PASSIVE, |data, sc| {
            springdamper_with_scratch(model, data, sc);
            let has_gravcomp = gravcomp(model, data);
            let has_fluid = fluid(model, data);
            let _ = contact_passive(model, data);
            let has_adhesion = adhesion_with_scratch(model, data, sc);
            (has_gravcomp, has_fluid, has_adhesion)
        });

    if sleep_filter {
        let awake = &data.dof_awake_ind[..nv];
        add_ind(
            &mut data.qfrc_passive,
            &data.qfrc_spring,
            &data.qfrc_damper,
            awake,
        );
        if has_fluid {
            add_to_ind(&mut data.qfrc_passive, &data.qfrc_fluid, awake);
        }
        if has_adhesion {
            add_to_ind(&mut data.qfrc_passive, &data.qfrc_adhesion, awake);
        }
    } else {
        add(
            &mut data.qfrc_passive[..nv],
            &data.qfrc_spring[..nv],
            &data.qfrc_damper[..nv],
        );
        if has_fluid {
            add_to(&mut data.qfrc_passive[..nv], &data.qfrc_fluid[..nv]);
        }
        if has_adhesion {
            add_to(&mut data.qfrc_passive[..nv], &data.qfrc_adhesion[..nv]);
        }
    }

    if has_gravcomp {
        for v in 0..nv {
            let dof = if sleep_filter {
                idx(data.dof_awake_ind[v])
            } else {
                v
            };
            if !model.jnt_actgravcomp[idx(model.dof_jntid[dof])] {
                data.qfrc_passive[dof] += data.qfrc_gravcomp[dof];
            }
        }
    }

    if let Some(ref cb) = model.callbacks.passive {
        let mut qfrc_buf = core::mem::take(&mut data.qfrc_passive);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cb(model, data, &mut qfrc_buf);
        }));
        data.qfrc_passive = qfrc_buf;
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
    }
}

// ------------------------------ Energy evaluation ------------------------------

/// Compute position-dependent potential energy `data.energy[0]` (gravity + joint/tendon/flex
/// springs + 1D rod bending) and set `data.flg_energypos = true` (`mj_energyPos`).
#[allow(clippy::too_many_lines)]
pub fn energy_pos(model: &MjModel, data: &mut MjData) {
    let nbody = mjsize_usize(model.nbody);
    let ntendon = mjsize_usize(model.ntendon);
    let nflex = mjsize_usize(model.nflex);

    data.energy[0] = 0.0;
    if !model_disabled(model, DisableFlags::GRAVITY) {
        for i in 1..nbody {
            data.energy[0] -=
                model.body_mass[i] * dot3(&model.opt.gravity, &slice3(&data.xipos, 3 * i));
        }
    }

    if !model_disabled(model, DisableFlags::SPRING) {
        for b in 1..nbody {
            let jnt_num = idx(model.body_jntnum[b]);
            if jnt_num == 0 {
                continue;
            }
            let jnt_start = idx(model.body_jntadr[b]);
            let jnt_end = jnt_start + jnt_num;
            for j in jnt_start..jnt_end {
                let stiffness = model.jnt_stiffness[j];
                let poly = &model.jnt_stiffnesspoly[MJ_NPOLY * j..MJ_NPOLY * (j + 1)];
                if stiffness == 0.0 && is_zero(poly) {
                    continue;
                }

                let mut padr = idx(model.jnt_qposadr[j]);
                let plastic_adr = usize::try_from(model.jnt_plasticadr[j]).ok();

                match JointType::try_from(model.jnt_type[j]) {
                    Ok(JointType::Free) => {
                        let qspring_lin = plastic_adr.map_or_else(
                            || slice3(&model.qpos_spring, padr),
                            |pa| slice3(&data.plastic, pa),
                        );
                        let dif = sub3(&slice3(&data.qpos, padr), &qspring_lin);
                        let x = norm3(&dif);
                        data.energy[0] += poly_potential(stiffness, poly, x, false);

                        padr += 3;
                        let qspring_rot = plastic_adr.map_or_else(
                            || slice4(&model.qpos_spring, padr),
                            |pa| slice4(&data.plastic, pa + 3),
                        );
                        let mut quat = slice4(&data.qpos, padr);
                        let _ = normalize4(&mut quat);
                        let rot_dif = sub_quat(&quat, &qspring_rot);
                        let rot_x = norm3(&rot_dif);
                        data.energy[0] += poly_potential(stiffness, poly, rot_x, false);
                    }
                    Ok(JointType::Ball) => {
                        let qspring_rot = plastic_adr.map_or_else(
                            || slice4(&model.qpos_spring, padr),
                            |pa| slice4(&data.plastic, pa),
                        );
                        let mut quat = slice4(&data.qpos, padr);
                        let _ = normalize4(&mut quat);
                        let dif = sub_quat(&quat, &qspring_rot);
                        let x = norm3(&dif);
                        data.energy[0] += poly_potential(stiffness, poly, x, false);
                    }
                    Ok(JointType::Slide | JointType::Hinge) => {
                        let qspring0 = plastic_adr
                            .map_or_else(|| model.qpos_spring[padr], |pa| data.plastic[pa]);
                        let x = data.qpos[padr] - qspring0;
                        data.energy[0] += poly_potential(stiffness, poly, x, false);
                    }
                    Err(_) => {}
                }
            }
        }

        // Tendon-level springs.
        for i in 0..ntendon {
            let stiffness = model.tendon_stiffness[i];
            let poly = &model.tendon_stiffnesspoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)];
            let length = data.ten_length[i];
            let [lower, upper] = usize::try_from(model.tendon_plasticadr[i]).map_or_else(
                |_| {
                    [
                        model.tendon_lengthspring[2 * i],
                        model.tendon_lengthspring[2 * i + 1],
                    ]
                },
                |pa| [data.plastic[pa], data.plastic[pa + 1]],
            );
            let x = if length > upper {
                length - upper
            } else if length < lower {
                length - lower
            } else {
                0.0
            };
            data.energy[0] += poly_potential(stiffness, poly, x, false);
        }

        // Flex-level edge springs and 1D rod bending energy.
        if nflex > 0 {
            with_slot::<PassiveScratch, _>(data, SLOT_PASSIVE, |data, sc| {
                for i in 0..nflex {
                    if model.flex_rigid[i] || model.flex_interp[i] != 0 {
                        continue;
                    }
                    let stiffness = model.flex_edgestiffness[i];
                    if stiffness != 0.0 && model.flex_edgenum[i] > 0 {
                        let edge_start = idx(model.flex_edgeadr[i]);
                        let edge_end = edge_start + idx(model.flex_edgenum[i]);
                        for e in edge_start..edge_end {
                            if !model.flexedge_rigid[e] {
                                let disp = model.flexedge_length0[e] - data.flexedge_length[e];
                                data.energy[0] += stiffness * disp * disp / 2.0;
                            }
                        }
                    }
                    if model.flex_dim[i] == 1 && model.flex_bendingadr[i] >= 0 {
                        data.energy[0] += rod_energy_with_scratch(model, data, i, &mut sc.rod.work);
                    }
                }
            });
        }
    }

    data.flg_energypos = true;
    #[cfg(feature = "extensions")]
    if data.flg_energyvel && data.energy_initial.is_none() {
        data.energy_initial = Some(data.energy[0] + data.energy[1]);
    }
}

/// Compute velocity-dependent kinetic energy `data.energy[1] = 0.5 * qvel^T * M * qvel` and set
/// `data.flg_energyvel = true` (`mj_energyVel`).
pub fn energy_vel(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    with_slot::<PassiveScratch, _>(data, SLOT_PASSIVE, |data, sc| {
        reuse_zero(&mut sc.energy_vec, nv);
        mul_m(model, data, &mut sc.energy_vec, &data.qvel[..nv]);
        data.energy[1] = dot(&sc.energy_vec, &data.qvel[..nv]) / 2.0;
    });
    data.flg_energyvel = true;
    #[cfg(feature = "extensions")]
    if data.flg_energypos && data.energy_initial.is_none() {
        data.energy_initial = Some(data.energy[0] + data.energy[1]);
    }
}

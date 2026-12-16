// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Constraint assembly, `Y` / `AR` dual projection, smooth impedance parameterization,
//! reference pseudo-accelerations, `Jdot * v` Coriolis bias, and 4-wide active-set force/cost
//! updates.
//!
//! Full safe-Rust port of `src/engine/engine_core_constraint.h` and
//! `src/engine/engine_core_constraint.c` (plus the column-based supernode sparse squaring kernels
//! `mju_sqrMatTDSparseSymbolic` and `mju_sqrMatTDSparseNumeric` from `src/engine/engine_util_sparse.c`)
//! for MuJoCo `4.1.1`. Contact parameter mixing and `mj_addContact` live in [`crate::contact_param`]
//! and are re-exported here so `crate::constraint` provides the complete public surface of
//! `engine_core_constraint.h`.
//!
//! Preserves C's IEEE-754 evaluation order and 4-lane `SIMD` reductions (`v4_addseq` sequential
//! `(((acc + l0) + l1) + l2) + l3` and `mju_dot` pairwise `(s0 + s2) + (s1 + s3)`) without fused
//! multiply-add contraction.

#![forbid(unsafe_code)]
#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use core::mem::{align_of, size_of};

use mujoco_types::{
    ConstraintState, ConstraintType, DisableFlags, EnableFlags, EqualityType, JointType, MJ_MAXIMP,
    MJ_MINIMP, MJ_MINVAL, MJ_NEQDATA, MJ_NIMP, MJ_NREF, MjContact, MjData, MjModel, MjSize,
    ObjType, Real, SleepState, WarningType, default_solref, usize_to_real,
};

pub use crate::contact_param::{
    add_contact, assign_friction, assign_imp, assign_margin, assign_ref, contact_param,
    mix_friction, mix_sol_imp, mix_sol_ref,
};
use crate::core_util::{
    MJ_MAX_FLEX_INTERP_W, body_chain, cdof_slide_is_eye, contact_body_weight,
    eff_flex_contact_possible, eff_use_qh, flex_body, flex_node_pos, is_dual, is_metric,
    is_pyramidal, is_sparse, jac_dif_pair, jac_disjoint_bodies, jac_dot, jac_dot_sparse,
    jac_sparse, jac_sum, merge_chain, model_disabled, model_enabled, mul_jac_t_vec, mul_jac_vec,
    rod_has_twist, warning,
};
use crate::flex_util::rod_contact_jac;
use crate::math::{
    add_scl, add_to_scl, add_to3, add3, copy, dot, dot3, mju_max, mju_min, mul_mat_vec,
    mul_mat_vec3, norm, normalize3, normalize4, scl, scl_in_place, scl3, sqr_mat_td, sub3,
    transpose, zero,
};
use crate::passive::def_gradient;
use crate::scratch::{SLOT_CONSTRAINT, reuse_zero, with_slot};
use crate::sleep::{dof_sleep_state, joint_sleep_state, sleep_state_or_awake, tendon_sleep_state};
use crate::solve::solve_m2_impl;
use crate::solver::{sqr_mat_td_sparse_numeric, sqr_mat_td_sparse_symbolic};
use crate::sparse::{
    add_to_scl_sparse_inc, combine_sparse, combine_sparse_count, dot_sparse_x3, merge_sorted,
    sparse2dense, super_sparse, transpose_sparse,
};
use crate::spatial::{
    cross, deriv_quat, mat_2_rot, mul_quat, mul_quat_axis, neg_quat, quat_2_vel, rot_vec_quat,
};

// ------------------------------ Basic index, scalar & slice helpers ------------------------------

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
const fn to_i32(u: usize) -> i32 {
    u as i32
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn real_to_i32(x: Real) -> i32 {
    x as i32
}

#[inline]
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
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

// ------------------------------ 4-wide IEEE-754 SIMD value helpers ------------------------------

type V4 = [Real; 4];
type Mask4 = [bool; 4];

#[inline]
const fn v4_splat(x: Real) -> V4 {
    [x, x, x, x]
}

#[inline]
const fn v4_set(a: Real, b: Real, c: Real, d: Real) -> V4 {
    [a, b, c, d]
}

#[inline]
const fn v4_load(src: &[Real]) -> V4 {
    [src[0], src[1], src[2], src[3]]
}

#[inline]
const fn v4_load3(src: &[Real]) -> V4 {
    [src[0], src[1], src[2], 0.0]
}

#[inline]
fn v4_store(dst: &mut [Real], v: V4) {
    dst[0] = v[0];
    dst[1] = v[1];
    dst[2] = v[2];
    dst[3] = v[3];
}

#[inline]
fn v4_add(a: V4, b: V4) -> V4 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline]
fn v4_sub(a: V4, b: V4) -> V4 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

#[inline]
fn v4_mul(a: V4, b: V4) -> V4 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}

#[inline]
fn v4_div(a: V4, b: V4) -> V4 {
    [a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]]
}

#[inline]
fn v4_sqrt(a: V4) -> V4 {
    [a[0].sqrt(), a[1].sqrt(), a[2].sqrt(), a[3].sqrt()]
}

/// Sequential 4-lane accumulation `(((acc + v[0]) + v[1]) + v[2]) + v[3]` matching `v4_addseq`.
#[inline]
fn v4_addseq(acc: Real, v: V4) -> Real {
    (((acc + v[0]) + v[1]) + v[2]) + v[3]
}

/// Flip the IEEE-754 sign bit of selected lanes matching `v4_xorsign(v, s0, s1, s2, s3)`.
#[inline]
#[allow(clippy::fn_params_excessive_bools)]
fn v4_xorsign(v: V4, s0: bool, s1: bool, s2: bool, s3: bool) -> V4 {
    [
        if s0 { -v[0] } else { v[0] },
        if s1 { -v[1] } else { v[1] },
        if s2 { -v[2] } else { v[2] },
        if s3 { -v[3] } else { v[3] },
    ]
}

#[inline]
#[allow(clippy::float_cmp)]
fn v4_cmpeq(a: V4, b: V4) -> Mask4 {
    [a[0] == b[0], a[1] == b[1], a[2] == b[2], a[3] == b[3]]
}

#[inline]
const fn v4_all(m: Mask4) -> bool {
    m[0] && m[1] && m[2] && m[3]
}

#[inline]
fn v4_cmplt(a: V4, b: V4) -> Mask4 {
    [a[0] < b[0], a[1] < b[1], a[2] < b[2], a[3] < b[3]]
}

#[inline]
fn v4_cmple(a: V4, b: V4) -> Mask4 {
    [a[0] <= b[0], a[1] <= b[1], a[2] <= b[2], a[3] <= b[3]]
}

#[inline]
fn v4_cmpge(a: V4, b: V4) -> Mask4 {
    [a[0] >= b[0], a[1] >= b[1], a[2] >= b[2], a[3] >= b[3]]
}

#[inline]
const fn v4_and(a: Mask4, b: Mask4) -> Mask4 {
    [a[0] && b[0], a[1] && b[1], a[2] && b[2], a[3] && b[3]]
}

#[inline]
const fn v4_or(a: Mask4, b: Mask4) -> Mask4 {
    [a[0] || b[0], a[1] || b[1], a[2] || b[2], a[3] || b[3]]
}

/// Mask operation `(!a) & b` matching `v4_andnot(a, b)` in `engine_simd.h`.
#[inline]
const fn v4_andnot(a: Mask4, b: Mask4) -> Mask4 {
    [!a[0] && b[0], !a[1] && b[1], !a[2] && b[2], !a[3] && b[3]]
}

#[inline]
const fn v4_movemask(m: Mask4) -> u8 {
    (m[0] as u8) | ((m[1] as u8) << 1) | ((m[2] as u8) << 2) | ((m[3] as u8) << 3)
}

#[inline]
fn v4_transpose(r0: &mut V4, r1: &mut V4, r2: &mut V4, r3: &mut V4) {
    let a = *r0;
    let b = *r1;
    let c = *r2;
    let d = *r3;
    *r0 = [a[0], b[0], c[0], d[0]];
    *r1 = [a[1], b[1], c[1], d[1]];
    *r2 = [a[2], b[2], c[2], d[2]];
    *r3 = [a[3], b[3], c[3], d[3]];
}

/// Deinterleave 4 contiguous 3-element blocks (`src[0..12]`) into `(c0, c1, c2)` (`v4_load4x3`).
#[inline]
fn v4_load4x3(src: &[Real]) -> (V4, V4, V4) {
    (
        [src[0], src[3], src[6], src[9]],
        [src[1], src[4], src[7], src[10]],
        [src[2], src[5], src[8], src[11]],
    )
}

/// 4-wide linear combination `(a0 * v0 + a1 * v1) + a2 * v2` matching `v4_lincomb3` without FMA.
#[inline]
fn v4_lincomb3(a0: Real, v0: V4, a1: Real, v1: V4, a2: Real, v2: V4) -> V4 {
    v4_add(
        v4_add(v4_mul(v4_splat(a0), v0), v4_mul(v4_splat(a1), v1)),
        v4_mul(v4_splat(a2), v2),
    )
}

// ------------------------------ Stack & persistent arena allocation ------------------------------

/// Reserve `count * size_of::<T>()` bytes on `data.arena`'s downward stack when `count > 0`,
/// updating `pstack`, `maxuse_stack`, and `maxuse_arena` identically to `mjSTACKALLOC`.
#[inline]
fn record_stack_alloc<T>(data: &mut MjData, count: usize) {
    if count > 0
        && let Some(bytes) = count.checked_mul(size_of::<T>())
    {
        let _ = data.arena.alloc_stack(bytes, align_of::<T>());
    }
}

/// Raise `WarningType::CnstrFull` and clear all `efc_*`, dual, and island state (`cnstrFull`).
#[inline]
fn cnstr_full(data: &mut MjData) {
    let info = i32::try_from(data.narena).unwrap_or(i32::MAX);
    warning(data, WarningType::CnstrFull, info);
    data.clear_efc();
}

/// Reserve `count * size_of::<T>()` bytes with `align_of::<T>()` on `data.arena` (`mj_arenaAllocByte`).
#[inline]
fn arena_reserve<T>(data: &mut MjData, count: usize) -> bool {
    let Some(bytes) = count.checked_mul(size_of::<T>()) else {
        return false;
    };
    data.arena.alloc_arena(bytes, align_of::<T>()).is_ok()
}

/// Allocate the 20 `MJDATA_ARENA_POINTERS_SOLVER` fields on `data.arena` in exact C order and byte
/// sizes and initialize the corresponding safe `Vec` fields on `data` (`arenaAllocEfc`).
fn arena_alloc_efc(model: &MjModel, data: &mut MjData) -> bool {
    let contact_bytes = idx(data.ncon) * size_of::<MjContact>();
    if data.arena.parena() >= contact_bytes {
        data.arena.truncate_arena(contact_bytes);
    } else {
        let gap = contact_bytes - data.arena.parena();
        if data.arena.alloc_arena(gap, 1).is_err() {
            cnstr_full(data);
            return false;
        }
    }

    let nefc = idx(data.nefc);
    let nj = mjsize_usize(i64::from(data.nJ));
    let ntendon = mjsize_usize(model.ntendon);
    let has_nv = model.nv > 0;
    let nefc_nv = if has_nv { nefc } else { 0 };
    let nj_nv = if has_nv { nj } else { 0 };

    // Exact `MJDATA_ARENA_POINTERS_SOLVER` allocation sequence from `include/mujoco/mjxmacro.h`
    // (`XNV` entries pass `0` bytes when `model.nv == 0`, preserving alignment side effects).
    let ok = arena_reserve::<i32>(data, nefc) // efc_type
        && arena_reserve::<i32>(data, nefc) // efc_id
        && arena_reserve::<i32>(data, nefc_nv) // efc_J_rownnz (XNV)
        && arena_reserve::<i32>(data, nefc_nv) // efc_J_rowadr (XNV)
        && arena_reserve::<i32>(data, nefc_nv) // efc_J_rowsuper (XNV)
        && arena_reserve::<i32>(data, nj_nv) // efc_J_colind (XNV)
        && arena_reserve::<Real>(data, nj_nv) // efc_J (XNV)
        && arena_reserve::<Real>(data, nefc) // efc_pos
        && arena_reserve::<Real>(data, nefc) // efc_margin
        && arena_reserve::<Real>(data, nefc) // efc_frictionloss
        && arena_reserve::<Real>(data, nefc) // efc_diagA
        && arena_reserve::<Real>(data, 4 * nefc) // efc_KBIP
        && arena_reserve::<Real>(data, nefc) // efc_D
        && arena_reserve::<Real>(data, nefc) // efc_R
        && arena_reserve::<i32>(data, ntendon) // tendon_efcadr
        && arena_reserve::<Real>(data, nefc) // efc_vel
        && arena_reserve::<Real>(data, nefc) // efc_aref
        && arena_reserve::<Real>(data, nefc) // efc_b
        && arena_reserve::<i32>(data, nefc) // efc_state
        && arena_reserve::<Real>(data, nefc); // efc_force

    if !ok {
        cnstr_full(data);
        return false;
    }

    data.efc_type.clear();
    data.efc_type.resize(nefc, 0);
    data.efc_id.clear();
    data.efc_id.resize(nefc, 0);
    data.efc_J_rownnz.clear();
    data.efc_J_rownnz.resize(nefc_nv, 0);
    data.efc_J_rowadr.clear();
    data.efc_J_rowadr.resize(nefc_nv, 0);
    data.efc_J_rowsuper.clear();
    data.efc_J_rowsuper.resize(nefc_nv, 0);
    data.efc_J_colind.clear();
    data.efc_J_colind.resize(nj_nv, 0);
    data.efc_J.clear();
    data.efc_J.resize(nj_nv, 0.0);
    data.efc_pos.clear();
    data.efc_pos.resize(nefc, 0.0);
    data.efc_margin.clear();
    data.efc_margin.resize(nefc, 0.0);
    data.efc_frictionloss.clear();
    data.efc_frictionloss.resize(nefc, 0.0);
    data.efc_diagA.clear();
    data.efc_diagA.resize(nefc, 0.0);
    data.efc_KBIP.clear();
    data.efc_KBIP.resize(4 * nefc, 0.0);
    data.efc_D.clear();
    data.efc_D.resize(nefc, 0.0);
    data.efc_R.clear();
    data.efc_R.resize(nefc, 0.0);
    data.tendon_efcadr.clear();
    data.tendon_efcadr.resize(ntendon, 0);
    data.efc_vel.clear();
    data.efc_vel.resize(nefc, 0.0);
    data.efc_aref.clear();
    data.efc_aref.resize(nefc, 0.0);
    data.efc_b.clear();
    data.efc_b.resize(nefc, 0.0);
    data.efc_state.clear();
    data.efc_state.resize(nefc, 0);
    data.efc_force.clear();
    data.efc_force.resize(nefc, 0.0);

    true
}

// ------------------------------ Reusable Scratch Buffers ------------------------------

/// Reusable chain-merging scratch buffers for `jac_sum_count` and `contact_jacobian_bodies`.
#[derive(Default)]
struct ChainMergeScratch {
    fallback: Vec<i32>,
    body_dofs: Vec<i32>,
    merged: Vec<i32>,
}

/// Reusable stack scratch buffers for flex/multi-body contacts (`mjContactScratch`).
#[derive(Default)]
struct ContactScratch {
    jac: Vec<Real>,
    jacdifp: Vec<Real>,
    jacdifr: Vec<Real>,
    chain: Vec<i32>,
}

/// Reusable per-`MjData` scratch buffers for constraint assembly, projection, regularization,
/// and `Jdot * v` (`SLOT_CONSTRAINT`).
#[derive(Default)]
struct ConstraintScratch {
    chain: Vec<i32>,
    chain2: Vec<i32>,
    jac0: Vec<Real>,
    jac1: Vec<Real>,
    jacdif: Vec<Real>,
    jacdot1: Vec<Real>,
    jacdot2: Vec<Real>,
    jacrdot1: Vec<Real>,
    jacrdot2: Vec<Real>,
    flex_xpos_e: Vec<Real>,
    flex_refpos_e: Vec<Real>,
    flex_elem_chain: Vec<i32>,
    flex_node_jac: Vec<Real>,
    flex_dsdx: Vec<Real>,
    flex_strain_jac: Vec<Real>,
    flex_dense_jac: Vec<Real>,
    flex_displ_e: Vec<Real>,
    flex_dof_used: Vec<bool>,
    flex_temp_chain: Vec<i32>,
    flex_blk_jac: Vec<Real>,
    con_diag: Vec<Real>,
    contact: ContactScratch,
    chain_merge: ChainMergeScratch,
    dm: Vec<Real>,
    dms: Vec<Real>,
    marker: Vec<i32>,
    sqrt_inv_d: Vec<Real>,
    yt_rownnz: Vec<i32>,
    yt_rowadr: Vec<i32>,
    yt_colind: Vec<i32>,
    yt_rowsuper: Vec<i32>,
    yt: Vec<Real>,
    diagind: Vec<i32>,
}

// ------------------------------ Flex strain cell, equality & row helpers ------------------------------

/// Populate flex-local 3D cell node indices `gindices[..npe]` (`mju_flexGatherCellState` index loop).
#[inline]
fn flex_gather_cell_indices(
    order: usize,
    cy: usize,
    cz: usize,
    ci: usize,
    cj: usize,
    ck: usize,
    gindices: &mut [i32],
) {
    let ny_g = cy * order + 1;
    let nz_g = cz * order + 1;
    let mut local = 0_usize;
    for li in 0..=order {
        let gi = ci * order + li;
        for lj in 0..=order {
            let gj = cj * order + lj;
            for lk in 0..=order {
                let gk = ck * order + lk;
                gindices[local] = to_i32(gi * ny_g * nz_g + gj * nz_g + gk);
                local += 1;
            }
        }
    }
}

/// Resolve 3D cell layout `(npe, neig)`, optional `gindices`, and stiffness slice (`flexStrainCell`).
fn flex_strain_cell<'a>(
    model: &'a MjModel,
    eq_id: usize,
    mut gindices: Option<&mut [i32]>,
) -> (usize, usize, Option<&'a [Real]>) {
    let f = idx(model.eq_obj1id[eq_id]);
    let order = idx(model.flex_interp[f]);
    let cy = idx(model.flex_cellnum[3 * f + 1]);
    let cz = idx(model.flex_cellnum[3 * f + 2]);
    let npe = (order + 1) * (order + 1) * (order + 1);
    let eq_data = &model.eq_data[MJ_NEQDATA * eq_id..MJ_NEQDATA * (eq_id + 1)];
    let ci = idx(real_to_i32(eq_data[0]));
    let cj = idx(real_to_i32(eq_data[1]));
    let ck = idx(real_to_i32(eq_data[2]));
    let elem_idx = ci * cy * cz + cj * cz + ck;
    let ndof_elem = 3 * npe;

    let (neig, k_elem) = if let Ok(sadr) = usize::try_from(model.flex_stiffnessadr[f]) {
        let base = sadr + elem_idx * ndof_elem * ndof_elem;
        let blk = &model.flex_stiffness[base..];
        let n_eig = usize::try_from(real_to_i32(blk[0]).max(0)).unwrap_or(0);
        (n_eig, Some(blk))
    } else {
        (0, None)
    };

    if let Some(ref mut gind) = gindices {
        flex_gather_cell_indices(order, cy, cz, ci, cj, ck, gind);
    }

    (npe, neig, k_elem)
}

/// Build per-cell combined sparse `DoF` chain (`scratch.flex_elem_chain`) and `3 * npc x cell_nnz`
/// node Jacobians (`scratch.flex_node_jac`), reading node positions from `scratch.flex_xpos_e`
/// (`cellNodeJac`).
fn cell_node_jac(
    model: &MjModel,
    data: &mut MjData,
    flex_id: usize,
    npc: usize,
    gindices: &[i32],
    nv: usize,
    scratch: &mut ConstraintScratch,
) -> usize {
    let nstart = idx(model.flex_nodeadr[flex_id]);
    let bodyid = &model.flex_nodebodyid[nstart..];

    record_stack_alloc::<i32>(data, nv);
    record_stack_alloc::<i32>(data, nv);
    reuse_zero(&mut scratch.flex_dof_used, nv);
    reuse_zero(&mut scratch.flex_temp_chain, nv);
    for n in 0..npc {
        let temp_nnz = body_chain(
            model,
            idx(bodyid[idx(gindices[n])]),
            &mut scratch.flex_temp_chain,
        );
        for &d_idx in &scratch.flex_temp_chain[..temp_nnz] {
            scratch.flex_dof_used[idx(d_idx)] = true;
        }
    }
    let mut cell_nnz = 0_usize;
    for (q, &used) in scratch.flex_dof_used.iter().enumerate() {
        if used {
            scratch.flex_elem_chain[cell_nnz] = to_i32(q);
            cell_nnz += 1;
        }
    }

    record_stack_alloc::<Real>(data, 3 * npc * cell_nnz);
    record_stack_alloc::<i32>(data, nv);
    record_stack_alloc::<Real>(data, 3 * nv);
    reuse_zero(&mut scratch.flex_node_jac, 3 * npc * cell_nnz);
    reuse_zero(&mut scratch.flex_temp_chain, nv);
    reuse_zero(&mut scratch.flex_blk_jac, 3 * nv);

    for n in 0..npc {
        let body = idx(bodyid[idx(gindices[n])]);
        let chain_n = body_chain(model, body, &mut scratch.flex_temp_chain);
        zero(&mut scratch.flex_blk_jac[..3 * chain_n]);
        let pt = slice3(&scratch.flex_xpos_e, 3 * n);
        jac_sparse(
            model,
            data,
            Some(&mut scratch.flex_blk_jac),
            None,
            &pt,
            body,
            chain_n,
            &scratch.flex_temp_chain,
            false,
        );
        for r in 0..3 {
            for k in 0..chain_n {
                let target = scratch.flex_temp_chain[k];
                for cc in 0..cell_nnz {
                    if scratch.flex_elem_chain[cc] == target {
                        scratch.flex_node_jac[(3 * n + r) * cell_nnz + cc] =
                            scratch.flex_blk_jac[r * chain_n + k];
                        break;
                    }
                }
            }
        }
    }

    cell_nnz
}

/// Contract world-frame `dSdx` (`3 * npc`) with `cell_node_jac` (`3 * npc x cell_nnz`) (`cellStrainJac`).
#[inline]
#[allow(clippy::float_cmp)]
fn cell_strain_jac(
    npc: usize,
    cell_nnz: usize,
    ds_dx: &[Real],
    cell_node_jac_mat: &[Real],
    strain_jac: &mut [Real],
) {
    zero(&mut strain_jac[..cell_nnz]);
    for n in 0..npc {
        for c in 0..3 {
            let w = ds_dx[3 * n + c];
            if w == 0.0 {
                continue;
            }
            let row = 3 * n + c;
            let base = row * cell_nnz;
            for k in 0..cell_nnz {
                strain_jac[k] += w * cell_node_jac_mat[base + k];
            }
        }
    }
}

/// Global anchor points `(pos1, pos2)` and `(body1, body2)` for `Connect` / `Weld` (`equalityAnchors`).
#[inline]
fn equality_anchors(
    model: &MjModel,
    data: &MjData,
    eq_id: usize,
) -> ([Real; 3], [Real; 3], usize, usize) {
    let eq_type = model.eq_type[eq_id];
    let obj1 = idx(model.eq_obj1id[eq_id]);
    if model.eq_objtype[eq_id] == (ObjType::Body as i32) {
        let obj2 = idx(model.eq_obj2id[eq_id]);
        let eq_data = &model.eq_data[MJ_NEQDATA * eq_id..MJ_NEQDATA * (eq_id + 1)];
        let (mut pos1, mut pos2) = if eq_type == (EqualityType::Connect as i32) {
            (
                mul_mat_vec3(&slice9(&data.xmat, 9 * obj1), &slice3(eq_data, 0)),
                mul_mat_vec3(&slice9(&data.xmat, 9 * obj2), &slice3(eq_data, 3)),
            )
        } else {
            (
                mul_mat_vec3(&slice9(&data.xmat, 9 * obj1), &slice3(eq_data, 3)),
                mul_mat_vec3(&slice9(&data.xmat, 9 * obj2), &slice3(eq_data, 0)),
            )
        };
        add_to3(&mut pos1, &slice3(&data.xpos, 3 * obj1));
        add_to3(&mut pos2, &slice3(&data.xpos, 3 * obj2));
        (pos1, pos2, obj1, obj2)
    } else if model.eq_obj2id[eq_id] >= 0 {
        let obj2 = idx(model.eq_obj2id[eq_id]);
        (
            slice3(&data.site_xpos, 3 * obj1),
            slice3(&data.site_xpos, 3 * obj2),
            idx(model.site_bodyid[obj1]),
            idx(model.site_bodyid[obj2]),
        )
    } else {
        (
            slice3(&data.site_xpos, 3 * obj1),
            [0.0 as Real; 3],
            idx(model.site_bodyid[obj1]),
            0,
        )
    }
}

/// Record the first constraint row address for tendon `id` (`recordTendonEfcAdr`).
#[inline]
fn record_tendon_efc_adr(data: &mut MjData, id: usize, efcadr: i32) {
    if data.tendon_efcadr[id] == -1 {
        data.tendon_efcadr[id] = efcadr;
    }
}

/// Append `size` rows to `data.efc_J` (dense or sparse CSR) and populate metadata (`mj_addConstraint`).
#[allow(clippy::float_cmp)]
fn add_constraint_row(
    model: &MjModel,
    data: &mut MjData,
    jac: &[Real],
    pos: Option<&[Real]>,
    margin: Option<&[Real]>,
    frictionloss: Real,
    size: usize,
    ctype: ConstraintType,
    id: i32,
    nv_chain: usize,
    chain: Option<&[i32]>,
) {
    let nv = mjsize_usize(model.nv);
    let nefc = idx(data.nefc);
    let ctype_i32 = ctype as i32;

    let mut empty = !matches!(
        ctype,
        ConstraintType::ContactFrictionless
            | ConstraintType::ContactPyramidal
            | ConstraintType::ContactElliptic
    );

    if is_sparse(model) {
        if nv_chain > 0 {
            empty = false;
        } else if empty {
            return;
        }
        let chain_slice = if nv_chain > 0 {
            chain.expect("chain required in sparse add_constraint_row when nv_chain > 0")
        } else {
            &[]
        };

        for i in 0..size {
            let row = nefc + i;
            let row_adr = if row > 0 {
                idx(data.efc_J_rowadr[row - 1]) + idx(data.efc_J_rownnz[row - 1])
            } else {
                0
            };
            data.efc_J_rowadr[row] = to_i32(row_adr);
            data.efc_J_rownnz[row] = to_i32(nv_chain);
            if nv_chain > 0 {
                data.efc_J_colind[row_adr..row_adr + nv_chain]
                    .copy_from_slice(&chain_slice[..nv_chain]);
                copy(
                    &mut data.efc_J[row_adr..row_adr + nv_chain],
                    &jac[i * nv_chain..(i + 1) * nv_chain],
                );
            }
        }
    } else {
        if empty {
            for &v in &jac[..size * nv] {
                if v != 0.0 {
                    empty = false;
                    break;
                }
            }
        }
        if !empty {
            let start = nefc * nv;
            copy(&mut data.efc_J[start..start + size * nv], &jac[..size * nv]);
        }
    }

    if empty {
        return;
    }

    for i in 0..size {
        let row = nefc + i;
        data.efc_pos[row] = pos.map_or(0.0, |p| p[i]);
        data.efc_margin[row] = margin.map_or(0.0, |m| m[i]);
        data.efc_frictionloss[row] = frictionloss;
        data.efc_type[row] = ctype_i32;
        data.efc_id[row] = id;
    }

    let size_i32 = to_i32(size);
    data.nefc += size_i32;
    match ctype {
        ConstraintType::Equality => data.ne += size_i32,
        ConstraintType::FrictionDof | ConstraintType::FrictionTendon => data.nf += size_i32,
        ConstraintType::LimitJoint | ConstraintType::LimitTendon => data.nl += size_i32,
        ConstraintType::ContactFrictionless
        | ConstraintType::ContactPyramidal
        | ConstraintType::ContactElliptic => {}
    }
}

/// Subtract the `Jdot * qvel` Coriolis correction from `result` for `Connect` and `Weld` equality
/// constraint rows in `0..data.ne` (`mj_Jdotv`).
pub fn jdotv(model: &MjModel, data: &mut MjData, result: &mut [Real]) {
    let nv = mjsize_usize(model.nv);
    let ne = idx(data.ne);
    if ne == 0 || nv == 0 {
        return;
    }

    with_slot::<ConstraintScratch, _>(data, SLOT_CONSTRAINT, |data, scratch| {
        let sparse = is_sparse(model);
        let mark = data.arena.mark_stack();
        if sparse {
            record_stack_alloc::<i32>(data, nv);
            reuse_zero(&mut scratch.chain, nv);
        }

        let mut has_jacdot = false;
        let mut has_jacrdot = false;

        let mut row = 0_usize;
        while row < ne {
            let eq_id_i32 = data.efc_id[row];
            let eq_id = idx(eq_id_i32);
            let eq_type = model.eq_type[eq_id];

            if eq_type == (EqualityType::Connect as i32) || eq_type == (EqualityType::Weld as i32) {
                let is_weld = eq_type == (EqualityType::Weld as i32);
                if !has_jacdot {
                    record_stack_alloc::<Real>(data, 3 * nv);
                    record_stack_alloc::<Real>(data, 3 * nv);
                    reuse_zero(&mut scratch.jacdot1, 3 * nv);
                    reuse_zero(&mut scratch.jacdot2, 3 * nv);
                    has_jacdot = true;
                }
                if is_weld && !has_jacrdot {
                    record_stack_alloc::<Real>(data, 3 * nv);
                    record_stack_alloc::<Real>(data, 3 * nv);
                    reuse_zero(&mut scratch.jacrdot1, 3 * nv);
                    reuse_zero(&mut scratch.jacrdot2, 3 * nv);
                    has_jacrdot = true;
                }

                let obj1 = idx(model.eq_obj1id[eq_id]);
                let obj2 = idx(model.eq_obj2id[eq_id]);
                let (pos1, pos2, body1, body2) = equality_anchors(model, data, eq_id);

                let mut jdv1 = [0.0 as Real; 3];
                let mut jdv2 = [0.0 as Real; 3];
                let mut jrdv1 = [0.0 as Real; 3];
                let mut jrdv2 = [0.0 as Real; 3];

                if sparse {
                    let nv_chain =
                        merge_chain(model, Some(&mut scratch.chain), body1, body2, false);
                    if nv_chain > 0 {
                        jac_dot_sparse(
                            model,
                            data,
                            Some(&mut scratch.jacdot1),
                            if is_weld {
                                Some(&mut scratch.jacrdot1)
                            } else {
                                None
                            },
                            &pos1,
                            body1,
                            nv_chain,
                            &scratch.chain,
                            false,
                        );
                        jac_dot_sparse(
                            model,
                            data,
                            Some(&mut scratch.jacdot2),
                            if is_weld {
                                Some(&mut scratch.jacrdot2)
                            } else {
                                None
                            },
                            &pos2,
                            body2,
                            nv_chain,
                            &scratch.chain,
                            false,
                        );

                        jdv1 = dot_sparse_x3(
                            &scratch.jacdot1[..nv_chain],
                            &scratch.jacdot1[nv_chain..2 * nv_chain],
                            &scratch.jacdot1[2 * nv_chain..3 * nv_chain],
                            &data.qvel,
                            nv_chain,
                            &scratch.chain,
                        );
                        jdv2 = dot_sparse_x3(
                            &scratch.jacdot2[..nv_chain],
                            &scratch.jacdot2[nv_chain..2 * nv_chain],
                            &scratch.jacdot2[2 * nv_chain..3 * nv_chain],
                            &data.qvel,
                            nv_chain,
                            &scratch.chain,
                        );
                        if is_weld {
                            jrdv1 = dot_sparse_x3(
                                &scratch.jacrdot1[..nv_chain],
                                &scratch.jacrdot1[nv_chain..2 * nv_chain],
                                &scratch.jacrdot1[2 * nv_chain..3 * nv_chain],
                                &data.qvel,
                                nv_chain,
                                &scratch.chain,
                            );
                            jrdv2 = dot_sparse_x3(
                                &scratch.jacrdot2[..nv_chain],
                                &scratch.jacrdot2[nv_chain..2 * nv_chain],
                                &scratch.jacrdot2[2 * nv_chain..3 * nv_chain],
                                &data.qvel,
                                nv_chain,
                                &scratch.chain,
                            );
                        }
                    }
                } else {
                    jac_dot(
                        model,
                        data,
                        Some(&mut scratch.jacdot1),
                        if is_weld {
                            Some(&mut scratch.jacrdot1)
                        } else {
                            None
                        },
                        &pos1,
                        body1,
                    );
                    jac_dot(
                        model,
                        data,
                        Some(&mut scratch.jacdot2),
                        if is_weld {
                            Some(&mut scratch.jacrdot2)
                        } else {
                            None
                        },
                        &pos2,
                        body2,
                    );

                    mul_mat_vec(&mut jdv1, &scratch.jacdot1, &data.qvel, 3, nv);
                    mul_mat_vec(&mut jdv2, &scratch.jacdot2, &data.qvel, 3, nv);
                    if is_weld {
                        mul_mat_vec(&mut jrdv1, &scratch.jacrdot1, &data.qvel, 3, nv);
                        mul_mat_vec(&mut jrdv2, &scratch.jacrdot2, &data.qvel, 3, nv);
                    }
                }

                result[row] -= jdv1[0] - jdv2[0];
                result[row + 1] -= jdv1[1] - jdv2[1];
                result[row + 2] -= jdv1[2] - jdv2[2];
                row += 3;

                if is_weld {
                    let eq_data = &model.eq_data[MJ_NEQDATA * eq_id..MJ_NEQDATA * (eq_id + 1)];
                    let torquescale = eq_data[10];
                    let is_body = model.eq_objtype[eq_id] == (ObjType::Body as i32);

                    let xq0 = slice4(&data.xquat, 4 * body1);
                    let xq1 = slice4(&data.xquat, 4 * body2);
                    let relpose = slice4(eq_data, 6);

                    let (q0, q1, q0r) = if is_body {
                        (xq0, xq1, mul_quat(&xq0, &relpose))
                    } else {
                        let qs0 = mul_quat(&xq0, &slice4(&model.site_quat, 4 * obj1));
                        let qs1 = mul_quat(&xq1, &slice4(&model.site_quat, 4 * obj2));
                        (qs0, qs1, qs0)
                    };
                    let negq1 = neg_quat(&q1);

                    let omega1 = slice3(&data.cvel, 6 * body1);
                    let omega2 = slice3(&data.cvel, 6 * body2);
                    let domega = sub3(&omega1, &omega2);

                    let qdot0 = deriv_quat(&q0, &omega1);
                    let qdot0r = if is_body {
                        mul_quat(&qdot0, &relpose)
                    } else {
                        qdot0
                    };
                    let qdot1 = deriv_quat(&q1, &omega2);
                    let negqdot1 = neg_quat(&qdot1);

                    let djrdv = sub3(&jrdv1, &jrdv2);

                    let t1a = mul_quat_axis(&negqdot1, &domega);
                    let t1 = mul_quat(&t1a, &q0r);

                    let t2a = mul_quat_axis(&negq1, &djrdv);
                    let t2 = mul_quat(&t2a, &q0r);

                    let t3a = mul_quat_axis(&negq1, &domega);
                    let t3 = mul_quat(&t3a, &qdot0r);

                    result[row] -= (t1[1] + t2[1] + t3[1]) * torquescale / 2.0;
                    result[row + 1] -= (t1[2] + t2[2] + t3[2]) * torquescale / 2.0;
                    result[row + 2] -= (t1[3] + t2[3] + t3[3]) * torquescale / 2.0;
                    row += 3;
                }
            } else {
                while row < ne && data.efc_id[row] == eq_id_i32 {
                    row += 1;
                }
            }
        }

        let _ = data.arena.free_stack(mark);
    });
}

// ------------------------------ Constraint Instantiation by Type ------------------------------

/// Return constraint row count (`size` or `0`), handling dense and DoF-less cases
/// (`addConstraintCount`).
#[inline]
fn add_constraint_count(model: &MjModel, size: usize, nv_chain: usize) -> usize {
    if !is_sparse(model) {
        if model.nv != 0 { size } else { 0 }
    } else if nv_chain > 0 {
        size
    } else {
        0
    }
}

/// Instantiate active equality constraints (`mj_instantiateEquality`).
#[allow(clippy::float_cmp)]
fn instantiate_equality(model: &MjModel, data: &mut MjData, scratch: &mut ConstraintScratch) {
    let sparse = is_sparse(model);
    let nv = mjsize_usize(model.nv);
    let neq = mjsize_usize(model.neq);

    if model_disabled(model, DisableFlags::EQUALITY) || model.nemax == 0 {
        return;
    }

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;

    let mark = data.arena.mark_stack();
    record_stack_alloc::<Real>(data, 6 * nv);
    record_stack_alloc::<Real>(data, 6 * nv);
    record_stack_alloc::<Real>(data, 6 * nv);
    if sparse {
        record_stack_alloc::<i32>(data, nv);
        record_stack_alloc::<i32>(data, nv);
    }

    reuse_zero(&mut scratch.jac0, 6 * nv);
    reuse_zero(&mut scratch.jac1, 6 * nv);
    reuse_zero(&mut scratch.jacdif, 6 * nv);
    if sparse {
        reuse_zero(&mut scratch.chain, nv);
        reuse_zero(&mut scratch.chain2, nv);
    }

    for i in 0..neq {
        if !data.eq_active[i] {
            continue;
        }
        if sleep_filter
            && sleep_state_or_awake(model, data, ObjType::Equality, i) == SleepState::Asleep
        {
            continue;
        }

        let eq_data = &model.eq_data[MJ_NEQDATA * i..MJ_NEQDATA * (i + 1)];
        let id0 = model.eq_obj1id[i];
        let id1 = model.eq_obj2id[i];
        let mut size = 0_usize;
        let mut nv_chain = 0_usize;
        let mut nv_chain2 = 0_usize;
        let mut cpos = [0.0 as Real; 6];

        match EqualityType::try_from(model.eq_type[i]) {
            Ok(EqualityType::Connect) => {
                let (pos0, pos1, body0, body1) = equality_anchors(model, data, i);
                let diff = sub3(&pos0, &pos1);
                cpos[0] = diff[0];
                cpos[1] = diff[1];
                cpos[2] = diff[2];

                let chain_opt = if sparse {
                    Some(scratch.chain.as_mut_slice())
                } else {
                    None
                };
                nv_chain = jac_dif_pair(
                    model,
                    data,
                    chain_opt,
                    body1,
                    body0,
                    &pos1,
                    &pos0,
                    Some(&mut scratch.jac1),
                    Some(&mut scratch.jac0),
                    Some(&mut scratch.jacdif),
                    None,
                    None,
                    None,
                    sparse,
                    false,
                );
                copy(
                    &mut scratch.jac0[..3 * nv_chain],
                    &scratch.jacdif[..3 * nv_chain],
                );
                size = 3;
            }
            Ok(EqualityType::Weld) => {
                let (pos0, pos1, body0, body1) = equality_anchors(model, data, i);
                let diff = sub3(&pos0, &pos1);
                cpos[0] = diff[0];
                cpos[1] = diff[1];
                cpos[2] = diff[2];

                let torquescale = eq_data[10];
                let chain_opt = if sparse {
                    Some(scratch.chain.as_mut_slice())
                } else {
                    None
                };
                let (j0p, j0r) = scratch.jac0.split_at_mut(3 * nv);
                let (j1p, j1r) = scratch.jac1.split_at_mut(3 * nv);
                let (jdp, jdr) = scratch.jacdif.split_at_mut(3 * nv);
                nv_chain = jac_dif_pair(
                    model,
                    data,
                    chain_opt,
                    body1,
                    body0,
                    &pos1,
                    &pos0,
                    Some(j1p),
                    Some(j0p),
                    Some(jdp),
                    Some(j1r),
                    Some(j0r),
                    Some(jdr),
                    sparse,
                    false,
                );
                copy(
                    &mut scratch.jac0[..3 * nv_chain],
                    &scratch.jacdif[..3 * nv_chain],
                );
                copy(
                    &mut scratch.jac0[3 * nv_chain..6 * nv_chain],
                    &scratch.jacdif[3 * nv..3 * nv + 3 * nv_chain],
                );

                let (quat, quat1) = if model.eq_objtype[i] == (ObjType::Body as i32) {
                    let relpose = slice4(eq_data, 6);
                    let q0 = slice4(&data.xquat, 4 * idx(id0));
                    let q1 = slice4(&data.xquat, 4 * idx(id1));
                    (mul_quat(&q0, &relpose), neg_quat(&q1))
                } else {
                    let qs0 = slice4(&data.site_xquat, 4 * idx(id0));
                    let qs1 = slice4(&data.site_xquat, 4 * idx(id1));
                    (qs0, neg_quat(&qs1))
                };

                let quat2 = mul_quat(&quat1, &quat);
                let rot_err = scl3(&[quat2[1], quat2[2], quat2[3]], torquescale);
                cpos[3] = rot_err[0];
                cpos[4] = rot_err[1];
                cpos[5] = rot_err[2];

                for j in 0..nv_chain {
                    let axis = [
                        scratch.jac0[3 * nv_chain + j],
                        scratch.jac0[4 * nv_chain + j],
                        scratch.jac0[5 * nv_chain + j],
                    ];
                    let q2 = mul_quat_axis(&quat1, &axis);
                    let q3 = mul_quat(&q2, &quat);
                    scratch.jac0[3 * nv_chain + j] = q3[1] / 2.0;
                    scratch.jac0[4 * nv_chain + j] = q3[2] / 2.0;
                    scratch.jac0[5 * nv_chain + j] = q3[3] / 2.0;
                }
                scl_in_place(&mut scratch.jac0[3 * nv_chain..6 * nv_chain], torquescale);
                size = 6;
            }
            Ok(EqualityType::Joint | EqualityType::Tendon) => {
                let is_joint = model.eq_type[i] == (EqualityType::Joint as i32);
                let mut pos = [0.0 as Real; 2];
                let mut rref = [0.0 as Real; 2];
                let nobj = if id1 >= 0 { 2 } else { 1 };
                let ids = [id0, id1];

                for j in 0..nobj {
                    let obj = idx(ids[j]);
                    let jac_j = if j == 0 {
                        &mut scratch.jac0
                    } else {
                        &mut scratch.jac1
                    };
                    let nv_j = if j == 0 {
                        &mut nv_chain
                    } else {
                        &mut nv_chain2
                    };
                    let ch_j = if j == 0 {
                        &mut scratch.chain
                    } else {
                        &mut scratch.chain2
                    };

                    if is_joint {
                        let qadr = idx(model.jnt_qposadr[obj]);
                        pos[j] = data.qpos[qadr];
                        rref[j] = model.qpos0[qadr];
                        if sparse {
                            *nv_j = 1;
                            ch_j[0] = model.jnt_dofadr[obj];
                            jac_j[0] = 1.0;
                        } else {
                            zero(&mut jac_j[..nv]);
                            jac_j[idx(model.jnt_dofadr[obj])] = 1.0;
                        }
                    } else {
                        pos[j] = data.ten_length[obj];
                        rref[j] = model.tendon_length0[obj];
                        if sparse {
                            let nnz_t = idx(model.ten_J_rownnz[obj]);
                            let adr_t = idx(model.ten_J_rowadr[obj]);
                            *nv_j = nnz_t;
                            ch_j[..nnz_t]
                                .copy_from_slice(&model.ten_J_colind[adr_t..adr_t + nnz_t]);
                            copy(&mut jac_j[..nnz_t], &data.ten_J[adr_t..adr_t + nnz_t]);
                        } else {
                            sparse2dense(
                                jac_j,
                                &data.ten_J,
                                1,
                                nv,
                                &model.ten_J_rownnz[obj..=obj],
                                &model.ten_J_rowadr[obj..=obj],
                                &model.ten_J_colind,
                            );
                        }
                    }
                }

                if id1 >= 0 {
                    let dif = pos[1] - rref[1];
                    let base_poly = eq_data[1] * dif
                        + eq_data[2] * dif * dif
                        + eq_data[3] * dif * dif * dif
                        + eq_data[4] * dif * dif * dif * dif;
                    let base_deriv = eq_data[1]
                        + 2.0 * eq_data[2] * dif
                        + 3.0 * eq_data[3] * dif * dif
                        + 4.0 * eq_data[4] * dif * dif * dif;
                    #[cfg(feature = "extensions")]
                    let (poly, deriv) = {
                        if eq_data[11] == 0.0 {
                            (base_poly, base_deriv)
                        } else {
                            let ext = &eq_data[5..mujoco_types::MJ_EXT_MAX_POLYCOEF];
                            let mut p = base_poly;
                            let mut d = base_deriv;
                            let dif2 = dif * dif;
                            let mut pow_prev = dif2 * dif2; // dif^4 = dif^(k-1) for k = 5
                            for (offset, &coef) in ext.iter().enumerate() {
                                let k = offset + 5;
                                let pow_k = pow_prev * dif;
                                if coef != 0.0 {
                                    p += coef * pow_k;
                                    d += usize_to_real(k) * coef * pow_prev;
                                }
                                pow_prev = pow_k;
                            }
                            (p, d)
                        }
                    };
                    #[cfg(not(feature = "extensions"))]
                    let (poly, deriv) = (base_poly, base_deriv);
                    cpos[0] = pos[0] - rref[0] - eq_data[0] - poly;
                    if sparse {
                        nv_chain = combine_sparse(
                            &mut scratch.jac0,
                            &scratch.jac1,
                            1.0,
                            -deriv,
                            nv_chain,
                            nv_chain2,
                            &mut scratch.chain,
                            &scratch.chain2,
                        );
                    } else {
                        add_to_scl(&mut scratch.jac0[..nv], &scratch.jac1[..nv], -deriv);
                    }
                } else {
                    cpos[0] = pos[0] - rref[0] - eq_data[0];
                }
                size = 1;
            }
            Ok(EqualityType::FlexStrain) => {
                let f = idx(id0);
                let nodenum = idx(model.flex_nodenum[f]);
                let interp = model.flex_interp[f];
                if interp <= 0 || nodenum == 0 {
                    continue;
                }
                let order = interp;
                assert!(
                    order <= 2,
                    "flex strain constraints only support order 1 and 2, got {order}"
                );

                let nstart = idx(model.flex_nodeadr[f]);
                let cell_mark = data.arena.mark_stack();

                let mut gindices = [0_i32; 125];
                let (npe, neig, k_elem_opt) = flex_strain_cell(model, i, Some(&mut gindices));
                let k_elem = k_elem_opt.unwrap_or(&[]);

                record_stack_alloc::<Real>(data, 3 * npe);
                record_stack_alloc::<Real>(data, 3 * npe);
                reuse_zero(&mut scratch.flex_xpos_e, 3 * npe);
                reuse_zero(&mut scratch.flex_refpos_e, 3 * npe);
                for n in 0..npe {
                    let gn = idx(gindices[n]);
                    let xp = flex_node_pos(model, data, f, gn + nstart);
                    scratch.flex_xpos_e[3 * n] = xp[0];
                    scratch.flex_xpos_e[3 * n + 1] = xp[1];
                    scratch.flex_xpos_e[3 * n + 2] = xp[2];
                    let r0 = slice3(&model.flex_node0, 3 * (gn + nstart));
                    scratch.flex_refpos_e[3 * n] = r0[0];
                    scratch.flex_refpos_e[3 * n + 1] = r0[1];
                    scratch.flex_refpos_e[3 * n + 2] = r0[2];
                }

                let center = [0.5 as Real, 0.5, 0.5];
                let mut mat = [0.0 as Real; 9];
                def_gradient(&mut mat, &center, &scratch.flex_xpos_e, order);
                for col in 0..3 {
                    let dc =
                        scratch.flex_refpos_e[3 * (npe - 1) + col] - scratch.flex_refpos_e[col];
                    if dc > MJ_MINVAL {
                        let inv = 1.0 / dc;
                        mat[col] *= inv;
                        mat[3 + col] *= inv;
                        mat[6 + col] *= inv;
                    }
                }
                let mut elem_quat = [1.0 as Real, 0.0, 0.0, 0.0];
                let _ = mat_2_rot(&mut elem_quat, &mat);
                elem_quat = neg_quat(&elem_quat);

                let mut all_simple = true;
                let mut all_eye = true;
                let mut node_da = [0_i32; 125];
                let mut order_idx = [0_usize; 125];
                let mut node_slot = [0_usize; 125];
                for n in 0..npe {
                    let b = idx(
                        model.body_weldid[idx(model.flex_nodebodyid[nstart + idx(gindices[n])])]
                    );
                    if model.body_simple[b] != 2 || model.body_dofnum[b] != 3 {
                        all_simple = false;
                        break;
                    }
                    node_da[n] = model.body_dofadr[b];
                    order_idx[n] = n;
                }
                if all_simple {
                    for k in 1..npe {
                        let key = order_idx[k];
                        let kd = node_da[key];
                        let mut j = k;
                        while j > 0 && node_da[order_idx[j - 1]] > kd {
                            order_idx[j] = order_idx[j - 1];
                            j -= 1;
                        }
                        order_idx[j] = key;
                    }
                    for k in 1..npe {
                        if node_da[order_idx[k]] == node_da[order_idx[k - 1]] {
                            all_simple = false;
                            break;
                        }
                    }
                }

                let elem_nnz = if all_simple {
                    let nnz = 3 * npe;
                    record_stack_alloc::<i32>(data, nnz);
                    reuse_zero(&mut scratch.flex_elem_chain, nnz);
                    for k in 0..npe {
                        let n = order_idx[k];
                        let da = node_da[n];
                        node_slot[n] = 3 * k;
                        scratch.flex_elem_chain[3 * k] = da;
                        scratch.flex_elem_chain[3 * k + 1] = da + 1;
                        scratch.flex_elem_chain[3 * k + 2] = da + 2;
                        if all_eye && !cdof_slide_is_eye(&data.cdof, idx(da)) {
                            all_eye = false;
                        }
                    }
                    nnz
                } else {
                    record_stack_alloc::<i32>(data, nv);
                    reuse_zero(&mut scratch.flex_elem_chain, nv);
                    let nnz_c = cell_node_jac(model, data, f, npe, &gindices[..npe], nv, scratch);
                    record_stack_alloc::<Real>(data, 3 * npe);
                    reuse_zero(&mut scratch.flex_dsdx, 3 * npe);
                    nnz_c
                };

                record_stack_alloc::<Real>(data, elem_nnz);
                reuse_zero(&mut scratch.flex_strain_jac, elem_nnz);

                if !sparse {
                    record_stack_alloc::<Real>(data, nv);
                    reuse_zero(&mut scratch.flex_dense_jac, nv);
                }

                let ndof_elem = 3 * npe;
                record_stack_alloc::<Real>(data, ndof_elem);
                reuse_zero(&mut scratch.flex_displ_e, ndof_elem);
                for n in 0..npe {
                    let xrot = rot_vec_quat(&slice3(&scratch.flex_xpos_e, 3 * n), &elem_quat);
                    scratch.flex_displ_e[3 * n] = xrot[0] - scratch.flex_refpos_e[3 * n];
                    scratch.flex_displ_e[3 * n + 1] = xrot[1] - scratch.flex_refpos_e[3 * n + 1];
                    scratch.flex_displ_e[3 * n + 2] = xrot[2] - scratch.flex_refpos_e[3 * n + 2];
                }
                let elem_quat_inv = neg_quat(&elem_quat);

                for eig in 0..neig {
                    let eigvec = &k_elem[(1 + eig * ndof_elem)..=((eig + 1) * ndof_elem)];
                    let mut residual: Real = 0.0;
                    for j in 0..ndof_elem {
                        residual += eigvec[j] * scratch.flex_displ_e[j];
                    }
                    cpos[0] = residual;

                    if all_simple {
                        if all_eye {
                            for n in 0..npe {
                                let v = rot_vec_quat(&slice3(eigvec, 3 * n), &elem_quat_inv);
                                let s = node_slot[n];
                                scratch.flex_strain_jac[s] = v[0];
                                scratch.flex_strain_jac[s + 1] = v[1];
                                scratch.flex_strain_jac[s + 2] = v[2];
                            }
                        } else {
                            for n in 0..npe {
                                let v = rot_vec_quat(&slice3(eigvec, 3 * n), &elem_quat_inv);
                                let da = idx(node_da[n]);
                                let s = node_slot[n];
                                scratch.flex_strain_jac[s] =
                                    dot3(&v, &slice3(&data.cdof, 6 * da + 3));
                                scratch.flex_strain_jac[s + 1] =
                                    dot3(&v, &slice3(&data.cdof, 6 * (da + 1) + 3));
                                scratch.flex_strain_jac[s + 2] =
                                    dot3(&v, &slice3(&data.cdof, 6 * (da + 2) + 3));
                            }
                        }
                    } else {
                        for n in 0..npe {
                            let v = rot_vec_quat(&slice3(eigvec, 3 * n), &elem_quat_inv);
                            scratch.flex_dsdx[3 * n] = v[0];
                            scratch.flex_dsdx[3 * n + 1] = v[1];
                            scratch.flex_dsdx[3 * n + 2] = v[2];
                        }
                        cell_strain_jac(
                            npe,
                            elem_nnz,
                            &scratch.flex_dsdx,
                            &scratch.flex_node_jac,
                            &mut scratch.flex_strain_jac,
                        );
                    }

                    if sparse {
                        add_constraint_row(
                            model,
                            data,
                            &scratch.flex_strain_jac,
                            Some(&cpos[..1]),
                            None,
                            0.0,
                            1,
                            ConstraintType::Equality,
                            to_i32(i),
                            elem_nnz,
                            Some(&scratch.flex_elem_chain[..elem_nnz]),
                        );
                    } else {
                        for k in 0..elem_nnz {
                            scratch.flex_dense_jac[idx(scratch.flex_elem_chain[k])] =
                                scratch.flex_strain_jac[k];
                        }
                        add_constraint_row(
                            model,
                            data,
                            &scratch.flex_dense_jac,
                            Some(&cpos[..1]),
                            None,
                            0.0,
                            1,
                            ConstraintType::Equality,
                            to_i32(i),
                            0,
                            None,
                        );
                        for k in 0..elem_nnz {
                            scratch.flex_dense_jac[idx(scratch.flex_elem_chain[k])] = 0.0;
                        }
                    }
                }

                let _ = data.arena.free_stack(cell_mark);
            }
            Ok(EqualityType::Flex) => {
                let f = idx(id0);
                let flex_edgeadr = idx(model.flex_edgeadr[f]);
                let flex_edgenum = idx(model.flex_edgenum[f]);
                for e in flex_edgeadr..flex_edgeadr + flex_edgenum {
                    if model.flexedge_rigid[e] {
                        continue;
                    }
                    cpos[0] = data.flexedge_length[e] - model.flexedge_length0[e];
                    if sparse {
                        let nnz_e = idx(model.flexedge_J_rownnz[e]);
                        let adr_e = idx(model.flexedge_J_rowadr[e]);
                        copy(
                            &mut scratch.jac0[..nnz_e],
                            &data.flexedge_J[adr_e..adr_e + nnz_e],
                        );
                        add_constraint_row(
                            model,
                            data,
                            &scratch.jac0[..nnz_e],
                            Some(&cpos[..1]),
                            None,
                            0.0,
                            1,
                            ConstraintType::Equality,
                            to_i32(i),
                            nnz_e,
                            Some(&model.flexedge_J_colind[adr_e..adr_e + nnz_e]),
                        );
                    } else {
                        sparse2dense(
                            &mut scratch.jac0,
                            &data.flexedge_J,
                            1,
                            nv,
                            &model.flexedge_J_rownnz[e..=e],
                            &model.flexedge_J_rowadr[e..=e],
                            &model.flexedge_J_colind,
                        );
                        add_constraint_row(
                            model,
                            data,
                            &scratch.jac0[..nv],
                            Some(&cpos[..1]),
                            None,
                            0.0,
                            1,
                            ConstraintType::Equality,
                            to_i32(i),
                            0,
                            None,
                        );
                    }
                }
            }
            #[cfg(feature = "extensions")]
            Ok(EqualityType::Distance) => {
                let g1 = idx(id0);
                let b1 = idx(model.geom_bodyid[g1]);
                let p1 = slice3(&data.geom_xpos, 3 * g1);
                let (b2, p2) = if id1 >= 0 {
                    let g2 = idx(id1);
                    (idx(model.geom_bodyid[g2]), slice3(&data.geom_xpos, 3 * g2))
                } else {
                    (0, [0.0 as Real; 3])
                };
                let dif = sub3(&p1, &p2);
                let dist = crate::math::norm3(&dif);
                let normal = if dist > MJ_MINVAL {
                    [dif[0] / dist, dif[1] / dist, dif[2] / dist]
                } else {
                    [1.0 as Real, 0.0 as Real, 0.0 as Real]
                };
                cpos[0] = dist - eq_data[0];

                let chain_opt = if sparse {
                    Some(scratch.chain.as_mut_slice())
                } else {
                    None
                };
                nv_chain = jac_dif_pair(
                    model,
                    data,
                    chain_opt,
                    b2,
                    b1,
                    &p2,
                    &p1,
                    Some(&mut scratch.jac1),
                    Some(&mut scratch.jac0),
                    Some(&mut scratch.jacdif),
                    None,
                    None,
                    None,
                    sparse,
                    false,
                );
                for k in 0..nv_chain {
                    scratch.jac0[k] = normal[0] * scratch.jacdif[k]
                        + normal[1] * scratch.jacdif[nv_chain + k]
                        + normal[2] * scratch.jacdif[2 * nv_chain + k];
                }
                size = 1;
            }
            #[cfg(not(feature = "extensions"))]
            Ok(EqualityType::Distance) => {
                panic!("invalid equality constraint type {}", model.eq_type[i]);
            }
            Ok(EqualityType::FlexVert) | Err(_) => {
                panic!("invalid equality constraint type {}", model.eq_type[i]);
            }
        }

        if size > 0 {
            let efcadr = data.nefc;
            add_constraint_row(
                model,
                data,
                &scratch.jac0,
                Some(&cpos[..size]),
                None,
                0.0,
                size,
                ConstraintType::Equality,
                to_i32(i),
                if sparse { nv_chain } else { 0 },
                if sparse {
                    Some(&scratch.chain[..nv_chain])
                } else {
                    None
                },
            );
            if model.eq_type[i] == (EqualityType::Tendon as i32) && data.nefc > efcadr {
                record_tendon_efc_adr(data, idx(id0), efcadr);
                if id1 >= 0 {
                    record_tendon_efc_adr(data, idx(id1), efcadr);
                }
            }
        }
    }

    let _ = data.arena.free_stack(mark);
}

/// Instantiate or pre-count frictional DoF and tendon constraints (`mj_instantiateFriction`).
#[allow(clippy::float_cmp)]
fn instantiate_friction(
    model: &MjModel,
    data: &mut MjData,
    count_only: bool,
    mut nnz_out: Option<&mut usize>,
    scratch: &mut ConstraintScratch,
) -> usize {
    let nv = mjsize_usize(model.nv);
    let ntendon = mjsize_usize(model.ntendon);
    let sparse = is_sparse(model);
    let mut nf = 0_usize;

    if model_disabled(model, DisableFlags::FRICTIONLOSS) {
        return 0;
    }

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;

    let mark = if count_only {
        None
    } else {
        let m = data.arena.mark_stack();
        record_stack_alloc::<Real>(data, nv);
        reuse_zero(&mut scratch.jac0, nv);
        Some(m)
    };

    for i in 0..nv {
        if model.dof_frictionloss[i] == 0.0 {
            continue;
        }
        if sleep_filter && dof_sleep_state(model, data, i) == SleepState::Asleep {
            continue;
        }
        if count_only {
            nf += add_constraint_count(model, 1, 1);
            if let Some(ref mut nnz) = nnz_out {
                **nnz += 1;
            }
        } else {
            let dof_i32 = to_i32(i);
            if sparse {
                scratch.jac0[0] = 1.0;
                add_constraint_row(
                    model,
                    data,
                    &scratch.jac0[..1],
                    None,
                    None,
                    model.dof_frictionloss[i],
                    1,
                    ConstraintType::FrictionDof,
                    dof_i32,
                    1,
                    Some(&[dof_i32]),
                );
            } else {
                zero(&mut scratch.jac0[..nv]);
                scratch.jac0[i] = 1.0;
                add_constraint_row(
                    model,
                    data,
                    &scratch.jac0[..nv],
                    None,
                    None,
                    model.dof_frictionloss[i],
                    1,
                    ConstraintType::FrictionDof,
                    dof_i32,
                    0,
                    None,
                );
            }
        }
    }

    for i in 0..ntendon {
        if model.tendon_frictionloss[i] <= 0.0 {
            continue;
        }
        if sleep_filter && tendon_sleep_state(model, data, i) == SleepState::Asleep {
            continue;
        }
        let nnz_t = idx(model.ten_J_rownnz[i]);
        if count_only {
            nf += add_constraint_count(model, 1, nnz_t);
            if let Some(ref mut nnz) = nnz_out {
                **nnz += nnz_t;
            }
        } else {
            let efcadr = data.nefc;
            if sparse {
                let adr_t = idx(model.ten_J_rowadr[i]);
                copy(
                    &mut scratch.jac0[..nnz_t],
                    &data.ten_J[adr_t..adr_t + nnz_t],
                );
                add_constraint_row(
                    model,
                    data,
                    &scratch.jac0[..nnz_t],
                    None,
                    None,
                    model.tendon_frictionloss[i],
                    1,
                    ConstraintType::FrictionTendon,
                    to_i32(i),
                    nnz_t,
                    Some(&model.ten_J_colind[adr_t..adr_t + nnz_t]),
                );
            } else {
                sparse2dense(
                    &mut scratch.jac0,
                    &data.ten_J,
                    1,
                    nv,
                    &model.ten_J_rownnz[i..=i],
                    &model.ten_J_rowadr[i..=i],
                    &model.ten_J_colind,
                );
                add_constraint_row(
                    model,
                    data,
                    &scratch.jac0[..nv],
                    None,
                    None,
                    model.tendon_frictionloss[i],
                    1,
                    ConstraintType::FrictionTendon,
                    to_i32(i),
                    0,
                    None,
                );
            }
            if data.nefc > efcadr {
                record_tendon_efc_adr(data, i, efcadr);
            }
        }
    }

    if let Some(m) = mark {
        let _ = data.arena.free_stack(m);
    }
    nf
}

/// Instantiate or pre-count joint and tendon limit constraints (`mj_instantiateLimit`).
fn instantiate_limit(
    model: &MjModel,
    data: &mut MjData,
    count_only: bool,
    mut nnz_out: Option<&mut usize>,
    scratch: &mut ConstraintScratch,
) -> usize {
    let nv = mjsize_usize(model.nv);
    let njnt = mjsize_usize(model.njnt);
    let ntendon = mjsize_usize(model.ntendon);
    let sparse = is_sparse(model);
    let mut nl = 0_usize;

    if model_disabled(model, DisableFlags::LIMIT) {
        return 0;
    }

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;

    let mark = if count_only {
        None
    } else {
        let m = data.arena.mark_stack();
        record_stack_alloc::<Real>(data, nv);
        reuse_zero(&mut scratch.jac0, nv);
        Some(m)
    };

    for i in 0..njnt {
        if !model.jnt_limited[i] {
            continue;
        }
        if sleep_filter && joint_sleep_state(model, data, i) == SleepState::Asleep {
            continue;
        }

        let margin = model.jnt_margin[i];
        let jtype = model.jnt_type[i];

        if jtype == (JointType::Slide as i32) || jtype == (JointType::Hinge as i32) {
            let value = data.qpos[idx(model.jnt_qposadr[i])];
            for side in [-1_i8, 1_i8] {
                let side_idx = idx(i32::from(side + 1) / 2);
                let side_r = Real::from(side);
                let dist = side_r * (model.jnt_range[2 * i + side_idx] - value);
                if dist < margin {
                    if count_only {
                        nl += add_constraint_count(model, 1, 1);
                        if let Some(ref mut nnz) = nnz_out {
                            **nnz += 1;
                        }
                    } else if sparse {
                        scratch.jac0[0] = -side_r;
                        let dof = model.jnt_dofadr[i];
                        add_constraint_row(
                            model,
                            data,
                            &scratch.jac0[..1],
                            Some(&[dist]),
                            Some(&[margin]),
                            0.0,
                            1,
                            ConstraintType::LimitJoint,
                            to_i32(i),
                            1,
                            Some(&[dof]),
                        );
                    } else {
                        zero(&mut scratch.jac0[..nv]);
                        scratch.jac0[idx(model.jnt_dofadr[i])] = -side_r;
                        add_constraint_row(
                            model,
                            data,
                            &scratch.jac0[..nv],
                            Some(&[dist]),
                            Some(&[margin]),
                            0.0,
                            1,
                            ConstraintType::LimitJoint,
                            to_i32(i),
                            0,
                            None,
                        );
                    }
                }
            }
        } else if jtype == (JointType::Ball as i32) {
            let adr = idx(model.jnt_qposadr[i]);
            let mut quat = slice4(&data.qpos, adr);
            normalize4(&mut quat);
            let mut angle_axis = quat_2_vel(&quat, 1.0);
            let value = normalize3(&mut angle_axis);
            let dist = mju_max(model.jnt_range[2 * i], model.jnt_range[2 * i + 1]) - value;

            if dist < margin {
                if count_only {
                    nl += add_constraint_count(model, 1, 3);
                    if let Some(ref mut nnz) = nnz_out {
                        **nnz += 3;
                    }
                } else if sparse {
                    let da = model.jnt_dofadr[i];
                    let chain = [da, da + 1, da + 2];
                    let neg = scl3(&angle_axis, -1.0);
                    scratch.jac0[0] = neg[0];
                    scratch.jac0[1] = neg[1];
                    scratch.jac0[2] = neg[2];
                    add_constraint_row(
                        model,
                        data,
                        &scratch.jac0[..3],
                        Some(&[dist]),
                        Some(&[margin]),
                        0.0,
                        1,
                        ConstraintType::LimitJoint,
                        to_i32(i),
                        3,
                        Some(&chain),
                    );
                } else {
                    zero(&mut scratch.jac0[..nv]);
                    let da = idx(model.jnt_dofadr[i]);
                    let neg = scl3(&angle_axis, -1.0);
                    scratch.jac0[da] = neg[0];
                    scratch.jac0[da + 1] = neg[1];
                    scratch.jac0[da + 2] = neg[2];
                    add_constraint_row(
                        model,
                        data,
                        &scratch.jac0[..nv],
                        Some(&[dist]),
                        Some(&[margin]),
                        0.0,
                        1,
                        ConstraintType::LimitJoint,
                        to_i32(i),
                        0,
                        None,
                    );
                }
            }
        }
    }

    for i in 0..ntendon {
        if !model.tendon_limited[i] {
            continue;
        }
        if sleep_filter && tendon_sleep_state(model, data, i) == SleepState::Asleep {
            continue;
        }

        let value = data.ten_length[i];
        let margin = model.tendon_margin[i];
        let nnz_t = idx(model.ten_J_rownnz[i]);

        for side in [-1_i8, 1_i8] {
            let side_idx = idx(i32::from(side + 1) / 2);
            let side_r = Real::from(side);
            let dist = side_r * (model.tendon_range[2 * i + side_idx] - value);
            if dist < margin {
                if count_only {
                    nl += add_constraint_count(model, 1, nnz_t);
                    if let Some(ref mut nnz) = nnz_out {
                        **nnz += nnz_t;
                    }
                } else {
                    let efcadr = data.nefc;
                    if sparse {
                        let adr_t = idx(model.ten_J_rowadr[i]);
                        scl(
                            &mut scratch.jac0[..nnz_t],
                            &data.ten_J[adr_t..adr_t + nnz_t],
                            -side_r,
                        );
                        add_constraint_row(
                            model,
                            data,
                            &scratch.jac0[..nnz_t],
                            Some(&[dist]),
                            Some(&[margin]),
                            0.0,
                            1,
                            ConstraintType::LimitTendon,
                            to_i32(i),
                            nnz_t,
                            Some(&model.ten_J_colind[adr_t..adr_t + nnz_t]),
                        );
                    } else {
                        sparse2dense(
                            &mut scratch.jac0,
                            &data.ten_J,
                            1,
                            nv,
                            &model.ten_J_rownnz[i..=i],
                            &model.ten_J_rowadr[i..=i],
                            &model.ten_J_colind,
                        );
                        scl_in_place(&mut scratch.jac0[..nv], -side_r);
                        add_constraint_row(
                            model,
                            data,
                            &scratch.jac0[..nv],
                            Some(&[dist]),
                            Some(&[margin]),
                            0.0,
                            1,
                            ConstraintType::LimitTendon,
                            to_i32(i),
                            0,
                            None,
                        );
                    }
                    if data.nefc > efcadr {
                        record_tendon_efc_adr(data, i, efcadr);
                    }
                }
            }
        }
    }

    if let Some(m) = mark {
        let _ = data.arena.free_stack(m);
    }
    nl
}

// ------------------------------ Contact Jacobian & Sparse Chain Helpers ------------------------------

/// Return `true` if all bodies in `body` are welded together or have no `DoFs` (`noDofs`).
#[inline]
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
        let b = idx(b_raw);
        let wid = if model.body_treeid[b] >= 0 {
            model.body_weldid[b]
        } else {
            0
        };
        if wid != wid0 {
            return false;
        }
    }
    true
}

/// Return `Some([b0, b1])` if `con` has a single non-interpolated, non-twist body per side
/// (`contactSingleBody`).
#[inline]
fn contact_single_body(model: &MjModel, con: &MjContact) -> Option<[i32; 2]> {
    let mut bid = [0_i32; 2];
    for side in 0..2 {
        if con.geom[side] >= 0 {
            bid[side] = model.geom_bodyid[idx(con.geom[side])];
        } else if con.vert[side] >= 0
            && model.flex_interp[idx(con.flex[side])] == 0
            && !rod_has_twist(model, idx(con.flex[side]))
        {
            let f = idx(con.flex[side]);
            bid[side] = model.flex_vertbodyid[idx(model.flex_vertadr[f]) + idx(con.vert[side])];
        } else {
            return None;
        }
    }
    Some(bid)
}

/// Return `(nrows, ConstraintType)` for a contact with given `dim` and cone mode (`contactRowInfo`).
#[inline]
const fn contact_row_info(dim: usize, ispyramid: bool) -> (usize, ConstraintType) {
    if dim == 1 {
        (1, ConstraintType::ContactFrictionless)
    } else if ispyramid {
        (2 * (dim - 1), ConstraintType::ContactPyramidal)
    } else {
        (dim, ConstraintType::ContactElliptic)
    }
}

/// Return last DoF index of `body`'s weld body, or `-1` if static (`bodyLastDof`).
#[inline]
fn body_last_dof(model: &MjModel, body: usize) -> i32 {
    let b = idx(model.body_weldid[body]);
    if model.body_dofnum[b] != 0 {
        model.body_dofadr[b] + model.body_dofnum[b] - 1
    } else {
        -1
    }
}

/// Count nonzeros in one body's sparse ancestor DoF chain (`contactSideNnz`).
#[inline]
fn contact_side_nnz(model: &MjModel, body: usize) -> usize {
    if model.body_simple[body] != 0 {
        return idx(model.body_dofnum[body]);
    }
    let mut da = body_last_dof(model, body);
    let mut n = 0_usize;
    while da >= 0 {
        da = model.dof_parentid[idx(da)];
        n += 1;
    }
    n
}

/// Count nonzeros between two same-tree `DoFs` down to their LCA (`sameTreeNnz`).
#[inline(never)]
fn same_tree_nnz(dof_parentid: &[i32], mut da1: i32, mut da2: i32) -> usize {
    let mut nv = 0_usize;
    while da1 != da2 {
        if da2 > da1 {
            da2 = dof_parentid[idx(da2)];
        } else {
            da1 = dof_parentid[idx(da1)];
        }
        nv += 1;
    }
    nv
}

/// Count nonzeros in the sparse DoF chain of a single-body-per-side contact (`contactPairNnz`).
#[inline]
fn contact_pair_nnz(model: &MjModel, b1: usize, b2: usize) -> usize {
    if model.body_treeid[b1] == model.body_treeid[b2] {
        same_tree_nnz(
            &model.dof_parentid,
            body_last_dof(model, b1),
            body_last_dof(model, b2),
        )
    } else {
        contact_side_nnz(model, b1) + contact_side_nnz(model, b2)
    }
}

/// Scratch-backed implementation of [`contact_jacobian_bodies`] (`mj_contactJacobianBodies`).
fn contact_jacobian_bodies_impl(
    model: &MjModel,
    data: &mut MjData,
    con: &MjContact,
    dim: usize,
    nb: usize,
    bid: &[i32],
    bweight: &[Real],
    jacdifp: Option<&mut [Real]>,
    mut jacdifr: Option<&mut [Real]>,
    mut chain: Option<&mut [i32]>,
    merge: &mut ChainMergeScratch,
) -> usize {
    if nb == 0 || no_dofs(model, &bid[..nb]) {
        return 0;
    }
    let Some(jdp) = jacdifp else {
        return if is_sparse(model) {
            let ch_ref: &mut [i32] = if let Some(ch) = chain.as_deref_mut() {
                ch
            } else {
                reuse_zero(&mut merge.fallback, mjsize_usize(model.nv));
                &mut merge.fallback
            };
            jac_sum_count(
                model,
                data,
                ch_ref,
                &bid[..nb],
                &mut merge.body_dofs,
                &mut merge.merged,
            )
        } else {
            mjsize_usize(model.nv)
        };
    };

    let rot = dim > 3 && jacdifr.is_some();
    let ch_ref: &mut [i32] = if let Some(ch) = chain {
        ch
    } else {
        reuse_zero(&mut merge.fallback, mjsize_usize(model.nv));
        &mut merge.fallback
    };
    let nv_out = jac_sum(
        model,
        data,
        ch_ref,
        &bid[..nb],
        &bweight[..nb],
        &con.pos,
        jdp,
        jacdifr.as_deref_mut(),
        rot,
    );
    if nv_out > 0 {
        let chain_slice: &[i32] = if is_sparse(model) {
            &ch_ref[..nv_out]
        } else {
            &[]
        };
        for side in 0..2 {
            if con.flex[side] >= 0 && rod_has_twist(model, idx(con.flex[side])) {
                rod_contact_jac(
                    model,
                    data,
                    con,
                    side,
                    nv_out,
                    chain_slice,
                    Some(&mut *jdp),
                    if rot { jacdifr.as_deref_mut() } else { None },
                );
            }
        }
    }
    nv_out
}

/// Compute contact Jacobian (or count `NV` only when `jacdifp` is `None`) from precomputed bodies
/// and signed weights (`mj_contactJacobianBodies`).
pub fn contact_jacobian_bodies(
    model: &MjModel,
    data: &mut MjData,
    con: &MjContact,
    dim: usize,
    nb: usize,
    bid: &[i32],
    bweight: &[Real],
    jacdifp: Option<&mut [Real]>,
    jacdifr: Option<&mut [Real]>,
    chain: Option<&mut [i32]>,
) -> usize {
    if nb == 0 || no_dofs(model, &bid[..nb]) {
        return 0;
    }
    if jacdifp.is_none() && !is_sparse(model) {
        return mjsize_usize(model.nv);
    }
    with_slot::<ConstraintScratch, _>(data, SLOT_CONSTRAINT, |data, scratch| {
        contact_jacobian_bodies_impl(
            model,
            data,
            con,
            dim,
            nb,
            bid,
            bweight,
            jacdifp,
            jacdifr,
            chain,
            &mut scratch.chain_merge,
        )
    })
}

/// Compute contact Jacobian difference for `con`, returning the number of affected `DoFs`
/// (`mj_contactJacobian`).
pub fn contact_jacobian(
    model: &MjModel,
    data: &mut MjData,
    con: &MjContact,
    dim: usize,
    jacdifp: &mut [Real],
    jacdifr: Option<&mut [Real]>,
    jac1p: Option<&mut [Real]>,
    jac2p: Option<&mut [Real]>,
    jac1r: Option<&mut [Real]>,
    jac2r: Option<&mut [Real]>,
    chain: Option<&mut [i32]>,
) -> usize {
    if let Some(body) = contact_single_body(model, con) {
        if no_dofs(model, &body) {
            return 0;
        }
        let b0 = idx(body[0]);
        let b1 = idx(body[1]);
        if dim > 3 && jacdifr.is_some() && jac1r.is_some() && jac2r.is_some() {
            jac_dif_pair(
                model,
                data,
                chain,
                b0,
                b1,
                &con.pos,
                &con.pos,
                jac1p,
                jac2p,
                Some(jacdifp),
                jac1r,
                jac2r,
                jacdifr,
                is_sparse(model),
                true,
            )
        } else {
            jac_dif_pair(
                model,
                data,
                chain,
                b0,
                b1,
                &con.pos,
                &con.pos,
                jac1p,
                jac2p,
                Some(jacdifp),
                None,
                None,
                None,
                is_sparse(model),
                true,
            )
        }
    } else {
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
        contact_jacobian_bodies(
            model,
            data,
            con,
            dim,
            nb,
            &bid[..nb],
            &bweight[..nb],
            Some(jacdifp),
            jacdifr,
            chain,
        )
    }
}

/// Populate contact constraint metadata rows starting at `nefc` (`setContactMeta`).
#[inline]
fn set_contact_meta(
    data: &mut MjData,
    con: &MjContact,
    conid: i32,
    nefc: usize,
    nrows: usize,
    ctype: ConstraintType,
) {
    if matches!(ctype, ConstraintType::ContactElliptic) {
        data.efc_pos[nefc] = con.dist;
        data.efc_margin[nefc] = con.includemargin;
        for r in 1..nrows {
            data.efc_pos[nefc + r] = 0.0;
            data.efc_margin[nefc + r] = 0.0;
        }
    } else {
        for r in 0..nrows {
            data.efc_pos[nefc + r] = con.dist;
            data.efc_margin[nefc + r] = con.includemargin;
        }
    }

    let ctype_i32 = ctype as i32;
    for r in 0..nrows {
        data.efc_frictionloss[nefc + r] = 0.0;
        data.efc_type[nefc + r] = ctype_i32;
        data.efc_id[nefc + r] = conid;
    }
}

/// Negate a 3x3 contact frame (`negFrame`).
#[inline]
fn neg_frame(frame: &[Real; 9]) -> [Real; 9] {
    [
        -frame[0], -frame[1], -frame[2], -frame[3], -frame[4], -frame[5], -frame[6], -frame[7],
        -frame[8],
    ]
}

/// Compute one DoF's translational contact Jacobian column (`computeContactDof`).
#[inline]
fn compute_contact_dof(cdof: &[Real], offset: &[Real; 3]) -> [Real; 3] {
    let tmp = cross(&slice3(cdof, 0), offset);
    add3(&slice3(cdof, 3), &tmp)
}

/// Write rotated `dim >= 2` translational contact Jacobian column into row-strided `j_mat` at
/// `col`, returning normal `j[0]` (`writeContactDof3`).
#[inline]
fn write_contact_dof3(
    j_mat: &mut [Real],
    stride: usize,
    col: usize,
    frame: &[Real; 9],
    friction: &[Real; 5],
    dim: usize,
    ispyramid: bool,
    jp: &[Real; 3],
) -> Real {
    let j = mul_mat_vec3(frame, jp);
    if ispyramid {
        let mu0 = friction[0];
        j_mat[col] = j[0] + j[1] * mu0;
        j_mat[stride + col] = j[0] + j[1] * (-mu0);
        if dim >= 3 {
            let mu1 = friction[1];
            j_mat[2 * stride + col] = j[0] + j[2] * mu1;
            j_mat[3 * stride + col] = j[0] + j[2] * (-mu1);
        }
    } else {
        j_mat[col] = j[0];
        j_mat[stride + col] = j[1];
        if dim >= 3 {
            j_mat[2 * stride + col] = j[2];
        }
    }
    j[0]
}

/// Write rotational contact Jacobian rows (`dim > 3`) for one DoF at `col` (`writeContactDofRot`).
#[inline]
fn write_contact_dof_rot(
    j_mat: &mut [Real],
    stride: usize,
    col: usize,
    frame: &[Real; 9],
    con: &MjContact,
    ispyramid: bool,
    j0: Real,
    jr: &[Real; 3],
) {
    let dim = idx(con.dim.min(6));
    if ispyramid {
        for k in 3..dim {
            let jk = dot3(&slice3(frame, 3 * (k - 3)), jr);
            let muk = con.friction[k - 1];
            j_mat[(2 * k - 2) * stride + col] = j0 + jk * muk;
            j_mat[(2 * k - 1) * stride + col] = j0 + jk * (-muk);
        }
    } else {
        for r in 3..dim {
            j_mat[r * stride + col] = dot3(&slice3(frame, 3 * (r - 3)), jr);
        }
    }
}

/// Rotate one DoF of a contact Jacobian into signed `frame` and write rows at `col`
/// (`writeContactDof`).
#[inline]
fn write_contact_dof(
    j_mat: &mut [Real],
    stride: usize,
    col: usize,
    frame: &[Real; 9],
    con: &MjContact,
    ispyramid: bool,
    jp: &[Real; 3],
    jr: &[Real; 3],
) {
    let dim = idx(con.dim);
    if dim == 1 {
        j_mat[col] = dot3(&slice3(frame, 0), jp);
    } else {
        let j0 = write_contact_dof3(j_mat, stride, col, frame, &con.friction, dim, ispyramid, jp);
        if dim > 3 {
            write_contact_dof_rot(j_mat, stride, col, frame, con, ispyramid, j0, jr);
        }
    }
}

/// Rotate `3 x nv_len` Jacobian rows by the first `nr` (`1..=3`) rows of `frame` (`rotateJac3`).
#[inline]
fn rotate_jac3(res: &mut [Real], frame: &[Real; 9], src: &[Real], nr: usize, nv_len: usize) {
    let s0 = &src[..nv_len];
    let s1 = &src[nv_len..2 * nv_len];
    let s2 = &src[2 * nv_len..3 * nv_len];

    if nr == 3 {
        let mut c = 0_usize;
        while c + 4 <= nv_len {
            let v0 = v4_load(&s0[c..]);
            let v1 = v4_load(&s1[c..]);
            let v2 = v4_load(&s2[c..]);
            v4_store(
                &mut res[c..],
                v4_lincomb3(frame[0], v0, frame[1], v1, frame[2], v2),
            );
            v4_store(
                &mut res[nv_len + c..],
                v4_lincomb3(frame[3], v0, frame[4], v1, frame[5], v2),
            );
            v4_store(
                &mut res[2 * nv_len + c..],
                v4_lincomb3(frame[6], v0, frame[7], v1, frame[8], v2),
            );
            c += 4;
        }
        while c < nv_len {
            let v0 = s0[c];
            let v1 = s1[c];
            let v2 = s2[c];
            res[c] = frame[0] * v0 + frame[1] * v1 + frame[2] * v2;
            res[nv_len + c] = frame[3] * v0 + frame[4] * v1 + frame[5] * v2;
            res[2 * nv_len + c] = frame[6] * v0 + frame[7] * v1 + frame[8] * v2;
            c += 1;
        }
    } else {
        for r in 0..nr {
            let f0 = frame[3 * r];
            let f1 = frame[3 * r + 1];
            let f2 = frame[3 * r + 2];
            let base = r * nv_len;
            let mut c = 0_usize;
            while c + 4 <= nv_len {
                let v0 = v4_load(&s0[c..]);
                let v1 = v4_load(&s1[c..]);
                let v2 = v4_load(&s2[c..]);
                v4_store(&mut res[base + c..], v4_lincomb3(f0, v0, f1, v1, f2, v2));
                c += 4;
            }
            while c < nv_len {
                res[base + c] = f0 * s0[c] + f1 * s1[c] + f2 * s2[c];
                c += 1;
            }
        }
    }
}

// ------------------------------ Contact Instantiation (Dense, Sparse & Flex) ------------------------------

/// General (flex/multi-body) contact instantiation (`instantiateContactGeneral`).
#[inline(never)]
fn instantiate_contact_general(
    model: &MjModel,
    data: &mut MjData,
    conid: usize,
    sparse: bool,
    ispyramid: bool,
    contact_allocated: &mut bool,
    contact: &mut ContactScratch,
    chain_merge: &mut ChainMergeScratch,
    mut con_diag: Option<&mut [Real]>,
) {
    let con = data.contact[conid];
    let dim = idx(con.dim);
    let nv = mjsize_usize(model.nv);

    if !*contact_allocated {
        record_stack_alloc::<Real>(data, 6 * nv);
        record_stack_alloc::<Real>(data, 3 * nv);
        record_stack_alloc::<Real>(data, 3 * nv);
        if sparse {
            record_stack_alloc::<i32>(data, nv);
        }
        reuse_zero(&mut contact.jac, 6 * nv);
        reuse_zero(&mut contact.jacdifp, 3 * nv);
        reuse_zero(&mut contact.jacdifr, 3 * nv);
        if sparse {
            reuse_zero(&mut contact.chain, nv);
        }
        *contact_allocated = true;
    }

    let mut bid = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
    let mut bweight = [0.0 as Real; 2 * MJ_MAX_FLEX_INTERP_W];
    let nb0 = contact_body_weight(model, data, &con, 0, &mut bid, Some(&mut bweight));
    let nb1 = contact_body_weight(
        model,
        data,
        &con,
        1,
        &mut bid[nb0..],
        Some(&mut bweight[nb0..]),
    );
    let nb = nb0 + nb1;
    if let Some(ref mut diag) = con_diag {
        let mut tran: Real = 0.0;
        let mut rot: Real = 0.0;
        for k in 0..nb {
            let b = idx(bid[k]);
            tran += model.body_invweight0[2 * b] * bweight[k];
            rot += model.body_invweight0[2 * b + 1] * bweight[k];
        }
        diag[2 * conid] = tran;
        diag[2 * conid + 1] = rot;
    }
    scl_in_place(&mut bweight[..nb0], -1.0);
    let chain_opt = if sparse {
        Some(contact.chain.as_mut_slice())
    } else {
        None
    };
    let nv_out = contact_jacobian_bodies_impl(
        model,
        data,
        &con,
        dim,
        nb,
        &bid[..nb],
        &bweight[..nb],
        Some(&mut contact.jacdifp),
        Some(&mut contact.jacdifr),
        chain_opt,
        chain_merge,
    );

    if nv_out == 0 {
        data.contact[conid].efc_address = -1;
        data.contact[conid].exclude = 3;
        return;
    }

    let tran_rows = if dim > 1 { dim.min(3) } else { 1 };
    rotate_jac3(
        &mut contact.jac,
        &con.frame,
        &contact.jacdifp,
        tran_rows,
        nv_out,
    );
    if dim > 3 {
        rotate_jac3(
            &mut contact.jac[3 * nv_out..],
            &con.frame,
            &contact.jacdifr,
            dim - 3,
            nv_out,
        );
    }

    let chain_slice = if sparse {
        Some(&contact.chain[..nv_out])
    } else {
        None
    };
    let nv_arg = if sparse { nv_out } else { 0 };
    let conid_i32 = to_i32(conid);

    if dim == 1 {
        add_constraint_row(
            model,
            data,
            &contact.jac[..nv_out],
            Some(&[con.dist]),
            Some(&[con.includemargin]),
            0.0,
            1,
            ConstraintType::ContactFrictionless,
            conid_i32,
            nv_arg,
            chain_slice,
        );
    } else if ispyramid {
        let cpos = [con.dist, con.dist];
        let cmargin = [con.includemargin, con.includemargin];
        for k in 1..dim {
            let fri = con.friction[k - 1];
            add_scl(
                &mut contact.jacdifp[..nv_out],
                &contact.jac[..nv_out],
                &contact.jac[k * nv_out..(k + 1) * nv_out],
                fri,
            );
            add_scl(
                &mut contact.jacdifp[nv_out..2 * nv_out],
                &contact.jac[..nv_out],
                &contact.jac[k * nv_out..(k + 1) * nv_out],
                -fri,
            );
            add_constraint_row(
                model,
                data,
                &contact.jacdifp[..2 * nv_out],
                Some(&cpos),
                Some(&cmargin),
                0.0,
                2,
                ConstraintType::ContactPyramidal,
                conid_i32,
                nv_arg,
                chain_slice,
            );
        }
    } else {
        let mut cpos = [0.0 as Real; 6];
        let mut cmargin = [0.0 as Real; 6];
        cpos[0] = con.dist;
        cmargin[0] = con.includemargin;
        add_constraint_row(
            model,
            data,
            &contact.jac[..dim * nv_out],
            Some(&cpos[..dim]),
            Some(&cmargin[..dim]),
            0.0,
            dim,
            ConstraintType::ContactElliptic,
            conid_i32,
            nv_arg,
            chain_slice,
        );
    }
}

/// Dense single-body-per-side contact instantiation (`instantiateContactDense`).
fn instantiate_contact_dense(
    model: &MjModel,
    data: &mut MjData,
    con: &MjContact,
    conid: i32,
    bid: [i32; 2],
    ispyramid: bool,
) {
    let nv = mjsize_usize(model.nv);
    let dim = idx(con.dim);
    let nefc = idx(data.nefc);
    let b0 = idx(bid[0]);
    let b1 = idx(bid[1]);
    let mut da1 = body_last_dof(model, b0);
    let mut da2 = body_last_dof(model, b1);

    let offset1 = if da1 >= 0 {
        sub3(
            &con.pos,
            &slice3(&data.subtree_com, 3 * idx(model.body_rootid[b0])),
        )
    } else {
        [0.0; 3]
    };
    let offset2 = if da2 >= 0 {
        sub3(
            &con.pos,
            &slice3(&data.subtree_com, 3 * idx(model.body_rootid[b1])),
        )
    } else {
        [0.0; 3]
    };

    let (nrows, ctype) = contact_row_info(dim, ispyramid);
    let j_start = nefc * nv;
    let j_slice = &mut data.efc_J[j_start..j_start + nrows * nv];
    zero(j_slice);

    let frame = &con.frame;
    let dof_parentid = &model.dof_parentid;
    let cdof_all = &data.cdof;

    while da1 >= 0 || da2 >= 0 {
        if da1 == da2 {
            break;
        }
        let dof: usize;
        let jp: [Real; 3];
        let mut jr = [0.0 as Real; 3];

        if da2 > da1 {
            dof = idx(da2);
            da2 = dof_parentid[dof];
            let cdof = &cdof_all[6 * dof..6 * dof + 6];
            let tmp = cross(&slice3(cdof, 0), &offset2);
            jp = add3(&slice3(cdof, 3), &tmp);
            if dim > 3 {
                jr = slice3(cdof, 0);
            }
        } else {
            dof = idx(da1);
            da1 = dof_parentid[dof];
            let cdof = &cdof_all[6 * dof..6 * dof + 6];
            let c_off = cross(&slice3(cdof, 0), &offset1);
            let tmp = add3(&slice3(cdof, 3), &c_off);
            jp = scl3(&tmp, -1.0);
            if dim > 3 {
                jr = scl3(&slice3(cdof, 0), -1.0);
            }
        }

        if dim == 1 {
            j_slice[dof] = dot3(&slice3(frame, 0), &jp);
        } else {
            let j = mul_mat_vec3(frame, &jp);
            if ispyramid {
                let mu0 = con.friction[0];
                j_slice[dof] = j[0] + j[1] * mu0;
                j_slice[nv + dof] = j[0] + j[1] * (-mu0);
                if dim >= 3 {
                    let mu1 = con.friction[1];
                    j_slice[2 * nv + dof] = j[0] + j[2] * mu1;
                    j_slice[3 * nv + dof] = j[0] + j[2] * (-mu1);
                }
                if dim > 3 {
                    for k in 3..dim {
                        let jk = dot3(&slice3(frame, 3 * (k - 3)), &jr);
                        let muk = con.friction[k - 1];
                        j_slice[(2 * k - 2) * nv + dof] = j[0] + jk * muk;
                        j_slice[(2 * k - 1) * nv + dof] = j[0] + jk * (-muk);
                    }
                }
            } else {
                j_slice[dof] = j[0];
                j_slice[nv + dof] = j[1];
                if dim >= 3 {
                    j_slice[2 * nv + dof] = j[2];
                }
                if dim > 3 {
                    for r in 3..dim {
                        j_slice[r * nv + dof] = dot3(&slice3(frame, 3 * (r - 3)), &jr);
                    }
                }
            }
        }
    }

    set_contact_meta(data, con, conid, nefc, nrows, ctype);
    data.nefc = to_i32(nefc + nrows);
}

/// Write one simple body's `DoFs` into shifted sparse `j_mat` and `ind` (`writeContactSimpleSide`).
#[inline(never)]
fn write_contact_simple_side(
    model: &MjModel,
    cdof_all: &[Real],
    subtree_com: &[Real],
    con: &MjContact,
    ispyramid: bool,
    j_mat: &mut [Real],
    ind: &mut [i32],
    nv_stride: usize,
    body: usize,
    frame: &[Real; 9],
) {
    let adr = idx(model.body_dofadr[body]);
    let n = idx(model.body_dofnum[body]);
    let dim = idx(con.dim);

    for k in 0..n {
        ind[k] = to_i32(adr + k);
    }

    if model.body_simple[body] == 2 {
        let jr = [0.0 as Real; 3];
        for k in 0..n {
            let jp = slice3(cdof_all, 6 * (adr + k) + 3);
            write_contact_dof(j_mat, nv_stride, k, frame, con, ispyramid, &jp, &jr);
        }
        return;
    }

    let offset = sub3(
        &con.pos,
        &slice3(subtree_com, 3 * idx(model.body_rootid[body])),
    );

    let mut k0 = 0_usize;
    if model.body_jntnum[body] == 1
        && model.jnt_type[idx(model.body_jntadr[body])] == (JointType::Free as i32)
    {
        k0 = 3;
        if dim == 1 {
            j_mat[0] = frame[0];
            j_mat[1] = frame[1];
            j_mat[2] = frame[2];
        } else if ispyramid {
            let mu0 = con.friction[0];
            let mu1 = con.friction[1];
            for k in 0..3 {
                let j0 = frame[k];
                let j1 = frame[3 + k];
                let j2 = frame[6 + k];
                j_mat[k] = j0 + j1 * mu0;
                j_mat[nv_stride + k] = j0 + j1 * (-mu0);
                if dim >= 3 {
                    j_mat[2 * nv_stride + k] = j0 + j2 * mu1;
                    j_mat[3 * nv_stride + k] = j0 + j2 * (-mu1);
                }
                for r in 3..dim {
                    j_mat[(2 * r - 2) * nv_stride + k] = j0;
                    j_mat[(2 * r - 1) * nv_stride + k] = j0;
                }
            }
        } else {
            j_mat[0] = frame[0];
            j_mat[1] = frame[1];
            j_mat[2] = frame[2];
            j_mat[nv_stride] = frame[3];
            j_mat[nv_stride + 1] = frame[4];
            j_mat[nv_stride + 2] = frame[5];
            if dim >= 3 {
                j_mat[2 * nv_stride] = frame[6];
                j_mat[2 * nv_stride + 1] = frame[7];
                j_mat[2 * nv_stride + 2] = frame[8];
            }
            for r in 3..dim {
                j_mat[r * nv_stride] = 0.0;
                j_mat[r * nv_stride + 1] = 0.0;
                j_mat[r * nv_stride + 2] = 0.0;
            }
        }
    }

    if dim == 3 {
        for k in k0..n {
            let jp = compute_contact_dof(&cdof_all[6 * (adr + k)..], &offset);
            let _ =
                write_contact_dof3(j_mat, nv_stride, k, frame, &con.friction, 3, ispyramid, &jp);
        }
    } else {
        for k in k0..n {
            let cdof = &cdof_all[6 * (adr + k)..];
            let jp = compute_contact_dof(cdof, &offset);
            let jr = slice3(cdof, 0);
            write_contact_dof(j_mat, nv_stride, k, frame, con, ispyramid, &jp, &jr);
        }
    }
}

/// Write articulated ancestor chain into shifted sparse `j_mat` and `ind`
/// (`writeContactChainSparse`).
#[inline(never)]
fn write_contact_chain_sparse(
    model: &MjModel,
    cdof_all: &[Real],
    subtree_com: &[Real],
    con: &MjContact,
    ispyramid: bool,
    j_mat: &mut [Real],
    ind: &mut [i32],
    nv_stride: usize,
    n: usize,
    body: usize,
    frame: &[Real; 9],
) {
    let mut da = body_last_dof(model, body);
    let offset = sub3(
        &con.pos,
        &slice3(subtree_com, 3 * idx(model.body_rootid[body])),
    );

    for ci in (0..n).rev() {
        let dof = idx(da);
        da = model.dof_parentid[dof];
        ind[ci] = to_i32(dof);
        let cdof = &cdof_all[6 * dof..];
        let jp = compute_contact_dof(cdof, &offset);
        let jr = slice3(cdof, 0);
        write_contact_dof(j_mat, nv_stride, ci, frame, con, ispyramid, &jp, &jr);
    }
}

/// Write one sparse contact side into shifted `j_mat` and `ind` (`writeContactSideSparse`).
#[inline]
fn write_contact_side_sparse(
    model: &MjModel,
    cdof_all: &[Real],
    subtree_com: &[Real],
    con: &MjContact,
    ispyramid: bool,
    j_mat: &mut [Real],
    ind: &mut [i32],
    nv_stride: usize,
    n: usize,
    body: usize,
    frame: &[Real; 9],
) {
    if model.body_simple[body] == 2 && con.dim == 1 {
        let adr = idx(model.body_dofadr[body]);
        let f0 = slice3(frame, 0);
        for k in 0..n {
            ind[k] = to_i32(adr + k);
            j_mat[k] = dot3(&f0, &slice3(cdof_all, 6 * (adr + k) + 3));
        }
        return;
    }

    if model.body_simple[body] != 0 {
        write_contact_simple_side(
            model,
            cdof_all,
            subtree_com,
            con,
            ispyramid,
            j_mat,
            ind,
            nv_stride,
            body,
            frame,
        );
    } else {
        write_contact_chain_sparse(
            model,
            cdof_all,
            subtree_com,
            con,
            ispyramid,
            j_mat,
            ind,
            nv_stride,
            n,
            body,
            frame,
        );
    }
}

/// Merge two same-tree ancestor chains into sparse `j_mat` and `ind` (`writeContactSameTreeSparse`).
#[inline(never)]
fn write_contact_same_tree_sparse(
    model: &MjModel,
    cdof_all: &[Real],
    subtree_com: &[Real],
    con: &MjContact,
    ispyramid: bool,
    j_mat: &mut [Real],
    ind: &mut [i32],
    bid: [i32; 2],
) -> usize {
    let b0 = idx(bid[0]);
    let b1 = idx(bid[1]);
    let mut da1 = body_last_dof(model, b0);
    let mut da2 = body_last_dof(model, b1);

    let nv_out = same_tree_nnz(&model.dof_parentid, da1, da2);
    if nv_out == 0 {
        return 0;
    }

    let offset1 = sub3(
        &con.pos,
        &slice3(subtree_com, 3 * idx(model.body_rootid[b0])),
    );
    let offset2 = sub3(
        &con.pos,
        &slice3(subtree_com, 3 * idx(model.body_rootid[b1])),
    );
    let fneg = neg_frame(&con.frame);

    let mut ci = nv_out;
    while da1 != da2 {
        ci -= 1;
        let (dof, frame, offset) = if da2 > da1 {
            let d = idx(da2);
            da2 = model.dof_parentid[d];
            (d, &con.frame, &offset2)
        } else {
            let d = idx(da1);
            da1 = model.dof_parentid[d];
            (d, &fneg, &offset1)
        };
        ind[ci] = to_i32(dof);
        let cdof = &cdof_all[6 * dof..];
        let jp = compute_contact_dof(cdof, offset);
        let jr = slice3(cdof, 0);
        write_contact_dof(j_mat, nv_out, ci, frame, con, ispyramid, &jp, &jr);
    }
    nv_out
}

/// Duplicate first row's column indices across rows `1..nrows` of a sparse contact block
/// (`copyContactColind` / `copyContactColindMany`).
#[inline]
fn copy_contact_colind(ind: &mut [i32], nv_len: usize, nrows: usize) {
    if nrows <= 1 || nv_len == 0 {
        return;
    }
    for r in 1..nrows {
        ind.copy_within(0..nv_len, r * nv_len);
    }
}

/// Sparse contact instantiation loop (`instantiateContactSparse`).
#[inline(never)]
fn instantiate_contact_sparse(
    model: &MjModel,
    data: &mut MjData,
    ispyramid: bool,
    mut con_diag: Option<&mut [Real]>,
    contact: &mut ContactScratch,
    chain_merge: &mut ChainMergeScratch,
) {
    let ncon = idx(data.ncon);
    let mut nefc = idx(data.nefc);
    let mut adr0 = if nefc > 0 {
        idx(data.efc_J_rowadr[nefc - 1]) + idx(data.efc_J_rownnz[nefc - 1])
    } else {
        0
    };

    let mut contact_allocated = false;
    let mut scratch_mark = None;

    for i in 0..ncon {
        let con = data.contact[i];
        if con.exclude != 0 {
            continue;
        }

        let Some(bid) = contact_single_body(model, &con) else {
            if !contact_allocated {
                scratch_mark = Some(data.arena.mark_stack());
            }
            data.nefc = to_i32(nefc);
            data.contact[i].efc_address = to_i32(nefc);
            instantiate_contact_general(
                model,
                data,
                i,
                true,
                ispyramid,
                &mut contact_allocated,
                contact,
                chain_merge,
                con_diag.as_deref_mut(),
            );
            nefc = idx(data.nefc);
            adr0 = if nefc > 0 {
                idx(data.efc_J_rowadr[nefc - 1]) + idx(data.efc_J_rownnz[nefc - 1])
            } else {
                0
            };
            continue;
        };

        if no_dofs(model, &bid) {
            data.contact[i].efc_address = -1;
            data.contact[i].exclude = 3;
            continue;
        }

        let (nrows, ctype) = contact_row_info(idx(con.dim), ispyramid);
        let b0 = idx(bid[0]);
        let b1 = idx(bid[1]);
        let t1 = model.body_treeid[b0];
        let t2 = model.body_treeid[b1];

        let nv_out = if t1 == t2 {
            write_contact_same_tree_sparse(
                model,
                &data.cdof,
                &data.subtree_com,
                &con,
                ispyramid,
                &mut data.efc_J[adr0..],
                &mut data.efc_J_colind[adr0..],
                bid,
            )
        } else {
            let n1 = contact_side_nnz(model, b0);
            let n2 = contact_side_nnz(model, b1);
            let nv_tot = n1 + n2;
            let s1 = if t1 < t2 { 0 } else { n2 };
            let s2 = if t2 < t1 { 0 } else { n1 };
            let j_slice = &mut data.efc_J[adr0..adr0 + nrows * nv_tot];
            let ind_slice = &mut data.efc_J_colind[adr0..adr0 + nrows * nv_tot];
            if n1 > 0 {
                let fneg = neg_frame(&con.frame);
                write_contact_side_sparse(
                    model,
                    &data.cdof,
                    &data.subtree_com,
                    &con,
                    ispyramid,
                    &mut j_slice[s1..],
                    &mut ind_slice[s1..],
                    nv_tot,
                    n1,
                    b0,
                    &fneg,
                );
            }
            if n2 > 0 {
                write_contact_side_sparse(
                    model,
                    &data.cdof,
                    &data.subtree_com,
                    &con,
                    ispyramid,
                    &mut j_slice[s2..],
                    &mut ind_slice[s2..],
                    nv_tot,
                    n2,
                    b1,
                    &con.frame,
                );
            }
            nv_tot
        };

        if nv_out == 0 {
            data.contact[i].efc_address = -1;
            data.contact[i].exclude = 3;
            continue;
        }

        data.contact[i].efc_address = to_i32(nefc);
        for r in 0..nrows {
            data.efc_J_rowadr[nefc + r] = to_i32(adr0 + r * nv_out);
            data.efc_J_rownnz[nefc + r] = to_i32(nv_out);
        }
        copy_contact_colind(
            &mut data.efc_J_colind[adr0..adr0 + nrows * nv_out],
            nv_out,
            nrows,
        );
        set_contact_meta(data, &con, to_i32(i), nefc, nrows, ctype);
        nefc += nrows;
        adr0 += nrows * nv_out;
    }

    data.nefc = to_i32(nefc);
    if let Some(mark) = scratch_mark {
        let _ = data.arena.free_stack(mark);
    }
}

/// Instantiate frictionless and frictional contacts (`instantiateContact`).
fn instantiate_contact(
    model: &MjModel,
    data: &mut MjData,
    mut con_diag: Option<&mut [Real]>,
    contact: &mut ContactScratch,
    chain_merge: &mut ChainMergeScratch,
) {
    let ncon = idx(data.ncon);
    if model_disabled(model, DisableFlags::CONTACT) || ncon == 0 || model.nv == 0 {
        return;
    }

    let ispyramid = is_pyramidal(model);
    if is_sparse(model) {
        instantiate_contact_sparse(model, data, ispyramid, con_diag, contact, chain_merge);
        return;
    }

    let mut contact_allocated = false;
    let mut scratch_mark = None;

    for i in 0..ncon {
        let con = data.contact[i];
        if con.exclude != 0 {
            continue;
        }

        data.contact[i].efc_address = data.nefc;

        if let Some(bid) = contact_single_body(model, &con) {
            if no_dofs(model, &bid) {
                data.contact[i].efc_address = -1;
                data.contact[i].exclude = 3;
                continue;
            }
            instantiate_contact_dense(model, data, &con, to_i32(i), bid, ispyramid);
            continue;
        }

        if !contact_allocated {
            scratch_mark = Some(data.arena.mark_stack());
        }
        instantiate_contact_general(
            model,
            data,
            i,
            false,
            ispyramid,
            &mut contact_allocated,
            contact,
            chain_merge,
            con_diag.as_deref_mut(),
        );
    }

    if let Some(mark) = scratch_mark {
        let _ = data.arena.free_stack(mark);
    }
}

// ------------------------------ Approximate Diagonal Inertia (`diagApprox`) ------------------------------

/// Compute `data.efc_diagA` approximate inverse inertia (`diagApprox`).
fn diag_approx(model: &MjModel, data: &mut MjData, con_diag: Option<&[Real]>) {
    let nefc = idx(data.nefc);
    let mut weldcnt = 0_usize;
    let mut i = 0_usize;

    while i < nefc {
        let id = idx(data.efc_id[i]);
        let ctype = data.efc_type[i];

        match ConstraintType::try_from(ctype) {
            Ok(ConstraintType::Equality) => match EqualityType::try_from(model.eq_type[id]) {
                Ok(EqualityType::Connect | EqualityType::Weld) => {
                    let mut b1 = idx(model.eq_obj1id[id]);
                    let raw2 = model.eq_obj2id[id];
                    let mut b2 = if raw2 >= 0 { idx(raw2) } else { 0 };
                    if model.eq_objtype[id] == (ObjType::Site as i32) {
                        b1 = idx(model.site_bodyid[b1]);
                        b2 = if raw2 >= 0 {
                            idx(model.site_bodyid[b2])
                        } else {
                            0
                        };
                    }
                    let is_weld = model.eq_type[id] == (EqualityType::Weld as i32);
                    let is_rot = usize::from(is_weld && weldcnt > 2);
                    data.efc_diagA[i] = model.body_invweight0[2 * b1 + is_rot]
                        + model.body_invweight0[2 * b2 + is_rot];
                    if is_weld {
                        weldcnt = (weldcnt + 1) % 6;
                    }
                    i += 1;
                }
                Ok(EqualityType::Joint | EqualityType::Tendon) => {
                    let is_joint = model.eq_type[id] == (EqualityType::Joint as i32);
                    let obj1 = idx(model.eq_obj1id[id]);
                    let mut val = if is_joint {
                        model.dof_invweight0[idx(model.jnt_dofadr[obj1])]
                    } else {
                        model.tendon_invweight0[obj1]
                    };
                    if model.eq_obj2id[id] >= 0 {
                        let obj2 = idx(model.eq_obj2id[id]);
                        val += if is_joint {
                            model.dof_invweight0[idx(model.jnt_dofadr[obj2])]
                        } else {
                            model.tendon_invweight0[obj2]
                        };
                    }
                    data.efc_diagA[i] = val;
                    i += 1;
                }
                Ok(EqualityType::Flex) => {
                    let f = idx(model.eq_obj1id[id]);
                    let eadr = idx(model.flex_edgeadr[f]);
                    let enum_f = idx(model.flex_edgenum[f]);
                    for e in eadr..eadr + enum_f {
                        if !model.flexedge_rigid[e] {
                            data.efc_diagA[i] = model.flexedge_invweight0[e];
                            i += 1;
                        }
                    }
                }
                Ok(EqualityType::FlexStrain) => {
                    let flex_id = idx(model.eq_obj1id[id]);
                    if model.flex_interp[flex_id] <= 0 {
                        i += 1;
                        continue;
                    }
                    let nstart = idx(model.flex_nodeadr[flex_id]);
                    let mut gindices = [0_i32; 125];
                    let (npe, nconstraint, _) = flex_strain_cell(model, id, Some(&mut gindices));
                    let mut avg_invweight: Real = 0.0;
                    for n in 0..npe {
                        let bodyid = idx(model.flex_nodebodyid[nstart + idx(gindices[n])]);
                        avg_invweight += model.body_invweight0[2 * bodyid];
                    }
                    avg_invweight /= usize_to_real(npe);
                    for _ in 0..nconstraint {
                        data.efc_diagA[i] = avg_invweight;
                        i += 1;
                    }
                }
                #[cfg(feature = "extensions")]
                Ok(EqualityType::Distance) => {
                    let b1 = idx(model.geom_bodyid[idx(model.eq_obj1id[id])]);
                    let raw2 = model.eq_obj2id[id];
                    let b2 = if raw2 >= 0 {
                        idx(model.geom_bodyid[idx(raw2)])
                    } else {
                        0
                    };
                    data.efc_diagA[i] =
                        model.body_invweight0[2 * b1] + model.body_invweight0[2 * b2];
                    i += 1;
                }
                #[cfg(not(feature = "extensions"))]
                Ok(EqualityType::Distance) => {
                    panic!("unknown constraint type {}", model.eq_type[id]);
                }
                Ok(EqualityType::FlexVert) | Err(_) => {
                    panic!("unknown constraint type {}", model.eq_type[id]);
                }
            },
            Ok(ConstraintType::FrictionDof) => {
                data.efc_diagA[i] = model.dof_invweight0[id];
                i += 1;
            }
            Ok(ConstraintType::LimitJoint) => {
                data.efc_diagA[i] = model.dof_invweight0[idx(model.jnt_dofadr[id])];
                i += 1;
            }
            Ok(ConstraintType::FrictionTendon | ConstraintType::LimitTendon) => {
                data.efc_diagA[i] = model.tendon_invweight0[id];
                i += 1;
            }
            Ok(
                ConstraintType::ContactFrictionless
                | ConstraintType::ContactPyramidal
                | ConstraintType::ContactElliptic,
            ) => {
                let con = data.contact[id];
                let dim = idx(con.dim);
                let (tran, rot) = if let Some(sbid) = contact_single_body(model, &con) {
                    let b0 = idx(sbid[0]);
                    let b1 = idx(sbid[1]);
                    (
                        model.body_invweight0[2 * b0] + model.body_invweight0[2 * b1],
                        model.body_invweight0[2 * b0 + 1] + model.body_invweight0[2 * b1 + 1],
                    )
                } else if let Some(cd) = con_diag {
                    (cd[2 * id], cd[2 * id + 1])
                } else {
                    let mut t: Real = 0.0;
                    let mut r: Real = 0.0;
                    for side in 0..2 {
                        let mut bid = [0_i32; MJ_MAX_FLEX_INTERP_W];
                        let mut bw = [0.0 as Real; MJ_MAX_FLEX_INTERP_W];
                        let nb =
                            contact_body_weight(model, data, &con, side, &mut bid, Some(&mut bw));
                        for k in 0..nb {
                            let b = idx(bid[k]);
                            t += model.body_invweight0[2 * b] * bw[k];
                            r += model.body_invweight0[2 * b + 1] * bw[k];
                        }
                    }
                    (t, r)
                };

                if ctype == (ConstraintType::ContactFrictionless as i32) {
                    data.efc_diagA[i] = tran;
                    i += 1;
                } else if ctype == (ConstraintType::ContactElliptic as i32) {
                    for j in 0..dim {
                        data.efc_diagA[i + j] = if j < 3 { tran } else { rot };
                    }
                    i += dim;
                } else {
                    let pairs = dim.saturating_sub(1);
                    for j in 0..pairs {
                        let fri = con.friction[j];
                        let v = tran + fri * fri * if j < 2 { tran } else { rot };
                        data.efc_diagA[i + 2 * j] = v;
                        data.efc_diagA[i + 2 * j + 1] = v;
                    }
                    i += (2 * pairs).max(1);
                }
            }
            Err(_) => {
                i += 1;
            }
        }
    }
}

// ------------------------------ Impedance, Regularization & Projection ------------------------------

/// Validate and clamp `solref`, returning `true` if valid (no mixed-sign replacement) (`clampSolRef`).
#[inline]
fn clamp_sol_ref(
    solref: &mut [Real; MJ_NREF],
    raw: &[Real],
    refsafe: bool,
    metric: bool,
    min_ref0: Real,
    is_friction: bool,
) -> bool {
    let mut r0 = raw[0];
    let mut r1 = raw[1];
    let mut valid = true;

    if (r0 > 0.0) ^ (r1 > 0.0) {
        valid = false;
        if is_friction {
            r0 = 0.0;
            r1 = 0.0;
        } else {
            let def = default_solref();
            r0 = def[0];
            r1 = def[1];
        }
    }

    if refsafe && r0 > 0.0 && !metric {
        r0 = mju_max(r0, min_ref0);
    }

    solref[0] = r0;
    solref[1] = r1;
    valid
}

/// Compute `B` from clamped `solref` and `solimp[1]` (`computeB`).
#[inline]
fn compute_b(solref: &[Real; MJ_NREF], dmax: Real) -> Real {
    if solref[1] > 0.0 {
        2.0 / mju_max(MJ_MINVAL, dmax * solref[0])
    } else {
        -solref[1] / mju_max(MJ_MINVAL, dmax)
    }
}

/// Return `a^b` with fast paths for `b == 1` and `b == 2` (`power`).
#[inline]
#[allow(clippy::float_cmp)]
fn power(a: Real, b: Real) -> Real {
    if b == 1.0 {
        a
    } else if b == 2.0 {
        a * a
    } else {
        a.powf(b)
    }
}

/// Compute impedance `imp` and derivative `imp_p` for one constraint (`getimpedance`).
#[inline]
#[allow(clippy::float_cmp)]
fn get_impedance(
    solimp: &[Real; MJ_NIMP],
    pos: Real,
    margin: Real,
    is_flat: bool,
    a: Real,
    b: Real,
) -> (Real, Real) {
    if is_flat {
        return ((solimp[0] + solimp[1]) / 2.0, 0.0);
    }

    let dif = pos - margin;
    if dif == 0.0 {
        return (solimp[0], 0.0);
    }

    let abs_dif = dif.abs();
    if abs_dif >= solimp[2] {
        return (solimp[1], 0.0);
    }

    let x = abs_dif / solimp[2];
    let sgn: Real = if dif < 0.0 { -1.0 } else { 1.0 };

    if x >= 1.0 || x <= 0.0 {
        return (if x >= 1.0 { solimp[1] } else { solimp[0] }, 0.0);
    }

    let (y, y_p) = if solimp[4] == 2.0 {
        if x <= solimp[3] {
            (a * (x * x), 2.0 * a * x)
        } else {
            let omx = 1.0 - x;
            (1.0 - b * (omx * omx), 2.0 * b * omx)
        }
    } else if solimp[4] == 1.0 {
        (x, 1.0)
    } else if x <= solimp[3] {
        (
            a * power(x, solimp[4]),
            solimp[4] * a * power(x, solimp[4] - 1.0),
        )
    } else {
        (
            1.0 - b * power(1.0 - x, solimp[4]),
            solimp[4] * b * power(1.0 - x, solimp[4] - 1.0),
        )
    };

    let imp = solimp[0] + y * (solimp[1] - solimp[0]);
    let imp_p = y_p * sgn * (solimp[1] - solimp[0]) / solimp[2];
    (imp, imp_p)
}

/// Write `(K, B, I = imp, P = imp_p)` to one `efc_KBIP` row (`setKBIP`).
#[inline]
fn set_kbip(kbip: &mut [Real], k: Real, b: Real, imp: Real, imp_p: Real) {
    kbip[0] = k;
    kbip[1] = b;
    kbip[2] = imp;
    kbip[3] = imp_p;
}

/// Implicit-row factor `f = 1 + h*B + h^2*K*I` (`implicitFactor`).
#[inline]
fn implicit_factor(kbip: &[Real], h: Real) -> Real {
    1.0 + h * kbip[1] + h * h * kbip[0] * kbip[2]
}

/// Compute constraint row impedance `R`, applying the discrete implicit floor when `metric` is set
/// (`computeRowR`).
#[inline]
fn compute_row_r(
    da: Real,
    om_imp: Real,
    imp: Real,
    metric: bool,
    rmin_ratio: Real,
    f0: Real,
) -> Real {
    let mut r = mju_max(MJ_MINVAL, om_imp * da / imp);
    if metric {
        let rmin = mju_max(MJ_MINVAL, rmin_ratio * da);
        r = mju_max(r / f0, rmin);
    }
    r
}

/// Compute `efc_R`, `efc_D`, `efc_KBIP`, `contact.mu`, and adjust `efc_diagA` (`mj_makeImpedance`).
#[allow(clippy::float_cmp)]
fn make_impedance(model: &MjModel, data: &mut MjData) {
    let nefc = idx(data.nefc);
    if nefc == 0 {
        return;
    }

    let metric = is_metric(model);
    let refsafe = !model_disabled(model, DisableFlags::REFSAFE);
    let h = model.opt.timestep;
    let h2 = h * h;
    let min_ref0 = 2.0 * h;
    let impratio = model.opt.impratio;
    let impratio_is_one = impratio == 1.0;
    let impratio_den = mju_max(MJ_MINVAL, impratio);
    let rmin_ratio = (1.0 - MJ_MAXIMP) / MJ_MAXIMP;

    let mut cache_valid = false;
    let mut c_flat = false;
    let mut prev_sr = [0.0 as Real; MJ_NREF];
    let mut prev_si = [0.0 as Real; MJ_NIMP];
    let mut solref = [0.0 as Real; MJ_NREF];
    let mut solimp = [0.0 as Real; MJ_NIMP];
    let mut c_k: Real = 0.0;
    let mut c_b: Real = 0.0;
    let mut c_a: Real = 2.0;
    let mut c_bp: Real = 2.0;

    let mut i = 0_usize;
    while i < nefc {
        let tp = data.efc_type[i];
        let id = idx(data.efc_id[i]);
        let mut dim = 1_usize;
        let mut is_friction = false;
        let mut is_unilateral = false;
        let mut pos = data.efc_pos[i];
        let raw_sr: [Real; MJ_NREF];
        let mut raw_srf: Option<[Real; MJ_NREF]> = None;
        let raw_si: [Real; MJ_NIMP];
        let mut con_idx: Option<usize> = None;

        match ConstraintType::try_from(tp) {
            Ok(ConstraintType::Equality) => {
                raw_sr = [
                    model.eq_solref[MJ_NREF * id],
                    model.eq_solref[MJ_NREF * id + 1],
                ];
                raw_si = [
                    model.eq_solimp[MJ_NIMP * id],
                    model.eq_solimp[MJ_NIMP * id + 1],
                    model.eq_solimp[MJ_NIMP * id + 2],
                    model.eq_solimp[MJ_NIMP * id + 3],
                    model.eq_solimp[MJ_NIMP * id + 4],
                ];
                if model.eq_type[id] == (EqualityType::Weld as i32) {
                    dim = 6;
                    pos = norm(&data.efc_pos[i..i + 6]);
                } else if model.eq_type[id] == (EqualityType::Connect as i32) {
                    dim = 3;
                    pos = norm(&data.efc_pos[i..i + 3]);
                }
            }
            Ok(ConstraintType::LimitJoint) => {
                raw_sr = [
                    model.jnt_solref[MJ_NREF * id],
                    model.jnt_solref[MJ_NREF * id + 1],
                ];
                raw_si = [
                    model.jnt_solimp[MJ_NIMP * id],
                    model.jnt_solimp[MJ_NIMP * id + 1],
                    model.jnt_solimp[MJ_NIMP * id + 2],
                    model.jnt_solimp[MJ_NIMP * id + 3],
                    model.jnt_solimp[MJ_NIMP * id + 4],
                ];
                is_unilateral = true;
            }
            Ok(ConstraintType::FrictionDof) => {
                raw_sr = [
                    model.dof_solref[MJ_NREF * id],
                    model.dof_solref[MJ_NREF * id + 1],
                ];
                raw_si = [
                    model.dof_solimp[MJ_NIMP * id],
                    model.dof_solimp[MJ_NIMP * id + 1],
                    model.dof_solimp[MJ_NIMP * id + 2],
                    model.dof_solimp[MJ_NIMP * id + 3],
                    model.dof_solimp[MJ_NIMP * id + 4],
                ];
                is_friction = true;
            }
            Ok(ConstraintType::LimitTendon) => {
                raw_sr = [
                    model.tendon_solref_lim[MJ_NREF * id],
                    model.tendon_solref_lim[MJ_NREF * id + 1],
                ];
                raw_si = [
                    model.tendon_solimp_lim[MJ_NIMP * id],
                    model.tendon_solimp_lim[MJ_NIMP * id + 1],
                    model.tendon_solimp_lim[MJ_NIMP * id + 2],
                    model.tendon_solimp_lim[MJ_NIMP * id + 3],
                    model.tendon_solimp_lim[MJ_NIMP * id + 4],
                ];
                is_unilateral = true;
            }
            Ok(ConstraintType::FrictionTendon) => {
                raw_sr = [
                    model.tendon_solref_fri[MJ_NREF * id],
                    model.tendon_solref_fri[MJ_NREF * id + 1],
                ];
                raw_si = [
                    model.tendon_solimp_fri[MJ_NIMP * id],
                    model.tendon_solimp_fri[MJ_NIMP * id + 1],
                    model.tendon_solimp_fri[MJ_NIMP * id + 2],
                    model.tendon_solimp_fri[MJ_NIMP * id + 3],
                    model.tendon_solimp_fri[MJ_NIMP * id + 4],
                ];
                is_friction = true;
            }
            Ok(ConstraintType::ContactFrictionless) => {
                let con = &data.contact[id];
                raw_sr = con.solref;
                raw_srf = Some(con.solreffriction);
                raw_si = con.solimp;
                is_unilateral = true;
                con_idx = Some(id);
            }
            Ok(ConstraintType::ContactPyramidal) => {
                let con = &data.contact[id];
                raw_sr = con.solref;
                raw_srf = Some(con.solreffriction);
                raw_si = con.solimp;
                dim = 2 * idx(con.dim).saturating_sub(1);
                is_unilateral = true;
                con_idx = Some(id);
            }
            Ok(ConstraintType::ContactElliptic) => {
                let con = &data.contact[id];
                raw_sr = con.solref;
                raw_srf = Some(con.solreffriction);
                raw_si = con.solimp;
                dim = idx(con.dim);
                is_unilateral = true;
                con_idx = Some(id);
            }
            Err(_) => {
                i += 1;
                continue;
            }
        }

        if !cache_valid || raw_sr != prev_sr || raw_si != prev_si {
            let valid = clamp_sol_ref(&mut solref, &raw_sr, refsafe, metric, min_ref0, false);

            solimp[0] = mju_min(MJ_MAXIMP, mju_max(MJ_MINIMP, raw_si[0]));
            solimp[1] = mju_min(MJ_MAXIMP, mju_max(MJ_MINIMP, raw_si[1]));
            solimp[2] = mju_max(0.0, raw_si[2]);
            solimp[3] = mju_min(MJ_MAXIMP, mju_max(MJ_MINIMP, raw_si[3]));
            solimp[4] = mju_max(1.0, raw_si[4]);

            if solref[0] > 0.0 {
                c_k = 1.0
                    / mju_max(
                        MJ_MINVAL,
                        solimp[1] * solimp[1] * solref[0] * solref[0] * solref[1] * solref[1],
                    );
            } else {
                c_k = -solref[0] / mju_max(MJ_MINVAL, solimp[1] * solimp[1]);
            }
            c_b = compute_b(&solref, solimp[1]);

            c_flat = solimp[0] == solimp[1] || solimp[2] <= MJ_MINVAL;
            if solimp[4] == 2.0 {
                c_a = if solimp[3] == 0.5 {
                    2.0
                } else {
                    1.0 / solimp[3]
                };
                c_bp = if solimp[3] == 0.5 {
                    2.0
                } else {
                    1.0 / (1.0 - solimp[3])
                };
            } else if solimp[4] != 1.0 {
                c_a = 1.0 / power(solimp[3], solimp[4] - 1.0);
                c_bp = 1.0 / power(1.0 - solimp[3], solimp[4] - 1.0);
            }

            if valid {
                prev_sr = raw_sr;
                prev_si = raw_si;
                cache_valid = true;
            } else {
                cache_valid = false;
            }
        }

        let mut srf = [0.0 as Real; MJ_NREF];
        let mut has_srf = false;
        if let Some(rsrf) = raw_srf
            && (rsrf[0] != 0.0 || rsrf[1] != 0.0)
        {
            let _ = clamp_sol_ref(&mut srf, &rsrf, refsafe, metric, min_ref0, true);
            has_srf = srf[0] != 0.0 || srf[1] != 0.0;
        }

        let (imp, imp_p) = get_impedance(&solimp, pos, data.efc_margin[i], c_flat, c_a, c_bp);
        let om_imp = 1.0 - imp;

        let mut k0 = if is_friction { 0.0 } else { c_k };
        let mut b0 = c_b;

        let mut f_unclamped: Real = 1.0;
        let mut f0: Real = 1.0;
        if metric {
            f_unclamped = 1.0 + h * b0 + h2 * k0 * imp;
            f0 = f_unclamped;
            if refsafe && solref[0] > 0.0 && k0 > 0.0 && is_unilateral {
                let excess = h2 * k0 * imp;
                if excess > 1.0 {
                    let fmax = MJ_MAXIMP * om_imp / mju_max(MJ_MINVAL, imp * (1.0 - MJ_MAXIMP));
                    k0 = 1.0 / (h2 * imp);
                    b0 = mju_min(b0 / excess.sqrt(), mju_max(0.0, fmax - 2.0) / h);
                    f0 = 1.0 + h * b0 + h2 * k0 * imp;
                }
            }
        }

        if tp == (ConstraintType::ContactPyramidal as i32) {
            let cid = con_idx.expect("contact index present for pyramidal row");
            let r0 = compute_row_r(data.efc_diagA[i], om_imp, imp, metric, rmin_ratio, f0);
            let fri0 = data.contact[cid].friction[0];
            let mu = if impratio_is_one {
                fri0
            } else {
                let r1 = r0 / impratio_den;
                fri0 * (r1 / r0).sqrt()
            };
            data.contact[cid].mu = mu;

            let rpy = 2.0 * mu * mu * r0;
            let dpy = 1.0 / rpy;
            let dapy = rpy * imp / om_imp;
            for j in 0..dim {
                set_kbip(&mut data.efc_KBIP[4 * (i + j)..], k0, b0, imp, imp_p);
                data.efc_R[i + j] = rpy;
                data.efc_D[i + j] = dpy;
                data.efc_diagA[i + j] = dapy;
            }
        } else if tp == (ConstraintType::ContactElliptic as i32) {
            let cid = con_idx.expect("contact index present for elliptic row");
            let r0_unclamped = compute_row_r(
                data.efc_diagA[i],
                om_imp,
                imp,
                metric,
                rmin_ratio,
                f_unclamped,
            );
            let r0 = if f0 == f_unclamped {
                r0_unclamped
            } else {
                compute_row_r(data.efc_diagA[i], om_imp, imp, metric, rmin_ratio, f0)
            };

            set_kbip(&mut data.efc_KBIP[4 * i..], k0, b0, imp, imp_p);
            let d0 = 1.0 / r0;
            let da0 = r0 * imp / om_imp;
            data.efc_R[i] = r0;
            data.efc_D[i] = d0;
            data.efc_diagA[i] = da0;

            let bf = if has_srf {
                compute_b(&srf, solimp[1])
            } else {
                c_b
            };
            let friction = data.contact[cid].friction;
            let r1 = if impratio_is_one {
                r0_unclamped
            } else {
                r0_unclamped / impratio_den
            };
            let (d1, da1) = if r1 == r0 {
                data.contact[cid].mu = friction[0];
                (d0, da0)
            } else {
                data.contact[cid].mu = friction[0] * (r1 / r0).sqrt();
                (1.0 / r1, r1 * imp / om_imp)
            };

            if dim >= 2 {
                set_kbip(&mut data.efc_KBIP[4 * (i + 1)..], 0.0, bf, imp, imp_p);
                data.efc_R[i + 1] = r1;
                data.efc_D[i + 1] = d1;
                data.efc_diagA[i + 1] = da1;
            }

            let mu0 = friction[0];
            let num = (r1 * mu0) * mu0;
            for j in 1..dim.saturating_sub(1) {
                set_kbip(&mut data.efc_KBIP[4 * (i + j + 1)..], 0.0, bf, imp, imp_p);
                let fj = friction[j];
                if mu0 == 1.0 && fj == 1.0 {
                    data.efc_R[i + j + 1] = r1;
                    data.efc_D[i + j + 1] = d1;
                    data.efc_diagA[i + j + 1] = da1;
                } else if j > 1 && fj == friction[j - 1] {
                    data.efc_R[i + j + 1] = data.efc_R[i + j];
                    data.efc_D[i + j + 1] = data.efc_D[i + j];
                    data.efc_diagA[i + j + 1] = data.efc_diagA[i + j];
                } else {
                    let rj = num / (fj * fj);
                    data.efc_R[i + j + 1] = rj;
                    data.efc_D[i + j + 1] = 1.0 / rj;
                    data.efc_diagA[i + j + 1] = rj * imp / om_imp;
                }
            }
        } else {
            let mut prev_da: Real = -1.0;
            let mut r: Real = 0.0;
            let mut dval: Real = 0.0;
            let mut da_new: Real = 0.0;
            for j in 0..dim {
                set_kbip(&mut data.efc_KBIP[4 * (i + j)..], k0, b0, imp, imp_p);
                let daj = data.efc_diagA[i + j];
                if j == 0 || daj != prev_da {
                    prev_da = daj;
                    r = compute_row_r(daj, om_imp, imp, metric, rmin_ratio, f0);
                    dval = 1.0 / r;
                    da_new = r * imp / om_imp;
                }
                data.efc_R[i + j] = r;
                data.efc_D[i + j] = dval;
                data.efc_diagA[i + j] = da_new;
            }
        }

        i += dim.max(1);
    }
}

#[inline]
#[allow(clippy::float_cmp)]
fn accum_diag_ratio(num: &mut Real, den: &mut Real, j_val: Real, dms: Real, dm: Real) {
    let j2 = j_val * j_val;
    let td = j2 / dm;
    *den += td;
    *num += if dms == dm { td } else { j2 / dms };
}

#[inline]
fn accum_diag_ratio4(num: &mut Real, den: &mut Real, vj: V4, vdms: V4, vdm: V4) {
    let vj2 = v4_mul(vj, vj);
    let vtd = v4_div(vj2, vdm);
    let vtn = if v4_all(v4_cmpeq(vdms, vdm)) {
        vtd
    } else {
        v4_div(vj2, vdms)
    };
    *num = v4_addseq(*num, vtn);
    *den = v4_addseq(*den, vtd);
}

/// Scale approximate diagonal by per-row diagonal-class metric ratio (`scaleDiagApproxMetric`).
#[inline(never)]
#[allow(clippy::float_cmp)]
fn scale_diag_approx_metric(model: &MjModel, data: &mut MjData, scratch: &mut ConstraintScratch) {
    let nefc = idx(data.nefc);
    let nv = mjsize_usize(model.nv);
    let mark = data.arena.mark_stack();
    record_stack_alloc::<Real>(data, 2 * nv);

    reuse_zero(&mut scratch.dm, nv);
    reuse_zero(&mut scratch.dms, nv);
    let dm = &mut scratch.dm;
    let dms = &mut scratch.dms;
    for c in 0..nv {
        let m_diag = data.M[idx(model.M_rowadr[c] + model.M_rownnz[c] - 1)];
        let m_sum = m_diag + data.efm_sdiag[c];
        dm[c] = mju_max(MJ_MINVAL, m_diag);
        dms[c] = mju_max(MJ_MINVAL, m_sum);
    }

    if is_sparse(model) {
        for r in 0..nefc {
            let rownnz = idx(data.efc_J_rownnz[r]);
            let rowadr = idx(data.efc_J_rowadr[r]);
            let jrow = &data.efc_J[rowadr..rowadr + rownnz];
            let colind = &data.efc_J_colind[rowadr..rowadr + rownnz];
            let mut num: Real = 0.0;
            let mut den: Real = 0.0;

            let mut a = 0_usize;
            while a + 4 <= rownnz {
                let vj = v4_load(&jrow[a..]);
                let c0 = idx(colind[a]);
                let c1 = idx(colind[a + 1]);
                let c2 = idx(colind[a + 2]);
                let c3 = idx(colind[a + 3]);
                let vdms = v4_set(dms[c0], dms[c1], dms[c2], dms[c3]);
                let vdm = v4_set(dm[c0], dm[c1], dm[c2], dm[c3]);
                accum_diag_ratio4(&mut num, &mut den, vj, vdms, vdm);
                a += 4;
            }
            while a < rownnz {
                let c = idx(colind[a]);
                accum_diag_ratio(&mut num, &mut den, jrow[a], dms[c], dm[c]);
                a += 1;
            }

            if den > MJ_MINVAL {
                data.efc_diagA[r] *= num / den;
            }
        }
    } else {
        let vzero = v4_splat(0.0);
        for r in 0..nefc {
            let jrow = &data.efc_J[r * nv..(r + 1) * nv];
            let mut num: Real = 0.0;
            let mut den: Real = 0.0;

            let mut a = 0_usize;
            while a + 4 <= nv {
                let vj = v4_load(&jrow[a..]);
                if v4_all(v4_cmpeq(vj, vzero)) {
                    a += 4;
                    continue;
                }
                accum_diag_ratio4(
                    &mut num,
                    &mut den,
                    vj,
                    v4_load(&dms[a..]),
                    v4_load(&dm[a..]),
                );
                a += 4;
            }
            while a < nv {
                if jrow[a] != 0.0 {
                    accum_diag_ratio(&mut num, &mut den, jrow[a], dms[a], dm[a]);
                }
                a += 1;
            }

            if den > MJ_MINVAL {
                data.efc_diagA[r] *= num / den;
            }
        }
    }

    let _ = data.arena.free_stack(mark);
}

/// Refresh island copies of `efc_D` and `efc_R` (`refreshIslandDR`).
#[inline]
fn refresh_island_dr(data: &mut MjData, nefc: usize) {
    if data.nisland != 0
        && data.iefc_D.len() >= nefc
        && data.iefc_R.len() >= nefc
        && data.map_iefc2efc.len() >= nefc
    {
        for i in 0..nefc {
            let src = idx(data.map_iefc2efc[i]);
            data.iefc_D[i] = data.efc_D[src];
            data.iefc_R[i] = data.efc_R[src];
        }
    }
}

/// Compute constraint regularization in the current solve metric (`mj_regularizeConstraint`).
pub fn regularize_constraint(model: &MjModel, data: &mut MjData, flg_ar: bool, flg_diag: bool) {
    let nefc = idx(data.nefc);
    if nefc == 0 {
        return;
    }

    let dual = is_dual(model);
    let diagexact = model_enabled(model, EnableFlags::DIAGEXACT);
    with_slot::<ConstraintScratch, _>(data, SLOT_CONSTRAINT, |data, scratch| {
        if diagexact || (dual && flg_ar) {
            make_y_numeric(model, data, diagexact, scratch);
        }

        if !diagexact {
            if flg_diag {
                diag_approx(model, data, None);
            }
            if is_metric(model) && !data.efm_sdiag.is_empty() {
                scale_diag_approx_metric(model, data, scratch);
            }
        }

        make_impedance(model, data);

        if dual && flg_ar {
            make_ar_numeric(model, data, scratch);
        }

        refresh_island_dr(data, nefc);
    });
}

// ------------------------------ Constraint Pre-Counting & Y / AR Projection ------------------------------

/// Count non-zero columns of the Jacobian returned by `jac_sum` (`jacSumCount`).
fn jac_sum_count(
    model: &MjModel,
    data: &mut MjData,
    chain: &mut [i32],
    body: &[i32],
    bodychain: &mut Vec<i32>,
    tempchain: &mut Vec<i32>,
) -> usize {
    if body.is_empty() {
        return 0;
    }

    let mut dyn_bw = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
    let maxn = dyn_bw.len();
    if let Some(u) = jac_disjoint_bodies(model, body, None, &mut dyn_bw, None, maxn) {
        let mut nv_tot = 0_usize;
        for &bw in &dyn_bw[..u] {
            nv_tot += contact_side_nnz(model, idx(bw));
        }
        return nv_tot;
    }

    let nv = mjsize_usize(model.nv);
    let mark = data.arena.mark_stack();
    record_stack_alloc::<i32>(data, nv);
    record_stack_alloc::<i32>(data, nv);
    reuse_zero(bodychain, nv);
    reuse_zero(tempchain, nv);

    let mut nv_out = body_chain(model, idx(body[0]), chain);
    for &b_raw in &body[1..] {
        let body_nv = body_chain(model, idx(b_raw), bodychain);
        if body_nv == 0 {
            continue;
        }
        nv_out = merge_sorted(tempchain, &chain[..nv_out], &bodychain[..body_nv]);
        if nv_out > 0 {
            chain[..nv_out].copy_from_slice(&tempchain[..nv_out]);
        }
    }

    let _ = data.arena.free_stack(mark);
    nv_out
}

/// Pre-count equality constraints and (when `nnz_out` is `Some`) sparse Jacobian nonzeros
/// (`countEquality`).
fn count_equality(
    model: &MjModel,
    data: &mut MjData,
    mut nnz_out: Option<&mut usize>,
    scratch: &mut ConstraintScratch,
) -> usize {
    let mut ne = 0_usize;
    let mut nnze = 0_usize;
    let nv = mjsize_usize(model.nv);
    let neq = mjsize_usize(model.neq);
    let sparse = nnz_out.is_some();

    if model_disabled(model, DisableFlags::EQUALITY) || model.nemax == 0 {
        return 0;
    }

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;

    let mark = data.arena.mark_stack();
    if sparse {
        record_stack_alloc::<i32>(data, nv);
        record_stack_alloc::<i32>(data, nv);
        record_stack_alloc::<i32>(data, 125);
        reuse_zero(&mut scratch.chain, nv);
        reuse_zero(&mut scratch.chain2, nv);
    }

    for i in 0..neq {
        if !data.eq_active[i] {
            continue;
        }
        if sleep_filter
            && sleep_state_or_awake(model, data, ObjType::Equality, i) == SleepState::Asleep
        {
            continue;
        }

        let mut id0 = model.eq_obj1id[i];
        let mut id1 = model.eq_obj2id[i];
        let mut size;
        let mut nv_chain = 0_usize;
        let mut nv_chain2 = 0_usize;
        let eq_type = model.eq_type[i];

        match EqualityType::try_from(eq_type) {
            Ok(EqualityType::Connect | EqualityType::Weld) => {
                size = if eq_type == (EqualityType::Connect as i32) {
                    3
                } else {
                    6
                };
                if sparse {
                    if model.eq_objtype[i] == (ObjType::Site as i32) {
                        id0 = model.site_bodyid[idx(id0)];
                        id1 = model.site_bodyid[idx(id1)];
                    }
                    let zero3 = [0.0 as Real; 3];
                    nv_chain = jac_dif_pair(
                        model,
                        data,
                        Some(&mut scratch.chain),
                        idx(id1),
                        idx(id0),
                        &zero3,
                        &zero3,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        true,
                        false,
                    );
                }
            }
            Ok(EqualityType::Joint | EqualityType::Tendon) => {
                size = 1;
                if sparse {
                    let is_joint = eq_type == (EqualityType::Joint as i32);
                    let nobj = if id1 >= 0 { 2 } else { 1 };
                    let ids = [id0, id1];
                    for j in 0..nobj {
                        let obj = idx(ids[j]);
                        let (nv_j, ch_j) = if j == 0 {
                            (&mut nv_chain, &mut scratch.chain)
                        } else {
                            (&mut nv_chain2, &mut scratch.chain2)
                        };
                        if is_joint {
                            *nv_j = 1;
                            ch_j[0] = model.jnt_dofadr[obj];
                        } else {
                            let nnz_t = idx(model.ten_J_rownnz[obj]);
                            let adr_t = idx(model.ten_J_rowadr[obj]);
                            *nv_j = nnz_t;
                            ch_j[..nnz_t]
                                .copy_from_slice(&model.ten_J_colind[adr_t..adr_t + nnz_t]);
                        }
                    }
                    if id1 >= 0 {
                        nv_chain = combine_sparse_count(
                            &scratch.chain[..nv_chain],
                            &scratch.chain2[..nv_chain2],
                        );
                    }
                }
            }
            Ok(EqualityType::Flex) => {
                let f = idx(id0);
                let eadr = idx(model.flex_edgeadr[f]);
                let enum_f = idx(model.flex_edgenum[f]);
                size = enum_f;
                let zero3 = [0.0 as Real; 3];
                for e in eadr..eadr + enum_f {
                    if model.flexedge_rigid[e] {
                        size -= 1;
                        continue;
                    }
                    if sparse {
                        let vadr = idx(model.flex_vertadr[f]);
                        let b1 = idx(model.flex_vertbodyid[vadr + idx(model.flex_edge[2 * e])]);
                        let b2 = idx(model.flex_vertbodyid[vadr + idx(model.flex_edge[2 * e + 1])]);
                        nv_chain += jac_dif_pair(
                            model,
                            data,
                            Some(&mut scratch.chain),
                            b1,
                            b2,
                            &zero3,
                            &zero3,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            true,
                            false,
                        );
                    }
                }
            }
            Ok(EqualityType::FlexStrain) => {
                let f = idx(id0);
                if model.flex_interp[f] <= 0 || model.flex_nodenum[f] == 0 {
                    continue;
                }
                let mut gindices = [0_i32; 125];
                let (npe, neig, _) =
                    flex_strain_cell(model, i, if sparse { Some(&mut gindices) } else { None });
                size = neig;
                if sparse {
                    let mut cell_bodies = [0_i32; 125];
                    let nstart = idx(model.flex_nodeadr[f]);
                    for n in 0..npe {
                        cell_bodies[n] = model.flex_nodebodyid[nstart + idx(gindices[n])];
                    }
                    let cell_nv = jac_sum_count(
                        model,
                        data,
                        &mut scratch.chain,
                        &cell_bodies[..npe],
                        &mut scratch.chain_merge.body_dofs,
                        &mut scratch.chain_merge.merged,
                    );
                    nv_chain = size * cell_nv;
                }
            }
            #[cfg(feature = "extensions")]
            Ok(EqualityType::Distance) => {
                size = 1;
                if sparse {
                    let b1 = idx(model.geom_bodyid[idx(id0)]);
                    let b2 = if id1 >= 0 {
                        idx(model.geom_bodyid[idx(id1)])
                    } else {
                        0
                    };
                    let zero3 = [0.0 as Real; 3];
                    nv_chain = jac_dif_pair(
                        model,
                        data,
                        Some(&mut scratch.chain),
                        b2,
                        b1,
                        &zero3,
                        &zero3,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        true,
                        false,
                    );
                }
            }
            #[cfg(not(feature = "extensions"))]
            Ok(EqualityType::Distance) => {
                panic!("unknown constraint type {eq_type}");
            }
            Ok(EqualityType::FlexVert) | Err(_) => {
                panic!("unknown constraint type {eq_type}");
            }
        }

        ne += add_constraint_count(model, size, nv_chain);
        if eq_type == (EqualityType::Flex as i32) || eq_type == (EqualityType::FlexStrain as i32) {
            nnze += nv_chain;
        } else {
            nnze += size * nv_chain;
        }
    }

    if let Some(ref mut nnz) = nnz_out {
        **nnz += nnze;
    }

    let _ = data.arena.free_stack(mark);
    ne
}

/// Pre-count contact constraints and (when `nnz_out` is `Some`) sparse Jacobian nonzeros
/// (`countContact`).
fn count_contact(
    model: &MjModel,
    data: &mut MjData,
    mut nnz_out: Option<&mut usize>,
    scratch: &mut ConstraintScratch,
) -> usize {
    let mut nnzc = 0_usize;
    let mut nc = 0_usize;
    let ispyramid = is_pyramidal(model);
    let ncon = idx(data.ncon);

    if model_disabled(model, DisableFlags::CONTACT) || ncon == 0 {
        return 0;
    }

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;
    let has_flex = model.nflex > 0;
    let sparse = nnz_out.is_some();

    let mut chain_mark = None;

    for i in 0..ncon {
        let con = data.contact[i];
        if con.exclude != 0 {
            continue;
        }

        if has_flex {
            let f0 = con.flex[0];
            let f1 = con.flex[1];
            if (f0 > -1 && eff_flex_contact_possible(model, idx(f0)))
                || (f1 > -1 && eff_flex_contact_possible(model, idx(f1)))
            {
                data.contact[i].efc_address = -1;
                data.contact[i].exclude = 4;
                continue;
            }
        }

        if sleep_filter {
            let g1 = con.geom[0];
            let g2 = con.geom[1];
            if g1 >= 0 && g2 >= 0 {
                let b1 = idx(model.body_weldid[idx(model.geom_bodyid[idx(g1)])]);
                let b2 = idx(model.body_weldid[idx(model.geom_bodyid[idx(g2)])]);
                let asleep1 = data.body_awake[b1] == (SleepState::Asleep as i32);
                let asleep2 = data.body_awake[b2] == (SleepState::Asleep as i32);
                assert!(
                    !(asleep1 || asleep2),
                    "contact {i} involves sleeping geom {}",
                    if asleep1 { g1 } else { g2 }
                );
            }
            for side in 0..2 {
                if con.geom[side] >= 0 {
                    continue;
                }
                let b = flex_body(model, &con, side);
                assert!(
                    data.body_awake[idx(model.body_weldid[idx(b)])] != (SleepState::Asleep as i32),
                    "contact {i} involves sleeping flex {}",
                    con.flex[side]
                );
            }
        }

        let mut nv_con = 0_usize;
        if sparse {
            if let Some(body) = contact_single_body(model, &con) {
                if !no_dofs(model, &body) {
                    nv_con = contact_pair_nnz(model, idx(body[0]), idx(body[1]));
                }
            } else {
                let mut bid = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
                let nb0 = contact_body_weight(model, data, &con, 0, &mut bid, None);
                let nb1 = contact_body_weight(model, data, &con, 1, &mut bid[nb0..], None);
                let nb = nb0 + nb1;
                if !no_dofs(model, &bid[..nb]) {
                    if chain_mark.is_none() {
                        chain_mark = Some(data.arena.mark_stack());
                        let nv = mjsize_usize(model.nv);
                        record_stack_alloc::<i32>(data, nv);
                        reuse_zero(&mut scratch.chain, nv);
                    }
                    nv_con = jac_sum_count(
                        model,
                        data,
                        &mut scratch.chain,
                        &bid[..nb],
                        &mut scratch.chain_merge.body_dofs,
                        &mut scratch.chain_merge.merged,
                    );
                }
            }
            if nv_con == 0 {
                continue;
            }
        }

        let dim = idx(con.dim);
        if dim == 1 {
            nc += 1;
            nnzc += nv_con;
        } else if ispyramid {
            let nrows = 2 * dim.saturating_sub(1);
            nc += nrows;
            nnzc += nrows * nv_con;
        } else {
            nc += dim;
            nnzc += dim * nv_con;
        }
    }

    if let Some(ref mut nnz) = nnz_out {
        **nnz += nnzc;
    }
    if let Some(mark) = chain_mark {
        let _ = data.arena.free_stack(mark);
    }
    nc
}

/// Pre-count `Y_rownnz`, `Y_rowadr`, returning total nonzeros `nY` (`countY`).
fn count_y(
    y_rownnz: &mut [i32],
    y_rowadr: &mut [i32],
    nefc: usize,
    nv: usize,
    j_rownnz: &[i32],
    j_rowadr: &[i32],
    j_colind: &[i32],
    m_rownnz: &[i32],
    m_rowadr: &[i32],
    m_colind: &[i32],
    marker: &mut [i32],
) -> usize {
    if nefc == 0 {
        return 0;
    }
    marker[..nv].fill(-1);
    y_rowadr[0] = 0;

    for r in 0..nefc {
        let r_i32 = to_i32(r);
        let mut nnz = 0_i32;
        let start = idx(j_rowadr[r]);
        let end = start + idx(j_rownnz[r]);
        for i in (start..end).rev() {
            let j = idx(j_colind[i]);
            if marker[j] == r_i32 {
                continue;
            }
            let nnz_m = idx(m_rownnz[j]);
            let adr_m = idx(m_rowadr[j]);
            for k in 0..nnz_m {
                let c = idx(m_colind[adr_m + k]);
                if marker[c] != r_i32 {
                    marker[c] = r_i32;
                    nnz += 1;
                }
            }
        }
        y_rownnz[r] = nnz;
        if r + 1 < nefc {
            y_rowadr[r + 1] = y_rowadr[r] + nnz;
        }
    }

    idx(y_rowadr[nefc - 1] + y_rownnz[nefc - 1])
}

/// Fill `Y` column indices (and values when `y_val` is `Some`) from `J` (`fillY`).
fn fill_y(
    mut y_val: Option<&mut [Real]>,
    y_colind: &mut [i32],
    y_rownnz: &[i32],
    y_rowadr: &[i32],
    nefc: usize,
    j_val: Option<&[Real]>,
    j_rownnz: &[i32],
    j_rowadr: &[i32],
    j_colind: &[i32],
    m_rownnz: &[i32],
    m_rowadr: &[i32],
    m_colind: &[i32],
) {
    for r in 0..nefc {
        let end = idx(y_rowadr[r]) + idx(y_rownnz[r]);
        let adr_j = idx(j_rowadr[r]);
        let mut remain_j = idx(j_rownnz[r]);
        let mut nnz_y = 0_usize;

        loop {
            let prev_src = if remain_j > 0 {
                j_colind[adr_j + remain_j - 1]
            } else {
                -1
            };
            let mut prev_dst = -1_i32;
            if nnz_y > 0 {
                let j = idx(y_colind[end - nnz_y]);
                if m_rownnz[j] > 1 {
                    prev_dst = m_colind[idx(m_rowadr[j] + m_rownnz[j] - 2)];
                }
            }

            if prev_src < 0 && prev_dst < 0 {
                break;
            } else if prev_src >= prev_dst {
                nnz_y += 1;
                remain_j -= 1;
                y_colind[end - nnz_y] = prev_src;
                if let (Some(yv), Some(jv)) = (y_val.as_deref_mut(), j_val) {
                    yv[end - nnz_y] = jv[adr_j + remain_j];
                }
            } else {
                nnz_y += 1;
                y_colind[end - nnz_y] = prev_dst;
                if let Some(yv) = y_val.as_deref_mut() {
                    yv[end - nnz_y] = 0.0;
                }
            }
        }

        assert_eq!(
            nnz_y,
            idx(y_rownnz[r]),
            "pre and post-count of Y_rownnz are not equal on row {r}"
        );
    }
}

/// In-place sparse back-substitution `Y <- Y * M^{-1/2}` (`backsubY`).
#[allow(clippy::float_cmp)]
fn backsub_y(
    y_val: &mut [Real],
    y_rownnz: &[i32],
    y_rowadr: &[i32],
    y_colind: &[i32],
    nefc: usize,
    qld: &[Real],
    m_rownnz: &[i32],
    m_rowadr: &[i32],
    m_colind: &[i32],
    sqrt_inv_d: &[Real],
) {
    for r in 0..nefc {
        let nnz_y = idx(y_rownnz[r]);
        let adr_y = idx(y_rowadr[r]);

        for i in (adr_y..adr_y + nnz_y).rev() {
            let val = y_val[i];
            if val == 0.0 {
                continue;
            }
            let j = idx(y_colind[i]);
            let adr_m = idx(m_rowadr[j]);
            let off_m = idx(m_rownnz[j]).saturating_sub(1);
            add_to_scl_sparse_inc(
                &mut y_val[adr_y..adr_y + nnz_y],
                &qld[adr_m..adr_m + off_m],
                nnz_y,
                &y_colind[adr_y..adr_y + nnz_y],
                off_m,
                &m_colind[adr_m..adr_m + off_m],
                -val,
            );
        }

        for i in adr_y..adr_y + nnz_y {
            let j = idx(y_colind[i]);
            y_val[i] *= sqrt_inv_d[j];
        }
    }
}

/// Main constraint assembly driver: precount, allocate, instantiate constraints, compute
/// `diagApprox` and (for non-metric integrators) impedance (`mj_makeConstraint`).
///
/// # Panics
/// Panics if sparse constraint row or nonzero counts disagree with the pre-count pass, or if an
/// unknown equality constraint type is encountered.
pub fn make_constraint(model: &MjModel, data: &mut MjData) {
    data.ne = 0;
    data.nf = 0;
    data.nl = 0;
    data.nefc = 0;
    data.nJ = 0;
    data.nA = 0;
    data.nY = 0;

    if model_disabled(model, DisableFlags::CONSTRAINT) {
        return;
    }

    with_slot::<ConstraintScratch, _>(data, SLOT_CONSTRAINT, |data, scratch| {
        let sparse = is_sparse(model);
        let mut nnz_acc = 0_usize;
        let ne_alloc = count_equality(
            model,
            data,
            if sparse { Some(&mut nnz_acc) } else { None },
            scratch,
        );
        let nf_alloc = instantiate_friction(
            model,
            data,
            true,
            if sparse { Some(&mut nnz_acc) } else { None },
            scratch,
        );
        let nl_alloc = instantiate_limit(
            model,
            data,
            true,
            if sparse { Some(&mut nnz_acc) } else { None },
            scratch,
        );
        let nc_alloc = count_contact(
            model,
            data,
            if sparse { Some(&mut nnz_acc) } else { None },
            scratch,
        );
        let nefc_alloc = ne_alloc + nf_alloc + nl_alloc + nc_alloc;

        data.nJ = if sparse {
            to_i32(nnz_acc)
        } else {
            to_i32(nefc_alloc * mjsize_usize(model.nv))
        };
        data.nefc = to_i32(nefc_alloc);

        if !arena_alloc_efc(model, data) {
            return;
        }

        let ntendon = mjsize_usize(model.ntendon);
        data.tendon_efcadr[..ntendon].fill(-1);

        let need_diag = !is_metric(model) || !model_enabled(model, EnableFlags::DIAGEXACT);
        let mut con_diag_mark = None;
        if need_diag && model.nflex > 0 && data.ncon > 0 {
            con_diag_mark = Some(data.arena.mark_stack());
            let len = 2 * idx(data.ncon);
            record_stack_alloc::<Real>(data, len);
            reuse_zero(&mut scratch.con_diag, len);
        }

        data.nefc = 0;
        instantiate_equality(model, data, scratch);
        let _ = instantiate_friction(model, data, false, None, scratch);
        let _ = instantiate_limit(model, data, false, None, scratch);
        instantiate_contact(
            model,
            data,
            if con_diag_mark.is_some() {
                Some(&mut scratch.con_diag)
            } else {
                None
            },
            &mut scratch.contact,
            &mut scratch.chain_merge,
        );

        if sparse {
            assert_eq!(
                idx(data.ne),
                ne_alloc,
                "ne mis-allocation: found ne={} but allocated {ne_alloc}",
                data.ne
            );
            assert_eq!(
                idx(data.nf),
                nf_alloc,
                "nf mis-allocation: found nf={} but allocated {nf_alloc}",
                data.nf
            );
            assert_eq!(
                idx(data.nl),
                nl_alloc,
                "nl mis-allocation: found nl={} but allocated {nl_alloc}",
                data.nl
            );
            assert_eq!(
                idx(data.nefc),
                nefc_alloc,
                "nefc mis-allocation: found nefc={} but allocated {nefc_alloc}",
                data.nefc
            );
            if data.nefc > 0 {
                let last = idx(data.nefc) - 1;
                let nj_actual = data.efc_J_rownnz[last] + data.efc_J_rowadr[last];
                assert_eq!(
                    data.nJ, nj_actual,
                    "constraint Jacobian mis-allocation: found nJ={nj_actual} but allocated {}",
                    data.nJ
                );
            }
        } else {
            assert!(
                idx(data.nefc) <= nefc_alloc,
                "nefc under-allocation: found nefc={} but allocated only {nefc_alloc}",
                data.nefc
            );
        }

        data.maxuse_con = data.maxuse_con.max(data.ncon);
        data.maxuse_efc = data.maxuse_efc.max(data.nefc);

        if data.nefc > 0 {
            if sparse {
                let nefc = idx(data.nefc);
                super_sparse(
                    nefc,
                    &mut data.efc_J_rowsuper,
                    &data.efc_J_rownnz,
                    &data.efc_J_rowadr,
                    &data.efc_J_colind,
                );
            }

            if need_diag {
                diag_approx(
                    model,
                    data,
                    if con_diag_mark.is_some() {
                        Some(&scratch.con_diag)
                    } else {
                        None
                    },
                );
            }
            if !is_metric(model) {
                make_impedance(model, data);
            }
        }

        if let Some(mark) = con_diag_mark {
            let _ = data.arena.free_stack(mark);
        }
    });
}

/// Symbolic phase of `Y = J * M^{-1/2}` (`makeYSymbolic`).
fn make_y_symbolic(model: &MjModel, data: &mut MjData, scratch: &mut ConstraintScratch) {
    let nefc = idx(data.nefc);
    let nv = mjsize_usize(model.nv);

    if is_sparse(model) {
        if !arena_reserve::<i32>(data, nefc) || !arena_reserve::<i32>(data, nefc) {
            cnstr_full(data);
            return;
        }
        data.efc_Y_rownnz.clear();
        data.efc_Y_rownnz.resize(nefc, 0);
        data.efc_Y_rowadr.clear();
        data.efc_Y_rowadr.resize(nefc, 0);

        let mark = data.arena.mark_stack();
        record_stack_alloc::<i32>(data, nv);
        reuse_zero(&mut scratch.marker, nv);
        let ny = count_y(
            &mut data.efc_Y_rownnz,
            &mut data.efc_Y_rowadr,
            nefc,
            nv,
            &data.efc_J_rownnz,
            &data.efc_J_rowadr,
            &data.efc_J_colind,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            &mut scratch.marker,
        );
        let _ = data.arena.free_stack(mark);
        data.nY = to_i32(ny);

        if !arena_reserve::<Real>(data, ny) || !arena_reserve::<i32>(data, ny) {
            cnstr_full(data);
            return;
        }
        data.efc_Y.clear();
        data.efc_Y.resize(ny, 0.0);
        data.efc_Y_colind.clear();
        data.efc_Y_colind.resize(ny, 0);

        if is_metric(model) {
            fill_y(
                None,
                &mut data.efc_Y_colind,
                &data.efc_Y_rownnz,
                &data.efc_Y_rowadr,
                nefc,
                None,
                &data.efc_J_rownnz,
                &data.efc_J_rowadr,
                &data.efc_J_colind,
                &model.M_rownnz,
                &model.M_rowadr,
                &model.M_colind,
            );
        }
    } else {
        let ny = nefc * nv;
        data.nY = to_i32(ny);
        if !arena_reserve::<Real>(data, ny) {
            cnstr_full(data);
            return;
        }
        data.efc_Y.clear();
        data.efc_Y.resize(ny, 0.0);
    }
}

/// Numeric phase of `Y = J * M^{-1/2}` (`makeYNumeric`).
fn make_y_numeric(
    model: &MjModel,
    data: &mut MjData,
    flg_diagexact: bool,
    scratch: &mut ConstraintScratch,
) {
    let nefc = idx(data.nefc);
    let nv = mjsize_usize(model.nv);
    let sparse = is_sparse(model);

    if (sparse && data.efc_Y_rownnz.len() < nefc) || (!sparse && data.efc_Y.len() < nefc * nv) {
        return;
    }

    let mark = data.arena.mark_stack();
    record_stack_alloc::<Real>(data, nv);
    reuse_zero(&mut scratch.sqrt_inv_d, nv);
    let use_qh = eff_use_qh(data);
    {
        let factor = if use_qh { &data.qH } else { &data.qLD };
        for i in 0..nv {
            let diag = idx(model.M_rowadr[i] + model.M_rownnz[i] - 1);
            scratch.sqrt_inv_d[i] = 1.0 / factor[diag].sqrt();
        }
    }

    if sparse {
        fill_y(
            Some(&mut data.efc_Y),
            &mut data.efc_Y_colind,
            &data.efc_Y_rownnz,
            &data.efc_Y_rowadr,
            nefc,
            Some(&data.efc_J),
            &data.efc_J_rownnz,
            &data.efc_J_rowadr,
            &data.efc_J_colind,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
        );
        let factor: &[Real] = if use_qh { &data.qH } else { &data.qLD };
        backsub_y(
            &mut data.efc_Y,
            &data.efc_Y_rownnz,
            &data.efc_Y_rowadr,
            &data.efc_Y_colind,
            nefc,
            factor,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            &scratch.sqrt_inv_d,
        );
        if flg_diagexact {
            for i in 0..nefc {
                let adr = idx(data.efc_Y_rowadr[i]);
                let nnz = idx(data.efc_Y_rownnz[i]);
                data.efc_diagA[i] = dot(&data.efc_Y[adr..adr + nnz], &data.efc_Y[adr..adr + nnz]);
            }
        }
    } else {
        let factor: &[Real] = if use_qh { &data.qH } else { &data.qLD };
        solve_m2_impl(
            &mut data.efc_Y,
            &data.efc_J,
            &scratch.sqrt_inv_d,
            factor,
            nv,
            nefc,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            &model.dof_simplenum,
        );
        if flg_diagexact {
            for i in 0..nefc {
                let row = &data.efc_Y[i * nv..(i + 1) * nv];
                data.efc_diagA[i] = dot(row, row);
            }
        }
    }

    let _ = data.arena.free_stack(mark);
}

/// Symbolic phase of `AR = Y * Y' + diag(R)` (`makeARSymbolic`).
fn make_ar_symbolic(model: &MjModel, data: &mut MjData, scratch: &mut ConstraintScratch) {
    let nefc = idx(data.nefc);
    let nv = mjsize_usize(model.nv);

    if is_sparse(model) {
        let ny = idx(data.nY);
        let mark = data.arena.mark_stack();
        record_stack_alloc::<i32>(data, nv);
        record_stack_alloc::<i32>(data, nv);
        record_stack_alloc::<i32>(data, ny);
        record_stack_alloc::<i32>(data, nv);

        reuse_zero(&mut scratch.yt_rownnz, nv);
        reuse_zero(&mut scratch.yt_rowadr, nv);
        reuse_zero(&mut scratch.yt_colind, ny);
        reuse_zero(&mut scratch.yt_rowsuper, nv);
        transpose_sparse(
            None,
            &[],
            nefc,
            nv,
            Some(&mut scratch.yt_rownnz),
            &mut scratch.yt_rowadr,
            &mut scratch.yt_colind,
            Some(&mut scratch.yt_rowsuper),
            &data.efc_Y_rownnz,
            &data.efc_Y_rowadr,
            &data.efc_Y_colind,
            Some(&data.efc_J_rowsuper),
        );

        if !arena_reserve::<i32>(data, nefc) || !arena_reserve::<i32>(data, nefc) {
            cnstr_full(data);
            let _ = data.arena.free_stack(mark);
            return;
        }
        data.efc_AR_rownnz.clear();
        data.efc_AR_rownnz.resize(nefc, 0);
        data.efc_AR_rowadr.clear();
        data.efc_AR_rowadr.resize(nefc, 0);

        record_stack_alloc::<i32>(data, nefc);
        reuse_zero(&mut scratch.diagind, nefc);
        let na = sqr_mat_td_sparse_symbolic(
            &mut data.efc_AR_rownnz,
            &mut data.efc_AR_rowadr,
            None,
            Some(&mut scratch.diagind),
            nv,
            nefc,
            &scratch.yt_rownnz,
            &scratch.yt_rowadr,
            &scratch.yt_colind,
            Some(&scratch.yt_rowsuper),
            &data.efc_Y_rownnz,
            &data.efc_Y_rowadr,
            &data.efc_Y_colind,
            Some(&data.efc_J_rowsuper),
            &mut data.arena,
        );
        data.nA = to_i32(na);

        if !arena_reserve::<Real>(data, na) || !arena_reserve::<i32>(data, na) {
            cnstr_full(data);
            let _ = data.arena.free_stack(mark);
            return;
        }
        data.efc_AR.clear();
        data.efc_AR.resize(na, 0.0);
        data.efc_AR_colind.clear();
        data.efc_AR_colind.resize(na, 0);

        let _ = sqr_mat_td_sparse_symbolic(
            &mut data.efc_AR_rownnz,
            &mut data.efc_AR_rowadr,
            Some(&mut data.efc_AR_colind),
            Some(&mut scratch.diagind),
            nv,
            nefc,
            &scratch.yt_rownnz,
            &scratch.yt_rowadr,
            &scratch.yt_colind,
            Some(&scratch.yt_rowsuper),
            &data.efc_Y_rownnz,
            &data.efc_Y_rowadr,
            &data.efc_Y_colind,
            Some(&data.efc_J_rowsuper),
            &mut data.arena,
        );

        let _ = data.arena.free_stack(mark);
    } else {
        let na = nefc * nefc;
        data.nA = to_i32(na);
        if !arena_reserve::<Real>(data, na) {
            cnstr_full(data);
            return;
        }
        data.efc_AR.clear();
        data.efc_AR.resize(na, 0.0);
    }
}

/// Numeric phase of `AR = Y * Y' + diag(R)` (`makeARNumeric`).
fn make_ar_numeric(model: &MjModel, data: &mut MjData, scratch: &mut ConstraintScratch) {
    let nefc = idx(data.nefc);
    let nv = mjsize_usize(model.nv);
    let sparse = is_sparse(model);

    if (sparse && data.efc_AR_rownnz.len() < nefc) || (!sparse && data.efc_AR.len() < nefc * nefc) {
        return;
    }

    let mark = data.arena.mark_stack();

    if sparse {
        let ny = idx(data.nY);
        record_stack_alloc::<i32>(data, nv);
        record_stack_alloc::<i32>(data, nv);
        record_stack_alloc::<i32>(data, ny);
        record_stack_alloc::<Real>(data, ny);

        reuse_zero(&mut scratch.yt_rownnz, nv);
        reuse_zero(&mut scratch.yt_rowadr, nv);
        reuse_zero(&mut scratch.yt_colind, ny);
        reuse_zero(&mut scratch.yt, ny);
        transpose_sparse(
            Some(&mut scratch.yt),
            &data.efc_Y,
            nefc,
            nv,
            Some(&mut scratch.yt_rownnz),
            &mut scratch.yt_rowadr,
            &mut scratch.yt_colind,
            None,
            &data.efc_Y_rownnz,
            &data.efc_Y_rowadr,
            &data.efc_Y_colind,
            Some(&data.efc_J_rowsuper),
        );

        record_stack_alloc::<i32>(data, nefc);
        reuse_zero(&mut scratch.diagind, nefc);
        for i in 0..nefc {
            let mut adr = idx(data.efc_AR_rowadr[i]);
            let end = adr + idx(data.efc_AR_rownnz[i]);
            let i_i32 = to_i32(i);
            while adr < end && data.efc_AR_colind[adr] < i_i32 {
                adr += 1;
            }
            scratch.diagind[i] = to_i32(adr);
        }

        sqr_mat_td_sparse_numeric(
            &mut data.efc_AR,
            nefc,
            &data.efc_AR_rownnz,
            &data.efc_AR_rowadr,
            &data.efc_AR_colind,
            Some(&scratch.diagind),
            &scratch.yt,
            &scratch.yt_rownnz,
            &scratch.yt_rowadr,
            &scratch.yt_colind,
            &data.efc_Y,
            &data.efc_Y_rownnz,
            &data.efc_Y_rowadr,
            &data.efc_Y_colind,
            Some(&data.efc_J_rowsuper),
            None,
            &mut data.arena,
        );

        for i in 0..nefc {
            data.efc_AR[idx(scratch.diagind[i])] += data.efc_R[i];
        }
    } else {
        record_stack_alloc::<Real>(data, nv * nefc);
        reuse_zero(&mut scratch.yt, nv * nefc);
        transpose(&mut scratch.yt, &data.efc_Y, nefc, nv);
        sqr_mat_td(&mut data.efc_AR, &scratch.yt, None, nv, nefc);
        for r in 0..nefc {
            data.efc_AR[r * (nefc + 1)] += data.efc_R[r];
        }
    }

    let _ = data.arena.free_stack(mark);
}

/// Compute `efc_Y`, optionally exact `efc_diagA`, and optionally dual `efc_AR`
/// (`mj_projectConstraint`).
pub fn project_constraint(model: &MjModel, data: &mut MjData) {
    let nefc = idx(data.nefc);
    if nefc == 0 {
        return;
    }

    let dual = is_dual(model);
    let diagexact = model_enabled(model, EnableFlags::DIAGEXACT);
    if !dual && !diagexact {
        return;
    }

    with_slot::<ConstraintScratch, _>(data, SLOT_CONSTRAINT, |data, scratch| {
        if is_metric(model) {
            make_y_symbolic(model, data, scratch);
            if dual && data.nefc > 0 {
                make_ar_symbolic(model, data, scratch);
            }
            return;
        }

        make_y_symbolic(model, data, scratch);
        if data.nefc > 0 {
            make_y_numeric(model, data, diagexact, scratch);
        }

        if diagexact && data.nefc > 0 {
            make_impedance(model, data);
            refresh_island_dr(data, idx(data.nefc));
        }

        if dual && data.nefc > 0 {
            make_ar_symbolic(model, data, scratch);
            if data.nefc > 0 {
                make_ar_numeric(model, data, scratch);
            }
        }
    });
}

/// Add relative contact surface velocity to contact rows of `efc_vel` (`addSurfaceVel`).
#[allow(clippy::float_cmp)]
fn add_surface_vel(model: &MjModel, data: &mut MjData) {
    if !model.flg_surfacevel {
        return;
    }
    let ispyramid = is_pyramidal(model);
    let ncon = idx(data.ncon);

    for i in 0..ncon {
        let con = data.contact[i];
        if con.efc_address < 0 || con.dim <= 1 {
            continue;
        }
        let sv = con.surfacevel;
        if sv[0] == 0.0 && sv[1] == 0.0 && sv[2] == 0.0 {
            continue;
        }
        let adr = idx(con.efc_address);
        let n = idx(con.dim.min(4));
        if ispyramid {
            for k in 1..n {
                let mu = con.friction[k - 1];
                data.efc_vel[adr + 2 * (k - 1)] += mu * sv[k - 1];
                data.efc_vel[adr + 2 * (k - 1) + 1] -= mu * sv[k - 1];
            }
        } else {
            for k in 1..n {
                data.efc_vel[adr + k] += sv[k - 1];
            }
        }
    }
}

/// Bias `efc_aref` of adhesive contact rows (`mj_adhesionRef`).
#[allow(clippy::float_cmp)]
fn adhesion_ref(model: &MjModel, data: &mut MjData) {
    if !model.flg_adhesion {
        return;
    }
    let ispyramid = is_pyramidal(model);
    let ncon = idx(data.ncon);

    for i in 0..ncon {
        let con = data.contact[i];
        if con.adhesion == 0.0 || con.efc_address < 0 {
            continue;
        }
        let adr = idx(con.efc_address);
        let dim = idx(con.dim);
        if dim == 1 || !ispyramid {
            data.efc_aref[adr] += data.efc_R[adr] * con.adhesion;
        } else {
            let nedges = 2 * dim.saturating_sub(1);
            let edge = con.adhesion / usize_to_real(nedges);
            for j in 0..nedges {
                data.efc_aref[adr + j] += data.efc_R[adr + j] * edge;
            }
        }
    }
}

/// Compute constraint-space velocity `efc_vel = J * qvel + surfacevel` (`mj_velocityConstraint`).
pub fn velocity_constraint(model: &MjModel, data: &mut MjData) {
    let mut efc_vel = core::mem::take(&mut data.efc_vel);
    mul_jac_vec(model, data, &mut efc_vel, &data.qvel);
    data.efc_vel = efc_vel;
    add_surface_vel(model, data);
}

/// Compute `efc_vel` and reference pseudo-acceleration `efc_aref` (`mj_referenceConstraint`).
pub fn reference_constraint(model: &MjModel, data: &mut MjData) {
    let nefc = idx(data.nefc);
    let metric = is_metric(model);
    let h = model.opt.timestep;

    velocity_constraint(model, data);

    let shift: Real = if metric { h } else { 0.0 };
    for i in 0..nefc {
        let kbip = &data.efc_KBIP[4 * i..4 * i + 4];
        data.efc_aref[i] = -kbip[1] * data.efc_vel[i]
            - kbip[0] * kbip[2] * (data.efc_pos[i] - data.efc_margin[i] + shift * data.efc_vel[i]);
    }

    if data.ne > 0 {
        let mut efc_aref = core::mem::take(&mut data.efc_aref);
        jdotv(model, data, &mut efc_aref);
        data.efc_aref = efc_aref;
    }

    if metric {
        for i in 0..nefc {
            let f = implicit_factor(&data.efc_KBIP[4 * i..4 * i + 4], h);
            data.efc_aref[i] /= f;
        }
    }

    adhesion_ref(model, data);
}

// ------------------------------ Constraint Force, State & Cost Update ------------------------------

/// Compute 4-bit top (`SATISFIED`) and bottom (`QUADRATIC`) zone masks for 4 elliptic contacts
/// (`ellipticZoneMasks`).
#[inline]
fn elliptic_zone_masks(vmu: V4, vn: V4, vt: V4) -> (u8, u8) {
    let vzero = v4_splat(0.0);
    let m_tle0 = v4_cmple(vt, vzero);

    let m_top = v4_or(
        v4_cmpge(vn, v4_mul(vmu, vt)),
        v4_and(m_tle0, v4_cmpge(vn, vzero)),
    );
    let m_bot = v4_andnot(
        m_top,
        v4_or(
            v4_cmple(v4_add(v4_mul(vmu, vn), vt), vzero),
            v4_and(m_tle0, v4_cmplt(vn, vzero)),
        ),
    );
    (v4_movemask(m_top), v4_movemask(m_bot))
}

/// Satisfied update for `n = 4 * dim` contiguous rows (`updateEllipticAllTop`).
#[inline]
fn update_elliptic_all_top(i: usize, n: usize, state: &mut [i32], force: &mut [Real]) {
    let sat = ConstraintState::Satisfied as i32;
    for k in 0..n {
        force[i + k] = 0.0;
        state[i + k] = sat;
    }
}

/// Quadratic update for `n = 4 * dim` contiguous rows (`updateEllipticAllBottom`).
#[inline]
fn update_elliptic_all_bottom(
    i: usize,
    n: usize,
    efc_d: &[Real],
    jar: &[Real],
    state: &mut [i32],
    force: &mut [Real],
    flg_cost: bool,
    s: &mut Real,
) {
    if flg_cost {
        let vhalf = v4_splat(0.5);
        let mut acc = *s;
        let mut k = 0_usize;
        while k < n {
            let vj = v4_load(&jar[i + k..]);
            let vd = v4_load(&efc_d[i + k..]);
            v4_store(
                &mut force[i + k..],
                v4_mul(v4_xorsign(vd, true, true, true, true), vj),
            );
            acc = v4_addseq(acc, v4_mul(v4_mul(v4_mul(vhalf, vd), vj), vj));
            k += 4;
        }
        *s = acc;
    } else {
        let mut k = 0_usize;
        while k < n {
            let vj = v4_load(&jar[i + k..]);
            let vd = v4_load(&efc_d[i + k..]);
            v4_store(
                &mut force[i + k..],
                v4_mul(v4_xorsign(vd, true, true, true, true), vj),
            );
            k += 4;
        }
    }

    let quad = ConstraintState::Quadratic as i32;
    for k in 0..n {
        state[i + k] = quad;
    }
}

/// Compute 4-wide middle-zone (cone) normal force and accumulate cost in scalar lane order
/// (`ellipticConeNormal4`).
#[inline]
fn elliptic_cone_normal4(vd0: V4, vmu: V4, vn: V4, vt: V4, flg_cost: bool, s: &mut Real) -> V4 {
    let vmu2 = v4_mul(vmu, vmu);
    let vdm = v4_div(vd0, v4_mul(vmu2, v4_add(v4_splat(1.0), vmu2)));
    let vnmt = v4_sub(vn, v4_mul(vmu, vt));
    if flg_cost {
        *s = v4_addseq(*s, v4_mul(v4_mul(v4_mul(v4_splat(0.5), vdm), vnmt), vnmt));
    }
    v4_mul(v4_mul(v4_xorsign(vdm, true, true, true, true), vnmt), vmu)
}

/// Scalar update for one elliptic contact with precomputed `n`, `t`, and tangent vector `u`
/// (`updateEllipticLane`).
#[inline]
fn update_elliptic_lane(
    r: usize,
    dim: usize,
    con: &MjContact,
    n: Real,
    t: Real,
    u: &[Real],
    is_top: bool,
    is_bot: bool,
    efc_d: &[Real],
    jar: &[Real],
    state: &mut [i32],
    force: &mut [Real],
    flg_cost: bool,
    s: &mut Real,
) {
    let st = if is_top {
        for k in 0..dim {
            force[r + k] = 0.0;
        }
        ConstraintState::Satisfied as i32
    } else if is_bot {
        for k in 0..dim {
            let jk = jar[r + k];
            let dk = efc_d[r + k];
            force[r + k] = -dk * jk;
            if flg_cost {
                *s += 0.5 * dk * jk * jk;
            }
        }
        ConstraintState::Quadratic as i32
    } else {
        let mu = con.mu;
        let friction = &con.friction;
        let dm = efc_d[r] / (mu * mu * (1.0 + mu * mu));
        let nmt = n - mu * t;
        if flg_cost {
            *s += 0.5 * dm * nmt * nmt;
        }
        let fn_val = -dm * nmt * mu;
        force[r] = fn_val;
        for k in 1..dim {
            force[r + k] = -fn_val * (u[k - 1] / t) * friction[k - 1];
        }
        ConstraintState::Cone as i32
    };

    for k in 0..dim {
        state[r + k] = st;
    }
}

/// 4-wide batched update for 4 contiguous `dim == 3` elliptic contacts (`updateEllipticBatch3`).
#[inline]
fn update_elliptic_batch3(
    i: usize,
    cons: [&MjContact; 4],
    efc_d: &[Real],
    jar: &[Real],
    state: &mut [i32],
    force: &mut [Real],
    flg_cost: bool,
    s: &mut Real,
) {
    let (vj0, vj1, vj2) = v4_load4x3(&jar[i..]);
    let vf0 = v4_set(
        cons[0].friction[0],
        cons[1].friction[0],
        cons[2].friction[0],
        cons[3].friction[0],
    );
    let vf1 = v4_set(
        cons[0].friction[1],
        cons[1].friction[1],
        cons[2].friction[1],
        cons[3].friction[1],
    );
    let vmu = v4_set(cons[0].mu, cons[1].mu, cons[2].mu, cons[3].mu);

    let vu1 = v4_mul(vj1, vf0);
    let vu2 = v4_mul(vj2, vf1);
    let vt = v4_sqrt(v4_add(v4_mul(vu1, vu1), v4_mul(vu2, vu2)));
    let vn = v4_mul(vj0, vmu);

    let (top_bits, bot_bits) = elliptic_zone_masks(vmu, vn, vt);
    if top_bits == 15 {
        update_elliptic_all_top(i, 12, state, force);
        return;
    }
    if bot_bits == 15 {
        update_elliptic_all_bottom(i, 12, efc_d, jar, state, force, flg_cost, s);
        return;
    }
    if (top_bits | bot_bits) == 0 {
        let vd0 = v4_set(efc_d[i], efc_d[i + 3], efc_d[i + 6], efc_d[i + 9]);
        let vfn = elliptic_cone_normal4(vd0, vmu, vn, vt, flg_cost, s);
        let vnegfn = v4_xorsign(vfn, true, true, true, true);
        let vft0 = v4_mul(v4_mul(vnegfn, v4_div(vu1, vt)), vf0);
        let vft1 = v4_mul(v4_mul(vnegfn, v4_div(vu2, vt)), vf1);

        for lane in 0..4 {
            let r = i + 3 * lane;
            force[r] = vfn[lane];
            force[r + 1] = vft0[lane];
            force[r + 2] = vft1[lane];
        }
        let cone = ConstraintState::Cone as i32;
        for k in 0..12 {
            state[i + k] = cone;
        }
        return;
    }

    for lane in 0..4 {
        let bit = 1_u8 << lane;
        let u = [vu1[lane], vu2[lane]];
        update_elliptic_lane(
            i + 3 * lane,
            3,
            cons[lane],
            vn[lane],
            vt[lane],
            &u,
            (top_bits & bit) != 0,
            (bot_bits & bit) != 0,
            efc_d,
            jar,
            state,
            force,
            flg_cost,
            s,
        );
    }
}

/// 4-wide batched update for 4 contiguous `dim == 4` elliptic contacts (`updateEllipticBatch4`).
#[inline]
fn update_elliptic_batch4(
    i: usize,
    cons: [&MjContact; 4],
    efc_d: &[Real],
    jar: &[Real],
    state: &mut [i32],
    force: &mut [Real],
    flg_cost: bool,
    s: &mut Real,
) {
    let mut vj0 = v4_load(&jar[i..]);
    let mut vj1 = v4_load(&jar[i + 4..]);
    let mut vj2 = v4_load(&jar[i + 8..]);
    let mut vj3 = v4_load(&jar[i + 12..]);
    v4_transpose(&mut vj0, &mut vj1, &mut vj2, &mut vj3);

    let mut vf0 = v4_load3(&cons[0].friction);
    let mut vf1 = v4_load3(&cons[1].friction);
    let mut vf2 = v4_load3(&cons[2].friction);
    let mut vf3 = v4_load3(&cons[3].friction);
    v4_transpose(&mut vf0, &mut vf1, &mut vf2, &mut vf3);
    let vmu = v4_set(cons[0].mu, cons[1].mu, cons[2].mu, cons[3].mu);

    let vu1 = v4_mul(vj1, vf0);
    let vu2 = v4_mul(vj2, vf1);
    let vu3 = v4_mul(vj3, vf2);
    let vt = v4_sqrt(v4_add(
        v4_add(v4_mul(vu1, vu1), v4_mul(vu2, vu2)),
        v4_mul(vu3, vu3),
    ));
    let vn = v4_mul(vj0, vmu);

    let (top_bits, bot_bits) = elliptic_zone_masks(vmu, vn, vt);
    if top_bits == 15 {
        update_elliptic_all_top(i, 16, state, force);
        return;
    }
    if bot_bits == 15 {
        update_elliptic_all_bottom(i, 16, efc_d, jar, state, force, flg_cost, s);
        return;
    }
    if (top_bits | bot_bits) == 0 {
        let vd0 = v4_set(efc_d[i], efc_d[i + 4], efc_d[i + 8], efc_d[i + 12]);
        let mut vfn = elliptic_cone_normal4(vd0, vmu, vn, vt, flg_cost, s);
        let vnegfn = v4_xorsign(vfn, true, true, true, true);
        let mut vft0 = v4_mul(v4_mul(vnegfn, v4_div(vu1, vt)), vf0);
        let mut vft1 = v4_mul(v4_mul(vnegfn, v4_div(vu2, vt)), vf1);
        let mut vft2 = v4_mul(v4_mul(vnegfn, v4_div(vu3, vt)), vf2);

        v4_transpose(&mut vfn, &mut vft0, &mut vft1, &mut vft2);
        v4_store(&mut force[i..], vfn);
        v4_store(&mut force[i + 4..], vft0);
        v4_store(&mut force[i + 8..], vft1);
        v4_store(&mut force[i + 12..], vft2);

        let cone = ConstraintState::Cone as i32;
        for k in 0..16 {
            state[i + k] = cone;
        }
        return;
    }

    for lane in 0..4 {
        let bit = 1_u8 << lane;
        let u = [vu1[lane], vu2[lane], vu3[lane]];
        update_elliptic_lane(
            i + 4 * lane,
            4,
            cons[lane],
            vn[lane],
            vt[lane],
            &u,
            (top_bits & bit) != 0,
            (bot_bits & bit) != 0,
            efc_d,
            jar,
            state,
            force,
            flg_cost,
            s,
        );
    }
}

/// 4-wide batched update for 4 contiguous `dim == 6` elliptic contacts (`updateEllipticBatch6`).
#[inline]
fn update_elliptic_batch6(
    i: usize,
    cons: [&MjContact; 4],
    efc_d: &[Real],
    jar: &[Real],
    state: &mut [i32],
    force: &mut [Real],
    flg_cost: bool,
    s: &mut Real,
) {
    let mut vj0 = v4_load(&jar[i..]);
    let mut vj1 = v4_load(&jar[i + 6..]);
    let mut vj2 = v4_load(&jar[i + 12..]);
    let mut vj3 = v4_load(&jar[i + 18..]);
    v4_transpose(&mut vj0, &mut vj1, &mut vj2, &mut vj3);
    let vj4 = v4_set(jar[i + 4], jar[i + 10], jar[i + 16], jar[i + 22]);
    let vj5 = v4_set(jar[i + 5], jar[i + 11], jar[i + 17], jar[i + 23]);

    let mut vf0 = v4_load(&cons[0].friction);
    let mut vf1 = v4_load(&cons[1].friction);
    let mut vf2 = v4_load(&cons[2].friction);
    let mut vf3 = v4_load(&cons[3].friction);
    v4_transpose(&mut vf0, &mut vf1, &mut vf2, &mut vf3);
    let vf4 = v4_set(
        cons[0].friction[4],
        cons[1].friction[4],
        cons[2].friction[4],
        cons[3].friction[4],
    );
    let vmu = v4_set(cons[0].mu, cons[1].mu, cons[2].mu, cons[3].mu);

    let vu1 = v4_mul(vj1, vf0);
    let vu2 = v4_mul(vj2, vf1);
    let vu3 = v4_mul(vj3, vf2);
    let vu4 = v4_mul(vj4, vf3);
    let vu5 = v4_mul(vj5, vf4);
    let vtsqr = v4_add(
        v4_add(v4_mul(vu1, vu1), v4_mul(vu3, vu3)),
        v4_add(v4_mul(vu2, vu2), v4_mul(vu4, vu4)),
    );
    let vt = v4_sqrt(v4_add(vtsqr, v4_mul(vu5, vu5)));
    let vn = v4_mul(vj0, vmu);

    let (top_bits, bot_bits) = elliptic_zone_masks(vmu, vn, vt);
    if top_bits == 15 {
        update_elliptic_all_top(i, 24, state, force);
        return;
    }
    if bot_bits == 15 {
        update_elliptic_all_bottom(i, 24, efc_d, jar, state, force, flg_cost, s);
        return;
    }
    if (top_bits | bot_bits) == 0 {
        let vd0 = v4_set(efc_d[i], efc_d[i + 6], efc_d[i + 12], efc_d[i + 18]);
        let mut vfn = elliptic_cone_normal4(vd0, vmu, vn, vt, flg_cost, s);
        let vnegfn = v4_xorsign(vfn, true, true, true, true);
        let mut vft0 = v4_mul(v4_mul(vnegfn, v4_div(vu1, vt)), vf0);
        let mut vft1 = v4_mul(v4_mul(vnegfn, v4_div(vu2, vt)), vf1);
        let mut vft2 = v4_mul(v4_mul(vnegfn, v4_div(vu3, vt)), vf2);
        let vft3 = v4_mul(v4_mul(vnegfn, v4_div(vu4, vt)), vf3);
        let vft4 = v4_mul(v4_mul(vnegfn, v4_div(vu5, vt)), vf4);

        v4_transpose(&mut vfn, &mut vft0, &mut vft1, &mut vft2);
        v4_store(&mut force[i..], vfn);
        force[i + 4] = vft3[0];
        force[i + 5] = vft4[0];
        v4_store(&mut force[i + 6..], vft0);
        force[i + 10] = vft3[1];
        force[i + 11] = vft4[1];
        v4_store(&mut force[i + 12..], vft1);
        force[i + 16] = vft3[2];
        force[i + 17] = vft4[2];
        v4_store(&mut force[i + 18..], vft2);
        force[i + 22] = vft3[3];
        force[i + 23] = vft4[3];

        let cone = ConstraintState::Cone as i32;
        for k in 0..24 {
            state[i + k] = cone;
        }
        return;
    }

    for lane in 0..4 {
        let bit = 1_u8 << lane;
        let u = [vu1[lane], vu2[lane], vu3[lane], vu4[lane], vu5[lane]];
        update_elliptic_lane(
            i + 6 * lane,
            6,
            cons[lane],
            vn[lane],
            vt[lane],
            &u,
            (top_bits & bit) != 0,
            (bot_bits & bit) != 0,
            efc_d,
            jar,
            state,
            force,
            flg_cost,
            s,
        );
    }
}

/// Check whether 4 contiguous elliptic contacts of dimension `dim` start at row `i`
/// (`matchEllipticBatch4`).
#[inline]
fn match_elliptic_batch4<'a>(
    i: usize,
    nefc: usize,
    dim: usize,
    efc_type: &[i32],
    efc_id: &[i32],
    contact: &'a [MjContact],
) -> Option<[&'a MjContact; 4]> {
    let ell = ConstraintType::ContactElliptic as i32;
    let dim_i32 = to_i32(dim);
    if i + 4 * dim > nefc
        || efc_type[i] != ell
        || efc_type[i + dim] != ell
        || efc_type[i + 2 * dim] != ell
        || efc_type[i + 3 * dim] != ell
    {
        return None;
    }
    let c0 = &contact[idx(efc_id[i])];
    let c1 = &contact[idx(efc_id[i + dim])];
    let c2 = &contact[idx(efc_id[i + 2 * dim])];
    let c3 = &contact[idx(efc_id[i + 3 * dim])];
    if c0.dim == dim_i32 && c1.dim == dim_i32 && c2.dim == dim_i32 && c3.dim == dim_i32 {
        Some([c0, c1, c2, c3])
    } else {
        None
    }
}

/// Scalar update for a single elliptic contact matching `mju_norm(U, dim - 1)` reduction order
/// bit-for-bit (`updateEllipticScalar`).
#[inline]
fn update_elliptic_scalar(
    i: usize,
    con: &MjContact,
    efc_d: &[Real],
    jar: &[Real],
    state: &mut [i32],
    force: &mut [Real],
    flg_cost: bool,
    s: &mut Real,
) {
    let mu = con.mu;
    let friction = &con.friction;
    let dim = idx(con.dim);

    let mut u = [0.0 as Real; 5];
    let n = jar[i] * mu;
    for j in 1..dim {
        u[j - 1] = jar[i + j] * friction[j - 1];
    }

    let tsqr = if dim == 3 {
        u[0] * u[0] + u[1] * u[1]
    } else if dim == 4 {
        (u[0] * u[0] + u[1] * u[1]) + u[2] * u[2]
    } else if dim == 6 {
        ((u[0] * u[0] + u[2] * u[2]) + (u[1] * u[1] + u[3] * u[3])) + u[4] * u[4]
    } else {
        let len = dim.saturating_sub(1);
        dot(&u[..len], &u[..len])
    };
    let t = tsqr.sqrt();

    let is_top = n >= mu * t || (t <= 0.0 && n >= 0.0);
    let is_bot = !is_top && (mu * n + t <= 0.0 || (t <= 0.0 && n < 0.0));
    update_elliptic_lane(
        i, dim, con, n, t, &u, is_top, is_bot, efc_d, jar, state, force, flg_cost, s,
    );
}

/// Update contacts from the first elliptic cone (`updateEllipticContacts`).
#[inline(never)]
fn update_elliptic_contacts(
    start: usize,
    nefc: usize,
    efc_d: &[Real],
    jar: &[Real],
    efc_type: &[i32],
    efc_id: &[i32],
    contact: &[MjContact],
    state: &mut [i32],
    force: &mut [Real],
    flg_cost: bool,
    mut s: Real,
) -> Real {
    let ell = ConstraintType::ContactElliptic as i32;
    let sat = ConstraintState::Satisfied as i32;
    let quad = ConstraintState::Quadratic as i32;
    let mut i = start;

    while i < nefc {
        if efc_type[i] != ell {
            if jar[i] >= 0.0 {
                force[i] = 0.0;
                state[i] = sat;
            } else {
                force[i] = -efc_d[i] * jar[i];
                if flg_cost {
                    s += efc_d[i] * jar[i] * jar[i] / 2.0;
                }
                state[i] = quad;
            }
            i += 1;
            continue;
        }

        let c0 = &contact[idx(efc_id[i])];
        let dim = idx(c0.dim);

        if dim == 3 {
            while let Some(cons) = match_elliptic_batch4(i, nefc, 3, efc_type, efc_id, contact) {
                update_elliptic_batch3(i, cons, efc_d, jar, state, force, flg_cost, &mut s);
                i += 12;
            }
            while i < nefc && efc_type[i] == ell && contact[idx(efc_id[i])].dim == 3 {
                update_elliptic_scalar(
                    i,
                    &contact[idx(efc_id[i])],
                    efc_d,
                    jar,
                    state,
                    force,
                    flg_cost,
                    &mut s,
                );
                i += 3;
            }
        } else if dim == 4 {
            while let Some(cons) = match_elliptic_batch4(i, nefc, 4, efc_type, efc_id, contact) {
                update_elliptic_batch4(i, cons, efc_d, jar, state, force, flg_cost, &mut s);
                i += 16;
            }
            while i < nefc && efc_type[i] == ell && contact[idx(efc_id[i])].dim == 4 {
                update_elliptic_scalar(
                    i,
                    &contact[idx(efc_id[i])],
                    efc_d,
                    jar,
                    state,
                    force,
                    flg_cost,
                    &mut s,
                );
                i += 4;
            }
        } else if dim == 6 {
            while let Some(cons) = match_elliptic_batch4(i, nefc, 6, efc_type, efc_id, contact) {
                update_elliptic_batch6(i, cons, efc_d, jar, state, force, flg_cost, &mut s);
                i += 24;
            }
            while i < nefc && efc_type[i] == ell && contact[idx(efc_id[i])].dim == 6 {
                update_elliptic_scalar(
                    i,
                    &contact[idx(efc_id[i])],
                    efc_d,
                    jar,
                    state,
                    force,
                    flg_cost,
                    &mut s,
                );
                i += 6;
            }
        } else {
            update_elliptic_scalar(i, c0, efc_d, jar, state, force, flg_cost, &mut s);
            i += dim.max(1);
        }
    }

    s
}

/// Compute constraint `state`, `force`, and optional primal `cost` (`mj_constraintUpdate_impl`).
pub fn constraint_update_impl(
    ne: usize,
    nf: usize,
    nefc: usize,
    efc_d: &[Real],
    efc_r: &[Real],
    floss: &[Real],
    jar: &[Real],
    efc_type: &[i32],
    efc_id: &[i32],
    contact: Option<&[MjContact]>,
    state: &mut [i32],
    force: &mut [Real],
    cost: Option<&mut Real>,
) {
    let mut s: Real = 0.0;
    if nefc == 0 {
        if let Some(c) = cost {
            *c = 0.0;
        }
        return;
    }

    let flg_cost = cost.is_some();
    let quad = ConstraintState::Quadratic as i32;
    let linneg = ConstraintState::LinearNeg as i32;
    let linpos = ConstraintState::LinearPos as i32;
    let sat = ConstraintState::Satisfied as i32;

    for i in 0..ne {
        force[i] = -efc_d[i] * jar[i];
        if flg_cost {
            s += efc_d[i] * jar[i] * jar[i] / 2.0;
        }
        state[i] = quad;
    }

    for i in ne..ne + nf {
        if jar[i] <= -efc_r[i] * floss[i] {
            if flg_cost {
                s += -efc_r[i] * floss[i] * floss[i] / 2.0 - floss[i] * jar[i];
            }
            force[i] = floss[i];
            state[i] = linneg;
        } else if jar[i] >= efc_r[i] * floss[i] {
            if flg_cost {
                s += -efc_r[i] * floss[i] * floss[i] / 2.0 + floss[i] * jar[i];
            }
            force[i] = -floss[i];
            state[i] = linpos;
        } else {
            force[i] = -efc_d[i] * jar[i];
            if flg_cost {
                s += efc_d[i] * jar[i] * jar[i] / 2.0;
            }
            state[i] = quad;
        }
    }

    let Some(contact_slice) = contact else {
        for i in ne + nf..nefc {
            if jar[i] >= 0.0 {
                force[i] = 0.0;
                state[i] = sat;
            } else {
                force[i] = -efc_d[i] * jar[i];
                if flg_cost {
                    s += efc_d[i] * jar[i] * jar[i] / 2.0;
                }
                state[i] = quad;
            }
        }
        if let Some(c) = cost {
            *c = s;
        }
        return;
    };

    let ell = ConstraintType::ContactElliptic as i32;
    let mut i = ne + nf;
    while i < nefc && efc_type[i] != ell {
        if jar[i] >= 0.0 {
            force[i] = 0.0;
            state[i] = sat;
        } else {
            force[i] = -efc_d[i] * jar[i];
            if flg_cost {
                s += efc_d[i] * jar[i] * jar[i] / 2.0;
            }
            state[i] = quad;
        }
        i += 1;
    }

    if i < nefc {
        s = update_elliptic_contacts(
            i,
            nefc,
            efc_d,
            jar,
            efc_type,
            efc_id,
            contact_slice,
            state,
            force,
            flg_cost,
            s,
        );
    }

    if let Some(c) = cost {
        *c = s;
    }
}

/// Compute `efc_state`, `efc_force`, `qfrc_constraint`, and optional `cost` (`mj_constraintUpdate`).
pub fn constraint_update(
    model: &MjModel,
    data: &mut MjData,
    jar: &[Real],
    cost: Option<&mut Real>,
) {
    let ne = idx(data.ne);
    let nf = idx(data.nf);
    let nefc = idx(data.nefc);
    constraint_update_impl(
        ne,
        nf,
        nefc,
        &data.efc_D,
        &data.efc_R,
        &data.efc_frictionloss,
        jar,
        &data.efc_type,
        &data.efc_id,
        Some(&data.contact),
        &mut data.efc_state,
        &mut data.efc_force,
        cost,
    );
    let mut qfrc_constraint = core::mem::take(&mut data.qfrc_constraint);
    mul_jac_t_vec(model, data, &mut qfrc_constraint, &data.efc_force);
    data.qfrc_constraint = qfrc_constraint;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constraint_update_impl_handles_equality_friction_and_elliptic_zones() {
        let con = MjContact {
            dim: 3,
            mu: 0.5,
            friction: [0.5, 0.5, 0.005, 0.0001, 0.0001],
            ..MjContact::default()
        };

        let efc_d = [10.0, 4.0, 8.0, 8.0, 8.0];
        let efc_r = [0.1, 0.25, 0.125, 0.125, 0.125];
        let floss = [0.0, 2.0, 0.0, 0.0, 0.0];
        // Row 0: equality; Row 1: saturated positive friction (jar = 1.0 >= 0.25*2.0 = 0.5);
        // Rows 2..5: elliptic contact in middle cone zone (N = -0.5, T = sqrt(0.5^2 + 0) = 0.5,
        // mu*N + T = 0.25 > 0, N < mu*T = 0.25).
        let jar = [-0.2, 1.0, -1.0, 1.0, 0.0];
        let efc_type = [
            ConstraintType::Equality as i32,
            ConstraintType::FrictionDof as i32,
            ConstraintType::ContactElliptic as i32,
            ConstraintType::ContactElliptic as i32,
            ConstraintType::ContactElliptic as i32,
        ];
        let efc_id = [0, 0, 0, 0, 0];
        let mut state = [0_i32; 5];
        let mut force = [0.0 as Real; 5];
        let mut cost: Real = 0.0;

        constraint_update_impl(
            1,
            1,
            5,
            &efc_d,
            &efc_r,
            &floss,
            &jar,
            &efc_type,
            &efc_id,
            Some(&[con]),
            &mut state,
            &mut force,
            Some(&mut cost),
        );

        assert_eq!(state[0], ConstraintState::Quadratic as i32);
        assert_eq!(state[1], ConstraintState::LinearPos as i32);
        assert_eq!(state[2], ConstraintState::Cone as i32);
        assert_eq!(state[3], ConstraintState::Cone as i32);
        assert_eq!(state[4], ConstraintState::Cone as i32);
        assert!((force[0] - 2.0).abs() < 1e-6);
        assert!((force[1] + 2.0).abs() < 1e-6);
        assert!(force[2] > 0.0);
        assert!(force[3] < 0.0);
        assert!(cost.is_finite() && cost > 0.0);
    }

    #[test]
    fn get_impedance_endpoints_and_quadratic_curve() {
        let solimp = [0.9, 0.95, 0.01, 0.5, 2.0];
        let (imp0, impp0) = get_impedance(&solimp, 0.0, 0.0, false, 2.0, 2.0);
        assert!((imp0 - 0.9).abs() < 1e-6);
        assert!(impp0.abs() < 1e-6);

        let (imp_sat, impp_sat) = get_impedance(&solimp, -0.02, 0.0, false, 2.0, 2.0);
        assert!((imp_sat - 0.95).abs() < 1e-6);
        assert!(impp_sat.abs() < 1e-6);

        let (imp_mid, impp_mid) = get_impedance(&solimp, 0.005, 0.0, false, 2.0, 2.0);
        assert!((imp_mid - 0.925).abs() < 1e-6);
        assert!(impp_mid > 0.0);
    }
}

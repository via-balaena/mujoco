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
    ConstraintState, ConstraintType, DisableFlags, EnableFlags, EqualityType, JointType,
    MJ_MAXIMP, MJ_MINIMP, MJ_MINVAL, MJ_NEQDATA, MJ_NIMP, MJ_NREF, MjContact, MjData, MjModel,
    MjSize, ObjType, Real, SleepState, WarningType, default_solref, usize_to_real,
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
    add_to_scl, add_to3, add3, copy, dot, dot3, mju_max, mju_min, mul_mat_vec, mul_mat_vec3,
    normalize3, normalize4, scl, scl_in_place, scl3, sqr_mat_td, sub3, transpose, zero,
};
use crate::passive::def_gradient;
use crate::sleep::{dof_sleep_state, joint_sleep_state, sleep_state_or_awake, tendon_sleep_state};
use crate::solve::solve_m2_impl;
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
fn v4_xorsign(v: V4, s0: bool, s1: bool, s2: bool, s3: bool) -> V4 {
    [
        if s0 { -v[0] } else { v[0] },
        if s1 { -v[1] } else { v[1] },
        if s2 { -v[2] } else { v[2] },
        if s3 { -v[3] } else { v[3] },
    ]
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
const fn v4_select(m: Mask4, t: V4, f: V4) -> V4 {
    [
        if m[0] { t[0] } else { f[0] },
        if m[1] { t[1] } else { f[1] },
        if m[2] { t[2] } else { f[2] },
        if m[3] { t[3] } else { f[3] },
    ]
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
    let nj = mjsize_usize(data.nJ);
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

/// Build per-cell combined sparse `DoF` chain and `3 * npc x cell_nnz` node Jacobians (`cellNodeJac`).
fn cell_node_jac(
    model: &MjModel,
    data: &mut MjData,
    flex_id: usize,
    npc: usize,
    gindices: &[i32],
    nv: usize,
    xpos_c: &[Real],
    cell_chain: &mut [i32],
) -> (usize, Vec<Real>) {
    let nstart = idx(model.flex_nodeadr[flex_id]);
    let bodyid = &model.flex_nodebodyid[nstart..];

    record_stack_alloc::<i32>(data, nv);
    record_stack_alloc::<i32>(data, nv);
    let mut dof_used = vec![false; nv];
    let mut temp_chain = vec![0_i32; nv];
    for n in 0..npc {
        let temp_nnz = body_chain(model, idx(bodyid[idx(gindices[n])]), &mut temp_chain);
        for &d_idx in &temp_chain[..temp_nnz] {
            dof_used[idx(d_idx)] = true;
        }
    }
    let mut cell_nnz = 0_usize;
    for (q, &used) in dof_used.iter().enumerate() {
        if used {
            cell_chain[cell_nnz] = to_i32(q);
            cell_nnz += 1;
        }
    }

    record_stack_alloc::<Real>(data, 3 * npc * cell_nnz);
    record_stack_alloc::<i32>(data, nv);
    record_stack_alloc::<Real>(data, 3 * nv);
    let mut node_jac = vec![0.0 as Real; 3 * npc * cell_nnz];
    let mut chain_col = vec![0_i32; nv];
    let mut blk_jac = vec![0.0 as Real; 3 * nv];

    for n in 0..npc {
        let body = idx(bodyid[idx(gindices[n])]);
        let chain_n = body_chain(model, body, &mut chain_col);
        zero(&mut blk_jac[..3 * chain_n]);
        let pt = slice3(xpos_c, 3 * n);
        jac_sparse(
            model,
            data,
            Some(&mut blk_jac),
            None,
            &pt,
            body,
            chain_n,
            &chain_col,
            false,
        );
        for r in 0..3 {
            for k in 0..chain_n {
                let target = chain_col[k];
                for cc in 0..cell_nnz {
                    if cell_chain[cc] == target {
                        node_jac[(3 * n + r) * cell_nnz + cc] = blk_jac[r * chain_n + k];
                        break;
                    }
                }
            }
        }
    }

    (cell_nnz, node_jac)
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
    let obj2 = idx(model.eq_obj2id[eq_id]);

    if model.eq_objtype[eq_id] == (ObjType::Body as i32) {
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
    } else {
        (
            slice3(&data.site_xpos, 3 * obj1),
            slice3(&data.site_xpos, 3 * obj2),
            idx(model.site_bodyid[obj1]),
            idx(model.site_bodyid[obj2]),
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

    if !is_sparse(model) {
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
    } else {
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

    let sparse = is_sparse(model);
    let mark = data.arena.mark_stack();
    let mut chain = if sparse {
        record_stack_alloc::<i32>(data, nv);
        vec![0_i32; nv]
    } else {
        Vec::new()
    };

    let mut jacdot1: Vec<Real> = Vec::new();
    let mut jacdot2: Vec<Real> = Vec::new();
    let mut jacrdot1: Vec<Real> = Vec::new();
    let mut jacrdot2: Vec<Real> = Vec::new();

    let mut row = 0_usize;
    while row < ne {
        let eq_id_i32 = data.efc_id[row];
        let eq_id = idx(eq_id_i32);
        let eq_type = model.eq_type[eq_id];

        if eq_type == (EqualityType::Connect as i32) || eq_type == (EqualityType::Weld as i32) {
            let is_weld = eq_type == (EqualityType::Weld as i32);
            if jacdot1.is_empty() {
                record_stack_alloc::<Real>(data, 3 * nv);
                record_stack_alloc::<Real>(data, 3 * nv);
                jacdot1.resize(3 * nv, 0.0);
                jacdot2.resize(3 * nv, 0.0);
            }
            if is_weld && jacrdot1.is_empty() {
                record_stack_alloc::<Real>(data, 3 * nv);
                record_stack_alloc::<Real>(data, 3 * nv);
                jacrdot1.resize(3 * nv, 0.0);
                jacrdot2.resize(3 * nv, 0.0);
            }

            let obj1 = idx(model.eq_obj1id[eq_id]);
            let obj2 = idx(model.eq_obj2id[eq_id]);
            let (pos1, pos2, body1, body2) = equality_anchors(model, data, eq_id);

            let mut jdv1 = [0.0 as Real; 3];
            let mut jdv2 = [0.0 as Real; 3];
            let mut jrdv1 = [0.0 as Real; 3];
            let mut jrdv2 = [0.0 as Real; 3];

            if sparse {
                let nv_chain = merge_chain(model, &mut chain, body1, body2, false);
                if nv_chain > 0 {
                    jac_dot_sparse(
                        model,
                        data,
                        Some(&mut jacdot1),
                        if is_weld {
                            Some(&mut jacrdot1)
                        } else {
                            None
                        },
                        &pos1,
                        body1,
                        nv_chain,
                        &chain,
                        false,
                    );
                    jac_dot_sparse(
                        model,
                        data,
                        Some(&mut jacdot2),
                        if is_weld {
                            Some(&mut jacrdot2)
                        } else {
                            None
                        },
                        &pos2,
                        body2,
                        nv_chain,
                        &chain,
                        false,
                    );

                    jdv1 = dot_sparse_x3(
                        &jacdot1[..nv_chain],
                        &jacdot1[nv_chain..2 * nv_chain],
                        &jacdot1[2 * nv_chain..3 * nv_chain],
                        &data.qvel,
                        nv_chain,
                        &chain,
                    );
                    jdv2 = dot_sparse_x3(
                        &jacdot2[..nv_chain],
                        &jacdot2[nv_chain..2 * nv_chain],
                        &jacdot2[2 * nv_chain..3 * nv_chain],
                        &data.qvel,
                        nv_chain,
                        &chain,
                    );
                    if is_weld {
                        jrdv1 = dot_sparse_x3(
                            &jacrdot1[..nv_chain],
                            &jacrdot1[nv_chain..2 * nv_chain],
                            &jacrdot1[2 * nv_chain..3 * nv_chain],
                            &data.qvel,
                            nv_chain,
                            &chain,
                        );
                        jrdv2 = dot_sparse_x3(
                            &jacrdot2[..nv_chain],
                            &jacrdot2[nv_chain..2 * nv_chain],
                            &jacrdot2[2 * nv_chain..3 * nv_chain],
                            &data.qvel,
                            nv_chain,
                            &chain,
                        );
                    }
                }
            } else {
                jac_dot(
                    model,
                    data,
                    Some(&mut jacdot1),
                    if is_weld {
                        Some(&mut jacrdot1)
                    } else {
                        None
                    },
                    &pos1,
                    body1,
                );
                jac_dot(
                    model,
                    data,
                    Some(&mut jacdot2),
                    if is_weld {
                        Some(&mut jacrdot2)
                    } else {
                        None
                    },
                    &pos2,
                    body2,
                );

                mul_mat_vec(&mut jdv1, &jacdot1, &data.qvel, 3, nv);
                mul_mat_vec(&mut jdv2, &jacdot2, &data.qvel, 3, nv);
                if is_weld {
                    mul_mat_vec(&mut jrdv1, &jacrdot1, &data.qvel, 3, nv);
                    mul_mat_vec(&mut jrdv2, &jacrdot2, &data.qvel, 3, nv);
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
}

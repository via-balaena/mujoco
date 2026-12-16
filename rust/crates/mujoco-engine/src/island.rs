// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Constraint island discovery, disjoint-set union (`DSU`), sparse adjacency flood-fill,
//! and island-ordered degree-of-freedom / constraint permutations
//! (`src/engine/engine_island.h` and `src/engine/engine_island.c` port).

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
    ConstraintType, DisableFlags, EnableFlags, EqualityType, MjContact, MjData, MjModel, ObjType,
    Real, TrnType, WarningType,
};

use crate::core_util::{
    MJ_MAX_FLEX_INTERP_W, contact_body_weight, eff_actuator_possible, eff_couplings, eff_flex_any,
    eff_flex_possible, eff_tendon_possible, is_metric, is_sparse, model_disabled, model_enabled,
    rod_chain_twist_jnt, rod_has_twist, warning,
};
use crate::scratch::{SLOT_ISLAND, reuse_fill, reuse_zero, with_slot};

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
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn real_to_usize(x: Real) -> usize {
    if x > 0.0 { x as usize } else { 0 }
}

#[inline]
fn alloc_arena_typed<T>(data: &mut MjData, count: usize) -> bool {
    let Some(bytes) = count.checked_mul(size_of::<T>()) else {
        return false;
    };
    data.arena.alloc_arena(bytes, align_of::<T>()).is_ok()
}

#[inline]
fn cnstr_full(data: &mut MjData) {
    let info = i32::try_from(data.narena).unwrap_or(i32::MAX);
    warning(data, WarningType::CnstrFull, info);
    data.clear_efc();
}

/// Allocate island arrays on `data.arena` with exact C `MJDATA_ARENA_POINTERS_ISLAND` byte
/// accounting, and resize all 29 distinct [`MjData`] island vectors (`arenaAllocIsland`).
fn arena_alloc_island(model: &MjModel, data: &mut MjData) -> bool {
    let ntree = mjsize_usize(model.ntree);
    let nv = mjsize_usize(model.nv);
    let nisland = idx(data.nisland);
    let nidof = idx(data.nidof);
    let nefc = idx(data.nefc);

    let single_efc = nisland == 1 && nefc > 0;
    let all_dofs = nisland == 1 && nidof == nv;

    // Allocate on `data.arena` in exact `MJDATA_ARENA_POINTERS_ISLAND` declaration order,
    // skipping `alloc_arena` for the 8 `IS_SINGLE_EFC_ALIAS` buffers when `single_efc` and for
    // `map_idof2dof` when `all_dofs`, matching C `arenaAllocIsland` byte-for-byte.
    let ok = alloc_arena_typed::<i32>(data, ntree) // 1. tree_island
        && alloc_arena_typed::<i32>(data, nisland) // 2. island_ntree
        && alloc_arena_typed::<i32>(data, nisland) // 3. island_itreeadr
        && alloc_arena_typed::<i32>(data, ntree) // 4. map_itree2tree
        && alloc_arena_typed::<i32>(data, nv) // 5. dof_island
        && alloc_arena_typed::<i32>(data, nisland) // 6. island_nv
        && alloc_arena_typed::<i32>(data, nisland) // 7. island_idofadr
        && alloc_arena_typed::<i32>(data, nisland) // 8. island_dofadr
        && alloc_arena_typed::<i32>(data, nv) // 9. map_dof2idof
        && (all_dofs || alloc_arena_typed::<i32>(data, nv)) // 10. map_idof2dof
        && alloc_arena_typed::<Real>(data, nidof) // 11. ifrc_smooth
        && alloc_arena_typed::<Real>(data, nidof) // 12. iacc_smooth
        && alloc_arena_typed::<Real>(data, nidof) // 13. iacc
        && alloc_arena_typed::<i32>(data, nefc) // 14. efc_island
        && alloc_arena_typed::<i32>(data, nisland) // 15. island_ne
        && alloc_arena_typed::<i32>(data, nisland) // 16. island_nf
        && alloc_arena_typed::<i32>(data, nisland) // 17. island_nefc
        && alloc_arena_typed::<i32>(data, nisland) // 18. island_iefcadr
        && alloc_arena_typed::<i32>(data, nefc) // 19. map_efc2iefc
        && (single_efc || alloc_arena_typed::<i32>(data, nefc)) // 20. map_iefc2efc
        && (single_efc || alloc_arena_typed::<i32>(data, nefc)) // 21. iefc_type
        && (single_efc || alloc_arena_typed::<i32>(data, nefc)) // 22. iefc_id
        && (single_efc || alloc_arena_typed::<Real>(data, nefc)) // 23. iefc_frictionloss
        && (single_efc || alloc_arena_typed::<Real>(data, nefc)) // 24. iefc_D
        && (single_efc || alloc_arena_typed::<Real>(data, nefc)) // 25. iefc_R
        && (single_efc || alloc_arena_typed::<Real>(data, nefc)) // 26. iefc_aref
        && alloc_arena_typed::<i32>(data, nefc) // 27. iefc_state
        && (single_efc || alloc_arena_typed::<Real>(data, nefc)) // 28. iefc_force
        && alloc_arena_typed::<Real>(data, nidof); // 29. ifrc_constraint

    if !ok {
        cnstr_full(data);
        return false;
    }

    // Safe Rust stores each field in a distinct `Vec` on `MjData` rather than raw pointer aliases,
    // so all 29 vectors are unconditionally sized even when `single_efc` or `all_dofs` is active.
    reuse_zero(&mut data.tree_island, ntree);
    reuse_zero(&mut data.island_ntree, nisland);
    reuse_zero(&mut data.island_itreeadr, nisland);
    reuse_zero(&mut data.map_itree2tree, ntree);
    reuse_zero(&mut data.dof_island, nv);
    reuse_zero(&mut data.island_nv, nisland);
    reuse_zero(&mut data.island_idofadr, nisland);
    reuse_zero(&mut data.island_dofadr, nisland);
    reuse_zero(&mut data.map_dof2idof, nv);
    reuse_zero(&mut data.map_idof2dof, nv);
    reuse_zero(&mut data.ifrc_smooth, nidof);
    reuse_zero(&mut data.iacc_smooth, nidof);
    reuse_zero(&mut data.iacc, nidof);
    reuse_zero(&mut data.efc_island, nefc);
    reuse_zero(&mut data.island_ne, nisland);
    reuse_zero(&mut data.island_nf, nisland);
    reuse_zero(&mut data.island_nefc, nisland);
    reuse_zero(&mut data.island_iefcadr, nisland);
    reuse_zero(&mut data.map_efc2iefc, nefc);
    reuse_zero(&mut data.map_iefc2efc, nefc);
    reuse_zero(&mut data.iefc_type, nefc);
    reuse_zero(&mut data.iefc_id, nefc);
    reuse_zero(&mut data.iefc_frictionloss, nefc);
    reuse_zero(&mut data.iefc_D, nefc);
    reuse_zero(&mut data.iefc_R, nefc);
    reuse_zero(&mut data.iefc_aref, nefc);
    reuse_zero(&mut data.iefc_state, nefc);
    reuse_zero(&mut data.iefc_force, nefc);
    reuse_zero(&mut data.ifrc_constraint, nidof);

    true
}

// -------------------------- Union-find and flood-fill --------------------------

/// Find the canonical root of active `tree` in `parent` with full path compression (`mj_dsuRoot`).
pub fn dsu_root(parent: &mut [i32], tree: usize) -> usize {
    let mut root = tree;
    while idx(parent[root]) != root {
        root = idx(parent[root]);
    }

    let root_i32 = to_i32(root);
    let mut cur = tree;
    while idx(parent[cur]) != cur {
        let next = idx(parent[cur]);
        parent[cur] = root_i32;
        cur = next;
    }

    root
}

/// Activate and union two incident kinematic trees in `parent`; `-1` denotes a static endpoint (`mj_dsuMerge`).
pub fn dsu_merge(parent: &mut [i32], tree1: i32, tree2: i32) {
    if tree1 == -1 && tree2 == -1 {
        return;
    }

    let mut t1 = tree1;
    let mut t2 = tree2;
    if t1 == -1 {
        t1 = t2;
    }
    if t2 == -1 {
        t2 = t1;
    }

    let u1 = idx(t1);
    let u2 = idx(t2);
    if parent[u1] == -1 {
        parent[u1] = t1;
    }
    if parent[u2] == -1 {
        parent[u2] = t2;
    }

    if parent[u1] == parent[u2] {
        return;
    }

    let root1 = dsu_root(parent, u1);
    let root2 = dsu_root(parent, u2);
    if root1 < root2 {
        parent[root2] = to_i32(root1);
    } else if root2 < root1 {
        parent[root1] = to_i32(root2);
    }
}

/// Assign deterministic island indices in ascending canonical-root order and accumulate total
/// island degrees of freedom into `nidof`, returning `nisland` (`mj_dsuAssign`).
pub fn dsu_assign(
    island: &mut [i32],
    parent: &mut [i32],
    tree_dofnum: &[i32],
    ntree: usize,
    nidof: &mut usize,
) -> usize {
    let mut nisland = 0_usize;
    *nidof = 0;
    for tree in 0..ntree {
        if parent[tree] == -1 {
            island[tree] = -1;
            continue;
        }

        if idx(parent[tree]) == tree {
            island[tree] = to_i32(nisland);
            nisland += 1;
        } else {
            let p = idx(parent[tree]);
            parent[tree] = parent[p];
            let root = idx(parent[tree]);
            island[tree] = island[root];
        }
        *nidof += idx(tree_dofnum[tree]);
    }

    nisland
}

/// Discover connected components ("islands") of an `nr x nr` sparse symmetric adjacency graph via
/// depth-first traversal, writing `-1` for isolated vertices (`rownnz[i] == 0`) and returning
/// `nisland` (`mj_floodFill`).
pub fn flood_fill(
    island: &mut [i32],
    nr: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    stack: &mut [i32],
) -> usize {
    let mut nisland = 0_usize;
    island[..nr].fill(-1);

    for i in 0..nr {
        if island[i] != -1 || rownnz[i] == 0 {
            continue;
        }

        let mut nstack = 1_usize;
        stack[0] = to_i32(i);

        while nstack > 0 {
            nstack -= 1;
            let v = idx(stack[nstack]);
            if island[v] != -1 {
                continue;
            }

            island[v] = to_i32(nisland);

            let nnz = idx(rownnz[v]);
            let adr = idx(rowadr[v]);
            stack[nstack..nstack + nnz].copy_from_slice(&colind[adr..adr + nnz]);
            nstack += nnz;
        }

        nisland += 1;
    }

    nisland
}

// -------------------------- Tree incidence iterators & metric couplings --------------------------

/// Iterator state for scanning kinematic trees touched by a scalar constraint row (`mjTreeIter`).
struct TreeIter {
    /// Pre-calculated trees for special-cased constraints (`-2` = empty/sentinel).
    trees: [i32; 2],
    /// Current lookup index in generic Jacobian row scan (`None` when disabled).
    jac_idx: Option<usize>,
    /// Previous tree encountered during generic Jacobian scan.
    tree_prev: i32,
}

impl TreeIter {
    fn init(model: &MjModel, data: &MjData, row: usize) -> Option<Self> {
        let mut iter = Self {
            trees: [-2, -2],
            jac_idx: None,
            tree_prev: -1,
        };

        let efc_type = data.efc_type[row];
        let efc_id = idx(data.efc_id[row]);

        if efc_type == (ConstraintType::FrictionDof as i32) {
            iter.trees[0] = model.dof_treeid[efc_id];
        } else if efc_type == (ConstraintType::LimitJoint as i32) {
            iter.trees[0] = model.dof_treeid[idx(model.jnt_dofadr[efc_id])];
        } else if efc_type == (ConstraintType::Equality as i32)
            && (model.eq_type[efc_id] == (EqualityType::Connect as i32)
                || model.eq_type[efc_id] == (EqualityType::Weld as i32))
        {
            let mut b1 = idx(model.eq_obj1id[efc_id]);
            let mut b2 = idx(model.eq_obj2id[efc_id]);
            if model.eq_objtype[efc_id] == (ObjType::Site as i32) {
                b1 = idx(model.site_bodyid[b1]);
                b2 = idx(model.site_bodyid[b2]);
            }
            iter.trees[0] = model.body_treeid[b1];
            iter.trees[1] = model.body_treeid[b2];
            if iter.trees[0] < 0 && iter.trees[1] < 0 {
                return None;
            }
        } else {
            iter.jac_idx = Some(0);
        }

        Some(iter)
    }

    fn next(&mut self, model: &MjModel, data: &MjData, row: usize) -> i32 {
        if self.trees[0] != -2 {
            let tree = self.trees[0];
            self.trees[0] = self.trees[1];
            self.trees[1] = -2;
            return tree;
        }

        let Some(start_idx) = self.jac_idx else {
            return -2;
        };

        let mut j = start_idx;
        let mut tree_next = -2_i32;

        if is_sparse(model) {
            let rownnz = idx(data.efc_J_rownnz[row]);
            let rowadr = idx(data.efc_J_rowadr[row]);
            let colind = &data.efc_J_colind[rowadr..rowadr + rownnz];
            while j < rownnz {
                let tree_j = model.dof_treeid[idx(colind[j])];
                if tree_j != self.tree_prev {
                    tree_next = tree_j;
                    break;
                }
                j += 1;
            }
        } else {
            let nv = mjsize_usize(model.nv);
            let j_row = &data.efc_J[nv * row..nv * (row + 1)];
            while j < nv {
                if j_row[j] != 0.0 {
                    let tree_j = model.dof_treeid[j];
                    if tree_j != self.tree_prev {
                        tree_next = tree_j;
                        break;
                    }
                    let t_u = idx(tree_j);
                    j = idx(model.tree_dofadr[t_u] + model.tree_dofnum[t_u]);
                    continue;
                }
                j += 1;
            }
        }

        self.jac_idx = Some(j);
        if tree_next != -2 {
            self.tree_prev = tree_next;
        }

        tree_next
    }
}

#[inline]
fn is_flex_equality(model: &MjModel, efc_type: i32, efc_id: i32) -> bool {
    if efc_type != (ConstraintType::Equality as i32) || efc_id < 0 {
        return false;
    }
    let eq = model.eq_type[idx(efc_id)];
    eq == (EqualityType::Flex as i32) || eq == (EqualityType::FlexStrain as i32)
}

#[inline]
fn flex_bodies(model: &MjModel, f: usize) -> &[i32] {
    if model.flex_interp[f] != 0 {
        let adr = idx(model.flex_nodeadr[f]);
        let num = idx(model.flex_nodenum[f]);
        if adr + num <= model.flex_nodebodyid.len() {
            &model.flex_nodebodyid[adr..adr + num]
        } else {
            &[]
        }
    } else {
        let adr = idx(model.flex_vertadr[f]);
        let num = idx(model.flex_vertnum[f]);
        if adr + num <= model.flex_vertbodyid.len() {
            &model.flex_vertbodyid[adr..adr + num]
        } else {
            &[]
        }
    }
}

#[inline]
fn activate_or_merge_tree(parent: &mut [i32], tree1: &mut i32, tree2: i32) {
    if tree2 < 0 || tree2 == *tree1 {
        return;
    }
    if *tree1 < 0 {
        *tree1 = tree2;
        let u2 = idx(tree2);
        if parent[u2] == -1 {
            parent[u2] = tree2;
        }
    } else {
        dsu_merge(parent, *tree1, tree2);
    }
}

#[inline]
fn merge_awake_tree(data: &MjData, parent: &mut [i32], tree1: &mut i32, tree2: i32) {
    if tree2 < 0 || tree2 == *tree1 || data.tree_awake[idx(tree2)] == 0 {
        return;
    }
    if *tree1 < 0 {
        *tree1 = tree2;
    } else {
        dsu_merge(parent, *tree1, tree2);
    }
}

fn flex_single_tree(model: &MjModel, f: usize) -> i32 {
    if rod_has_twist(model, f) {
        return -2;
    }
    let bodies = flex_bodies(model, f);
    if bodies.is_empty() {
        return -1;
    }
    let tree = model.body_treeid[idx(bodies[0])];
    for &b in &bodies[1..] {
        if model.body_treeid[idx(b)] != tree {
            return -2;
        }
    }
    tree
}

#[inline]
fn contact_side_tree(model: &MjModel, con: &MjContact, flex_tree: &[i32], side: usize) -> i32 {
    if con.geom[side] >= 0 {
        model.body_treeid[idx(model.geom_bodyid[idx(con.geom[side])])]
    } else {
        flex_tree[idx(con.flex[side])]
    }
}

fn union_contact_trees(
    model: &MjModel,
    data: &MjData,
    parent: &mut [i32],
    con: &MjContact,
    flex_tree: &[i32],
    efc_row: Option<usize>,
) -> i32 {
    let t0 = contact_side_tree(model, con, flex_tree, 0);
    let t1 = contact_side_tree(model, con, flex_tree, 1);
    if t0 >= -1 && t1 >= -1 {
        if t0 >= 0 || t1 >= 0 {
            dsu_merge(parent, t0, t1);
        }
        return if t0 >= 0 { t0 } else { t1 };
    }

    if let Some(row) = efc_row
        && is_sparse(model)
    {
        let rownnz = idx(data.efc_J_rownnz[row]);
        let rowadr = idx(data.efc_J_rowadr[row]);
        let colind = &data.efc_J_colind[rowadr..rowadr + rownnz];
        let mut tree1 = -1_i32;
        let mut prev = -1_i32;
        for &col in colind {
            let tree2 = model.dof_treeid[idx(col)];
            if tree2 == prev {
                continue;
            }
            prev = tree2;
            activate_or_merge_tree(parent, &mut tree1, tree2);
        }
        return tree1;
    }

    let mut body = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
    let mut nb = contact_body_weight(model, data, con, 0, &mut body, None);
    nb += contact_body_weight(model, data, con, 1, &mut body[nb..], None);

    let mut tree1 = -1_i32;
    for &b in &body[..nb] {
        activate_or_merge_tree(parent, &mut tree1, model.body_treeid[idx(b)]);
    }
    tree1
}

fn union_tendon_trees(model: &MjModel, data: &MjData, parent: &mut [i32], tendon_id: usize) {
    let start = idx(model.ten_J_rowadr[tendon_id]);
    let end = start + idx(model.ten_J_rownnz[tendon_id]);
    let mut tree1 = -1_i32;
    for j in start..end {
        let tree2 = model.dof_treeid[idx(model.ten_J_colind[j])];
        if data.tree_awake[idx(tree2)] == 0 {
            continue;
        }
        if tree1 < 0 {
            tree1 = tree2;
        } else if tree1 != tree2 {
            dsu_merge(parent, tree1, tree2);
        }
    }
}

fn union_constraint_trees(
    model: &MjModel,
    data: &MjData,
    parent: &mut [i32],
    efc_tree: &mut [i32],
    flex_tree: &[i32],
) -> Result<(), ()> {
    let nefc = idx(data.nefc);
    let mut prev_type = -1_i32;
    let mut prev_id = -1_i32;

    let mut i = 0_usize;
    while i < nefc {
        let cur_type = data.efc_type[i];
        let cur_id = data.efc_id[i];
        if i > 0
            && prev_type == cur_type
            && prev_id == cur_id
            && !is_flex_equality(model, prev_type, prev_id)
        {
            efc_tree[i] = efc_tree[i - 1];
            i += 1;
            continue;
        }
        prev_type = cur_type;
        prev_id = cur_id;

        if cur_type == (ConstraintType::ContactFrictionless as i32)
            || cur_type == (ConstraintType::ContactPyramidal as i32)
            || cur_type == (ConstraintType::ContactElliptic as i32)
        {
            let con = &data.contact[idx(cur_id)];
            let tree = union_contact_trees(model, data, parent, con, flex_tree, Some(i));
            if tree < 0 {
                return Err(());
            }
            efc_tree[i] = tree;
            while i + 1 < nefc && data.efc_id[i + 1] == cur_id && data.efc_type[i + 1] == cur_type {
                i += 1;
                efc_tree[i] = tree;
            }
            i += 1;
            continue;
        }

        let mut iter = TreeIter::init(model, data, i).ok_or(())?;
        let mut tree1 = iter.next(model, data, i);
        if tree1 == -2 {
            return Err(());
        }
        let mut tree2 = iter.next(model, data, i);
        efc_tree[i] = if tree1 >= 0 { tree1 } else { tree2 };
        if efc_tree[i] < 0 {
            return Err(());
        }

        if tree2 == -2 {
            let u1 = idx(tree1);
            if parent[u1] == -1 {
                parent[u1] = tree1;
            }
        } else {
            while tree2 != -2 {
                dsu_merge(parent, tree1, tree2);
                tree1 = tree2;
                tree2 = iter.next(model, data, i);
            }
        }
        i += 1;
    }

    if model.ntree < 2 {
        return Ok(());
    }

    // Multi-tree flex effective-metric couplings (awake trees only).
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if !eff_flex_possible(model, f) {
            continue;
        }

        let bodies = flex_bodies(model, f);
        let mut tree1 = -1_i32;
        for &b in bodies {
            merge_awake_tree(data, parent, &mut tree1, model.body_treeid[idx(b)]);
        }
        if rod_has_twist(model, f)
            && let Ok(badr) = usize::try_from(model.flex_bendingadr[f])
        {
            let nedge = real_to_usize(model.flex_bending[badr]) + 1;
            for e in 0..nedge {
                if let Some(jnt) = rod_chain_twist_jnt(model, f, e) {
                    merge_awake_tree(
                        data,
                        parent,
                        &mut tree1,
                        model.body_treeid[idx(model.jnt_bodyid[jnt])],
                    );
                }
            }
        }
    }

    // Passive flex contacts (`exclude == 4`) under effective metric.
    if nflex > 0 && is_metric(model) {
        let ncon = idx(data.ncon);
        for c in 0..ncon {
            let con = &data.contact[c];
            if con.exclude != 4 {
                continue;
            }
            let t0 = contact_side_tree(model, con, flex_tree, 0);
            let t1 = contact_side_tree(model, con, flex_tree, 1);
            if t0 >= -1 && t1 >= -1 {
                if t0 >= 0
                    && t1 >= 0
                    && t0 != t1
                    && data.tree_awake[idx(t0)] != 0
                    && data.tree_awake[idx(t1)] != 0
                {
                    dsu_merge(parent, t0, t1);
                }
                continue;
            }

            let mut body = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
            let mut nb = contact_body_weight(model, data, con, 0, &mut body, None);
            nb += contact_body_weight(model, data, con, 1, &mut body[nb..], None);

            let mut tree1 = -1_i32;
            for &b in &body[..nb] {
                merge_awake_tree(data, parent, &mut tree1, model.body_treeid[idx(b)]);
            }
        }
    }

    // Tendon and actuator discrete metric couplings.
    if eff_couplings(model) {
        let ntendon = mjsize_usize(model.ntendon);
        for t in 0..ntendon {
            if model.tendon_treenum[t] < 2 || !eff_tendon_possible(model, t) {
                continue;
            }
            union_tendon_trees(model, data, parent, t);
        }

        let nactuator = mjsize_usize(model.nactuator);
        for a in 0..nactuator {
            if !eff_actuator_possible(model, a) {
                continue;
            }
            let mut tree1 = -1_i32;
            let mut tree2 = -1_i32;
            let tid = model.actuator_trnid[2 * a];
            let tid2 = model.actuator_trnid[2 * a + 1];
            match TrnType::try_from(model.actuator_trntype[a]) {
                Ok(TrnType::Tendon) => {
                    if tid >= 0 {
                        union_tendon_trees(model, data, parent, idx(tid));
                    }
                }
                Ok(TrnType::Site | TrnType::SliderCrank) => {
                    if tid >= 0 {
                        tree1 = model.body_treeid[idx(model.site_bodyid[idx(tid)])];
                    }
                    if tid2 >= 0 {
                        tree2 = model.body_treeid[idx(model.site_bodyid[idx(tid2)])];
                    }
                }
                Ok(TrnType::So3) if tid >= 0 && tid2 >= 0 => {
                    tree1 = model.body_treeid[idx(model.site_bodyid[idx(tid)])];
                    tree2 = model.body_treeid[idx(model.site_bodyid[idx(tid2)])];
                }
                _ => {}
            }
            if tree1 >= 0
                && tree2 >= 0
                && tree1 != tree2
                && data.tree_awake[idx(tree1)] != 0
                && data.tree_awake[idx(tree2)] != 0
            {
                dsu_merge(parent, tree1, tree2);
            }
        }
    }

    Ok(())
}

// -------------------------- Main entry point --------------------------

/// Reusable per-`MjData` scratch buffers for constraint island discovery (`SLOT_ISLAND`).
#[derive(Default)]
struct IslandScratch {
    efc_tree: Vec<i32>,
    parent: Vec<i32>,
    flex_tree: Vec<i32>,
    tree_island: Vec<i32>,
    tree_cursor: Vec<usize>,
    dof_cursor: Vec<usize>,
    efc_cursor: Vec<usize>,
}

/// Discover constraint islands and populate tree/DoF/constraint island counts, offsets, maps, and
/// island-ordered `iefc_*` arrays (`mj_island`).
pub fn island(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let nefc = idx(data.nefc);
    let ntree = mjsize_usize(model.ntree);

    if model_disabled(model, DisableFlags::ISLAND)
        || (nefc == 0
            && !(model_enabled(model, EnableFlags::SLEEP)
                && is_metric(model)
                && eff_flex_any(model)))
    {
        data.nisland = 0;
        data.nidof = 0;
        return;
    }

    with_slot::<IslandScratch, _>(data, SLOT_ISLAND, |data, scratch| {
        reuse_zero(&mut scratch.efc_tree, nefc);
        reuse_fill(&mut scratch.parent, ntree, -1);
        let nflex = mjsize_usize(model.nflex);
        if nflex > 0 && data.ncon > 0 {
            reuse_zero(&mut scratch.flex_tree, nflex);
            for f in 0..nflex {
                scratch.flex_tree[f] = flex_single_tree(model, f);
            }
        } else {
            scratch.flex_tree.clear();
        }

        if union_constraint_trees(
            model,
            data,
            &mut scratch.parent,
            &mut scratch.efc_tree,
            &scratch.flex_tree,
        )
        .is_err()
        {
            data.nisland = 0;
            data.nidof = 0;
            return;
        }

        reuse_fill(&mut scratch.tree_island, ntree, -1);
        let mut nidof = 0_usize;
        let nisland = dsu_assign(
            &mut scratch.tree_island,
            &mut scratch.parent,
            &model.tree_dofnum,
            ntree,
            &mut nidof,
        );

        if nisland == 0 {
            data.nisland = 0;
            data.nidof = 0;
            return;
        }

        data.nisland = to_i32(nisland);
        data.nidof = to_i32(nidof);

        if !arena_alloc_island(model, data) {
            return;
        }

        // -------------------- Trees & degrees of freedom --------------------
        if nisland == 1 && nidof == nv {
            data.tree_island.fill(0);
            data.island_ntree[0] = to_i32(ntree);
            data.island_itreeadr[0] = 0;
            for i in 0..ntree {
                data.map_itree2tree[i] = to_i32(i);
            }

            data.dof_island.fill(0);
            data.island_nv[0] = to_i32(nv);
            data.island_idofadr[0] = 0;
            data.island_dofadr[0] = 0;
            for i in 0..nv {
                let idx_i32 = to_i32(i);
                data.map_dof2idof[i] = idx_i32;
                data.map_idof2dof[i] = idx_i32;
            }
        } else {
            data.tree_island.copy_from_slice(&scratch.tree_island);

            data.island_ntree.fill(0);
            data.island_nv.fill(0);
            for i in 0..ntree {
                let isl = scratch.tree_island[i];
                if isl >= 0 {
                    let isl_u = idx(isl);
                    data.island_ntree[isl_u] += 1;
                    data.island_nv[isl_u] += model.tree_dofnum[i];
                }
            }

            data.island_itreeadr[0] = 0;
            data.island_idofadr[0] = 0;
            for i in 1..nisland {
                data.island_itreeadr[i] = data.island_itreeadr[i - 1] + data.island_ntree[i - 1];
                data.island_idofadr[i] = data.island_idofadr[i - 1] + data.island_nv[i - 1];
            }
            let last_tree = data.island_itreeadr[nisland - 1] + data.island_ntree[nisland - 1];

            reuse_zero(&mut scratch.tree_cursor, nisland + 1);
            reuse_zero(&mut scratch.dof_cursor, nisland + 1);
            for i in 0..nisland {
                scratch.tree_cursor[i] = idx(data.island_itreeadr[i]);
                scratch.dof_cursor[i] = idx(data.island_idofadr[i]);
            }
            scratch.tree_cursor[nisland] = idx(last_tree);
            scratch.dof_cursor[nisland] = nidof;

            for t in 0..ntree {
                let isl = scratch.tree_island[t];
                let slot = if isl >= 0 { idx(isl) } else { nisland };
                data.map_itree2tree[scratch.tree_cursor[slot]] = to_i32(t);
                scratch.tree_cursor[slot] += 1;

                let adr = idx(model.tree_dofadr[t]);
                let num = idx(model.tree_dofnum[t]);
                let idof0 = scratch.dof_cursor[slot];
                scratch.dof_cursor[slot] = idof0 + num;
                for k in 0..num {
                    data.dof_island[adr + k] = isl;
                    data.map_dof2idof[adr + k] = to_i32(idof0 + k);
                    data.map_idof2dof[idof0 + k] = to_i32(adr + k);
                }
            }

            debug_assert_eq!(scratch.tree_cursor[nisland], ntree);
            debug_assert_eq!(scratch.dof_cursor[nisland], nv);

            for i in 0..nisland {
                data.island_dofadr[i] = data.map_idof2dof[idx(data.island_idofadr[i])];
            }
        }

        // -------------------- Constraints --------------------
        if nisland == 1 {
            data.efc_island.fill(0);
            data.island_ne[0] = data.ne;
            data.island_nf[0] = data.nf;
            data.island_nefc[0] = to_i32(nefc);
            data.island_iefcadr[0] = 0;

            for c in 0..nefc {
                let c_i32 = to_i32(c);
                data.map_efc2iefc[c] = c_i32;
                data.map_iefc2efc[c] = c_i32;
            }

            // Sync separate `iefc_*` vectors that C aliases to `efc_*` when `nisland == 1`.
            let nf = idx(data.nf);
            data.iefc_type.copy_from_slice(&data.efc_type[..nefc]);
            data.iefc_id.copy_from_slice(&data.efc_id[..nefc]);
            if nf > 0 && data.efc_frictionloss.len() >= nefc {
                data.iefc_frictionloss
                    .copy_from_slice(&data.efc_frictionloss[..nefc]);
            } else {
                data.iefc_frictionloss.fill(0.0);
            }
            if !is_metric(model) {
                if data.efc_D.len() >= nefc {
                    data.iefc_D.copy_from_slice(&data.efc_D[..nefc]);
                }
                if data.efc_R.len() >= nefc {
                    data.iefc_R.copy_from_slice(&data.efc_R[..nefc]);
                }
            }
            if data.efc_aref.len() >= nefc {
                data.iefc_aref.copy_from_slice(&data.efc_aref[..nefc]);
            }
            if data.efc_force.len() >= nefc {
                data.iefc_force.copy_from_slice(&data.efc_force[..nefc]);
            }
        } else {
            let ne = idx(data.ne);
            let nf = idx(data.nf);
            data.island_ne.fill(0);
            data.island_nf.fill(0);
            data.island_nefc.fill(0);

            for i in 0..ne {
                let isl = scratch.tree_island[idx(scratch.efc_tree[i])];
                data.efc_island[i] = isl;
                let isl_u = idx(isl);
                data.island_ne[isl_u] += 1;
                data.island_nefc[isl_u] += 1;
            }
            for i in ne..ne + nf {
                let isl = scratch.tree_island[idx(scratch.efc_tree[i])];
                data.efc_island[i] = isl;
                let isl_u = idx(isl);
                data.island_nf[isl_u] += 1;
                data.island_nefc[isl_u] += 1;
            }
            for i in ne + nf..nefc {
                let isl = scratch.tree_island[idx(scratch.efc_tree[i])];
                data.efc_island[i] = isl;
                let isl_u = idx(isl);
                data.island_nefc[isl_u] += 1;
            }

            data.island_iefcadr[0] = 0;
            for i in 1..nisland {
                data.island_iefcadr[i] = data.island_iefcadr[i - 1] + data.island_nefc[i - 1];
            }

            reuse_zero(&mut scratch.efc_cursor, nisland);
            for i in 0..nisland {
                scratch.efc_cursor[i] = idx(data.island_iefcadr[i]);
            }
            for c in 0..nefc {
                let isl_u = idx(data.efc_island[c]);
                let ic = scratch.efc_cursor[isl_u];
                scratch.efc_cursor[isl_u] += 1;
                data.map_efc2iefc[c] = to_i32(ic);
                data.map_iefc2efc[ic] = to_i32(c);
            }

            for ic in 0..nefc {
                let c = idx(data.map_iefc2efc[ic]);
                data.iefc_type[ic] = data.efc_type[c];
                data.iefc_id[ic] = data.efc_id[c];
            }

            if nf > 0 {
                for ic in 0..nefc {
                    let c = idx(data.map_iefc2efc[ic]);
                    data.iefc_frictionloss[ic] = data.efc_frictionloss[c];
                }
            } else {
                data.iefc_frictionloss.fill(0.0);
            }

            if !is_metric(model) {
                for ic in 0..nefc {
                    let c = idx(data.map_iefc2efc[ic]);
                    data.iefc_D[ic] = data.efc_D[c];
                    data.iefc_R[ic] = data.efc_R[c];
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use mujoco_types::{ConstraintType, JointType, MjModel, MjModelSizes, Real, WarningType};

    use super::*;

    fn make_three_tree_model(narena: i64) -> MjModel {
        let sizes = MjModelSizes {
            nq: 3,
            nv: 3,
            nbody: 4,
            njnt: 3,
            ntree: 3,
            narena,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("three-tree test model");
        model.body_treeid[0] = -1;
        for t in 0..3 {
            let b = t + 1;
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let ti = t as i32;
            model.body_parentid[b] = 0;
            model.body_rootid[b] = ti + 1;
            model.body_weldid[b] = ti + 1;
            model.body_jntadr[b] = ti;
            model.body_jntnum[b] = 1;
            model.body_dofadr[b] = ti;
            model.body_dofnum[b] = 1;
            model.body_treeid[b] = ti;

            model.jnt_type[t] = JointType::Slide as i32;
            model.jnt_qposadr[t] = ti;
            model.jnt_dofadr[t] = ti;
            model.jnt_bodyid[t] = ti + 1;

            model.dof_bodyid[t] = ti + 1;
            model.dof_jntid[t] = ti;
            model.dof_parentid[t] = -1;
            model.dof_treeid[t] = ti;

            model.tree_bodyadr[t] = ti + 1;
            model.tree_bodynum[t] = 1;
            model.tree_dofadr[t] = ti;
            model.tree_dofnum[t] = 1;
        }
        model
    }

    #[test]
    fn dsu_and_flood_fill_discover_deterministic_islands() {
        let mut parent = [-1_i32; 5];
        dsu_merge(&mut parent, 3, 1);
        dsu_merge(&mut parent, -1, 2); // singleton activation via static side
        dsu_merge(&mut parent, 4, 3);
        assert_eq!(dsu_root(&mut parent, 4), 1);

        let dofnum = [2_i32, 3, 1, 4, 5];
        let mut isl = [0_i32; 5];
        let mut nidof = 0_usize;
        let nisland = dsu_assign(&mut isl, &mut parent, &dofnum, 5, &mut nidof);
        assert_eq!(nisland, 2);
        assert_eq!(isl, [-1, 0, 1, 0, 0]);
        assert_eq!(nidof, 3 + 1 + 4 + 5);

        // Sparse symmetric graph: {0, 2} connected, {1} isolated, {3, 3} self-edge.
        let rownnz = [1_i32, 0, 1, 1];
        let rowadr = [0_i32, 1, 1, 2];
        let colind = [2_i32, 0, 3];
        let mut graph_isl = [0_i32; 4];
        let mut stack = [0_i32; 4];
        let n_comp = flood_fill(&mut graph_isl, 4, &rownnz, &rowadr, &colind, &mut stack);
        assert_eq!(n_comp, 2);
        assert_eq!(graph_isl, [0, -1, 0, 1]);
    }

    #[test]
    fn single_island_syncs_distinct_vecs_while_matching_c_arena_aliasing() {
        let model = make_three_tree_model(4096);
        let mut data = MjData::new(&model);

        // Single constraint coupling all 3 trees -> `nisland == 1` and `nidof == nv == 3`.
        data.ne = 0;
        data.nf = 1;
        data.nefc = 1;
        data.efc_type = vec![ConstraintType::FrictionTendon as i32];
        data.efc_id = vec![0];
        data.efc_J = vec![1.0 as Real, -1.0, 0.5];
        data.efc_frictionloss = vec![2.5];
        data.efc_D = vec![10.0];
        data.efc_R = vec![0.1];
        data.efc_aref = vec![-0.25];
        data.efc_force = vec![1.25];

        let parena_before = data.arena.parena();
        island(&model, &mut data);
        let bytes_used = data.arena.parena() - parena_before;

        assert_eq!(data.nisland, 1);
        assert_eq!(data.nidof, 3);
        assert_eq!(data.map_dof2idof, vec![0, 1, 2]);
        assert_eq!(data.map_idof2dof, vec![0, 1, 2]);
        assert_eq!(data.map_efc2iefc, vec![0]);
        assert_eq!(data.map_iefc2efc, vec![0]);
        assert_eq!(data.iefc_type, vec![ConstraintType::FrictionTendon as i32]);
        assert_eq!(data.iefc_id, vec![0]);
        assert_eq!(data.iefc_frictionloss, vec![2.5]);
        assert_eq!(data.iefc_D, vec![10.0]);
        assert_eq!(data.iefc_R, vec![0.1]);
        assert_eq!(data.iefc_aref, vec![-0.25]);
        assert_eq!(data.iefc_force, vec![1.25]);
        assert_eq!(data.iefc_state, vec![0]);

        // Verify `map_idof2dof` and the 8 `IS_SINGLE_EFC_ALIAS` arrays were NOT allocated on
        // `data.arena` when `nisland == 1 && nidof == nv && nefc > 0`.
        let full_unaliased_min =
            (2 * 3 + 7 + 3 * 3 + 7) * size_of::<i32>() + (4 * 3 + 5) * size_of::<Real>();
        assert!(bytes_used < full_unaliased_min);
    }

    #[test]
    fn multi_island_gathers_constraints_and_unconstrained_tail_dofs() {
        let model = make_three_tree_model(4096);
        let mut data = MjData::new(&model);

        // Row 0 on tree 2 (limit), Row 1 on tree 0 (friction); tree 1 unconstrained.
        data.ne = 0;
        data.nf = 1;
        data.nl = 1;
        data.nefc = 2;
        data.efc_type = vec![
            ConstraintType::FrictionDof as i32,
            ConstraintType::LimitJoint as i32,
        ];
        data.efc_id = vec![2, 0];
        data.efc_J = vec![0.0 as Real, 0.0, 1.0, 1.0, 0.0, 0.0];
        data.efc_frictionloss = vec![1.5, 0.0];
        data.efc_D = vec![4.0, 8.0];
        data.efc_R = vec![0.25, 0.125];

        island(&model, &mut data);

        // Tree 0 gets island 0, tree 1 is unconstrained (-1), tree 2 gets island 1.
        assert_eq!(data.nisland, 2);
        assert_eq!(data.nidof, 2);
        assert_eq!(data.tree_island, vec![0, -1, 1]);
        assert_eq!(data.map_idof2dof, vec![0, 2, 1]);
        // Constraint 1 (on tree 0 -> island 0) precedes Constraint 0 (on tree 2 -> island 1).
        assert_eq!(data.map_iefc2efc, vec![1, 0]);
        assert_eq!(data.map_efc2iefc, vec![1, 0]);
        assert_eq!(data.iefc_D, vec![8.0, 4.0]);
        assert_eq!(data.iefc_R, vec![0.125, 0.25]);
        assert_eq!(data.iefc_frictionloss, vec![0.0, 1.5]);
    }

    #[test]
    fn island_arena_exhaustion_raises_cnstr_full_and_clears_efc() {
        let model = make_three_tree_model(16); // Too small for island arena buffers.
        let mut data = MjData::new(&model);
        data.nefc = 1;
        data.nl = 1;
        data.efc_type = vec![ConstraintType::LimitJoint as i32];
        data.efc_id = vec![0];
        data.efc_J = vec![1.0 as Real, 0.0, 0.0];
        data.efc_D = vec![1.0];
        data.efc_R = vec![1.0];

        island(&model, &mut data);

        assert_eq!(data.warning[WarningType::CnstrFull as usize].number, 1);
        assert_eq!(data.nefc, 0);
        assert_eq!(data.nisland, 0);
    }
}

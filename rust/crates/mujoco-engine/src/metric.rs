// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Implicit effective metric `Mtilde = M + (h^2 + h * d) * K` for MuJoCo 4.1.1's discrete
//! integrator (`src/engine/engine_metric.h` and `src/engine/engine_metric.c` port).
//!
//! Assembles per-step diagonal joint/tendon/actuator stiffness and damping, drag-only fluid blocks,
//! rank-1 tendon/actuator/passive-contact/`1D` `DER` rod torsion couplings, aggregated
//! lower-triangular passive-contact `CSR` (`efm_conK`), `3x3`-blocked reverse-order sparse
//! Cholesky factors (`efm_L`), folded `CG` block preconditioners, and split-preconditioned
//! Eisenstat `SGS` / `PCG` / Newton Cholesky metric solvers in 100% safe Rust.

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

use core::cmp::Ordering;
use core::mem::{align_of, size_of};

use mujoco_types::{
    Arena, DisableFlags, EnableFlags, JointType, MJ_MINVAL, MJ_NFLUID, MJ_NPOLY, MjContact, MjData,
    MjModel, MjSize, ObjType, Real, SleepState, SolverType, StackMark, WarningType, f64_to_real,
    usize_to_real,
};

use crate::constraint::contact_jacobian_bodies;
use crate::core_util::{
    MJ_MAX_FLEX_INTERP_W, MJ_ROD_HINGE_SIZE, MJ_SHELL_BEND_SIZE, actuator_damping,
    contact_body_weight, eff_actuator_possible, eff_couplings, eff_flex_any,
    eff_flex_contact_possible, eff_flex_damping, eff_tendon_possible, eff_use_qh, flex_body_simple,
    flex_cage_edge_num, flex_cage_elem_num, flex_simple, is_sparse, is_zero, jac_dif_pair,
    model_disabled, model_enabled, rod_chain_twist_dof, rod_chain_twist_jnt, rod_has_twist,
    tendon_cable, warning, x_poly_force,
};
use crate::derivative::{
    actuator_deriv_skip, actuator_len_deriv, actuator_vel_deriv, ellipsoid_fluid, flex_bend_mul,
    flex_bend_mul_range, flex_contact_friction, flex_contact_residual, flex_contact_scale,
    flex_contact_slack, flex_contact_stiffness, flex_interp_assemblable, flex_interp_cache_krot,
    flex_interp_mul, flex_interp_mul_bytes, flex_interp_mul_range, flex_interp_processed,
    flex_passive_contact_any, flex_stiff_active, flex_stiff_active_gen, flex_stiff_any,
    flex_stiff_assemble_gen, flex_stiff_assemble_gen_arena, flex_stiff_assemble_gen_stack,
    flex_stretch_mul, flex_stretch_mul_range, inertia_box_fluid,
};
use crate::flex_util::{
    FlexCageTopoScratch, flex_cage_edge_len0, flex_cage_topo_model_into, rod_hinge_vert,
    shell_bend_patch,
};
use crate::math::{
    add_to, add_to_scl, copy, dot, mju_max, mju_min, mul_mat_mat, norm3, normalize4, scl,
    scl_in_place, sub3, zero,
};
use crate::scratch::{SLOT_METRIC, reuse_cap, reuse_fill, reuse_zero, with_slot};
use crate::sleep::sleep_state_or_awake;
use crate::solve::{chol_factor, chol_solve, chol_solve_sparse, factor_i, solve_ld};
use crate::sparse::{
    add_to_sym_sparse, dot_sparse, insertion_sort_int, mul_sym_vec_sparse, sort_sparse_row,
    transpose_sparse,
};
use crate::spatial::sub_quat;

// ------------------------------ Index, IEEE-754 & slice helpers ------------------------------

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
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn real_to_i32(x: Real) -> i32 {
    x as i32
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn real_to_usize(x: Real) -> usize {
    if x > 0.0 { x as usize } else { 0 }
}

/// Exact IEEE-754 equivalent to `!(val >= min)` (true when `val < min` or `NaN`).
#[inline]
fn below_or_nan(val: Real, min: Real) -> bool {
    !matches!(
        val.partial_cmp(&min),
        Some(Ordering::Greater | Ordering::Equal)
    )
}

#[inline]
const fn slice3(s: &[Real], base: usize) -> [Real; 3] {
    [s[base], s[base + 1], s[base + 2]]
}

#[inline]
const fn slice4(s: &[Real], base: usize) -> [Real; 4] {
    [s[base], s[base + 1], s[base + 2], s[base + 3]]
}

#[inline]
fn arena_info(narena: MjSize) -> i32 {
    i32::try_from(narena).unwrap_or(i32::MAX)
}

// ------------------------------ Arena & C stack byte accounting ------------------------------

/// Equivalent of `mj_stackBytes(bytes, align)` in `engine_memory.c` (with `mjREDZONE = 0`).
#[inline]
const fn c_stack_bytes(bytes: usize, align: usize) -> usize {
    if bytes == 0 { 0 } else { bytes + align - 1 }
}

/// Equivalent of `mj_stackFrameBytes()` in `engine_memory.c` (`sizeof(mjStackFrame) = 3 * usize`).
#[inline]
const fn c_stack_frame_bytes() -> usize {
    c_stack_bytes(3 * size_of::<usize>(), align_of::<usize>())
}

/// Stack bytes for `n` `i32` slots (minimum `1`, matching `effIntBytes`).
#[inline]
const fn eff_int_bytes(n: usize) -> usize {
    let cnt = if n > 0 { n } else { 1 };
    c_stack_bytes(size_of::<i32>() * cnt, align_of::<i32>())
}

/// Stack bytes for `n` `Real` slots (`effNumBytes`).
#[inline]
const fn eff_num_bytes(n: usize) -> usize {
    c_stack_bytes(size_of::<Real>() * n, align_of::<Real>())
}

/// Stack bytes for `n` `u64` bitset words (minimum `1`, matching `effBitBytes`).
#[inline]
const fn eff_bit_bytes(n: usize) -> usize {
    let cnt = if n > 0 { n } else { 1 };
    c_stack_bytes(size_of::<u64>() * cnt, align_of::<u64>())
}

/// Allocate `n` elements of `T` on the persistent upward arena (`EFMALLOC`), resizing and zeroing `dst`.
fn efm_alloc<T: Default + Clone>(arena: &mut Arena, dst: &mut Vec<T>, n: usize) {
    arena
        .alloc_arena(size_of::<T>() * n, align_of::<T>())
        .expect("arena overflow in implicit effective metric");
    dst.clear();
    dst.resize(n, T::default());
}

/// Mark a downward scratch stack frame on `arena`, accounting for `mjStackFrame` overhead when room permits.
#[inline]
fn stack_mark(arena: &mut Arena) -> StackMark {
    let mark = arena.mark_stack();
    let _ = arena.alloc_stack(3 * size_of::<usize>(), align_of::<usize>());
    mark
}

/// Account for `count` elements of `T` on the downward scratch stack when `count > 0`.
#[inline]
fn stack_account<T>(arena: &mut Arena, count: usize) {
    if count > 0 {
        let _ = arena.alloc_stack(size_of::<T>() * count, align_of::<T>());
    }
}

/// Pop a downward scratch stack frame back to `mark`.
#[inline]
fn stack_free(arena: &mut Arena, mark: StackMark) {
    arena
        .free_stack(mark)
        .expect("mismatched stack mark in implicit effective metric");
}

// ------------------------------ Lossless packed `i32`-in-`Vec<Real>` helpers ------------------------------

/// Leading `Real` status-word slot count in `data.efm_L` and `data.efm_conK` (`EFF_HDR`).
const EFF_HDR: usize = 1;

/// Number of `Real` slots required to pack `ints` `i32` values (`(sizeof(int)*ints + sizeof(Real) - 1) / sizeof(Real)`).
#[inline]
const fn packed_num_slots(ints: usize) -> usize {
    (size_of::<i32>() * ints).div_ceil(size_of::<Real>())
}

/// Read the `i32` at 0-based integer index `int_idx` from the packed region `buf[EFF_HDR..]`.
#[cfg(not(feature = "single-precision"))]
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
const fn packed_read_i32(buf: &[Real], int_idx: usize) -> i32 {
    let slot = EFF_HDR + (int_idx >> 1);
    let bits = buf[slot].to_bits();
    if (int_idx & 1) == 0 {
        (bits & 0xFFFF_FFFF) as u32 as i32
    } else {
        (bits >> 32) as u32 as i32
    }
}

/// Read the `i32` at 0-based integer index `int_idx` from the packed region `buf[EFF_HDR..]`.
#[cfg(feature = "single-precision")]
#[inline]
#[allow(clippy::cast_possible_wrap)]
const fn packed_read_i32(buf: &[Real], int_idx: usize) -> i32 {
    buf[EFF_HDR + int_idx].to_bits() as i32
}

/// Write `val` at 0-based integer index `int_idx` into the packed region `buf[EFF_HDR..]`.
#[cfg(not(feature = "single-precision"))]
#[inline]
#[allow(clippy::cast_sign_loss)]
fn packed_write_i32(buf: &mut [Real], int_idx: usize, val: i32) {
    let slot = EFF_HDR + (int_idx >> 1);
    let old = buf[slot].to_bits();
    let v = u64::from(val as u32);
    let new_bits = if (int_idx & 1) == 0 {
        (old & 0xFFFF_FFFF_0000_0000) | v
    } else {
        (old & 0x0000_0000_FFFF_FFFF) | (v << 32)
    };
    buf[slot] = f64::from_bits(new_bits);
}

/// Write `val` at 0-based integer index `int_idx` into the packed region `buf[EFF_HDR..]`.
#[cfg(feature = "single-precision")]
#[inline]
#[allow(clippy::cast_sign_loss)]
fn packed_write_i32(buf: &mut [Real], int_idx: usize, val: i32) {
    buf[EFF_HDR + int_idx] = f32::from_bits(val as u32);
}

/// Copy `src` (`i32` slice) into `buf[EFF_HDR..]` starting at 0-based integer index `base_idx`.
#[inline]
fn packed_write_slice(buf: &mut [Real], base_idx: usize, src: &[i32]) {
    for (k, &v) in src.iter().enumerate() {
        packed_write_i32(buf, base_idx + k, v);
    }
}

// ------------------------------ Reusable per-subsystem scratch buffers ------------------------------

#[derive(Default)]
struct ConKReserveScratch {
    b_adr: Vec<i32>,
    b_nrows: Vec<i32>,
    b_gid: Vec<i32>,
    grp_rep: Vec<i32>,
    grp_cnt: Vec<i32>,
    ht_grp: Vec<i32>,
    g_adr: Vec<i32>,
    g_con: Vec<i32>,
    gt_rownnz: Vec<i32>,
    gt_rowadr: Vec<i32>,
    gt_gid: Vec<i32>,
    rownnz: Vec<i32>,
    marker: Vec<i32>,
    rowadr: Vec<i32>,
    colind: Vec<i32>,
}

#[derive(Default)]
struct CholBuildScratch {
    cage_topo: FlexCageTopoScratch,
    cage_rest: Vec<Real>,
    pair_cur: Vec<i32>,
    kadr: Vec<i32>,
    knbr: Vec<i32>,
    eadr: Vec<i32>,
    enbr: Vec<i32>,
    cadr: Vec<i32>,
    cnbr: Vec<i32>,
    flex_flaps: Vec<bool>,
    apair: Vec<i32>,
    mark_arr: Vec<i32>,
    adr: Vec<i32>,
    cnt: Vec<i32>,
    amark: Vec<i32>,
    cpair: Vec<i32>,
    nbr: Vec<i32>,
    md_adj: Vec<u64>,
    md_nz_bits: Vec<u64>,
    md_scratch: Vec<i32>,
    rownnz: Vec<i32>,
    rowadr: Vec<i32>,
    colind: Vec<i32>,
    sym_scratch: Vec<i32>,
    l_rownnz: Vec<i32>,
    l_rowadr: Vec<i32>,
    bt_adr: Vec<i32>,
    l_colind: Vec<i32>,
    bt_row: Vec<i32>,
    bt_off: Vec<i32>,
}

#[derive(Default)]
struct CholReserveScratch {
    blk: Vec<i32>,
    perm: Vec<i32>,
    vmark: Vec<i32>,
    vlist: Vec<i32>,
}

#[derive(Default)]
struct CholFillScratch {
    dense_work: Vec<Real>,
    blk: Vec<i32>,
    slot: Vec<i32>,
    qmark: Vec<i32>,
    qlist: Vec<usize>,
    qpos: Vec<usize>,
}

#[derive(Default)]
struct TwistScratch {
    dofs: Vec<usize>,
    diag: Vec<Real>,
    off: Vec<Real>,
    z: Vec<Real>,
}

#[derive(Default)]
struct PrecScratch {
    chol: CholBuildScratch,
    chol_res: CholReserveScratch,
    chol_fill: CholFillScratch,
    chol_bc: Vec<Real>,
    chol_xc: Vec<Real>,
    twist: TwistScratch,
}

#[derive(Default)]
struct SetConstScratch {
    k_rownnz: Vec<i32>,
    k_rowadr: Vec<i32>,
    blk: Vec<i32>,
    dofid: Vec<i32>,
    k_colind: Vec<i32>,
    perm: Vec<i32>,
}

#[derive(Default)]
struct FoldTreeScratch {
    dof2blk: Vec<i32>,
    blk_loc0: Vec<usize>,
    blk_bn: Vec<usize>,
    blk_off: Vec<usize>,
    blk_g0: Vec<usize>,
}

#[derive(Default)]
struct SgsScratch {
    in_c: Vec<bool>,
    kdiag: Vec<usize>,
    u_dofs: Vec<usize>,
    rt: Vec<Real>,
    p: Vec<Real>,
    t: Vec<Real>,
    w: Vec<Real>,
    q: Vec<Real>,
    d_diag: Vec<Real>,
    inv_d: Vec<Real>,
    d_sub: Vec<Real>,
}

#[derive(Default)]
struct LowerScratch {
    r_rowadr: Vec<usize>,
    r_colind: Vec<usize>,
    rt_rownnz: Vec<usize>,
    rt_rowadr: Vec<usize>,
    rt_rowid: Vec<usize>,
    r_val: Vec<Real>,
    rt_sval: Vec<Real>,
    d1_diag: Vec<Real>,
    marker: Vec<i32>,
}

#[derive(Default)]
struct NewtonScratch {
    h_rownnz: Vec<i32>,
    h_rowadr: Vec<i32>,
    h_colind: Vec<i32>,
    h_val: Vec<Real>,
    l_dense: Vec<Real>,
    ht_rownnz: Vec<i32>,
    ht_rowadr: Vec<i32>,
    l_rownnz: Vec<i32>,
    l_rowadr: Vec<i32>,
    lt_rownnz: Vec<i32>,
    lt_rowadr: Vec<i32>,
    ht_colind: Vec<i32>,
    l_colind: Vec<i32>,
    lt_colind: Vec<i32>,
    lt_map: Vec<i32>,
    l_super: Vec<i32>,
    chol_scratch: Vec<i32>,
    l_val: Vec<Real>,
}

#[derive(Default)]
struct SolveScratch {
    r: Vec<Real>,
    z: Vec<Real>,
    p: Vec<Real>,
    ap: Vec<Real>,
}

#[derive(Default)]
struct ShiftScratch {
    dof_damp: Vec<Real>,
    fluid_buf: Vec<Real>,
}

#[derive(Default)]
struct IslandBuildScratch {
    cov_adr: Vec<i32>,
    cov_ind: Vec<i32>,
    flex_adr: Vec<i32>,
    flex_ind: Vec<i32>,
}

#[derive(Default)]
struct IslandMulScratch {
    gvec: Vec<Real>,
    gres: Vec<Real>,
    flex_list: Vec<usize>,
}

#[derive(Default)]
struct ContactBuildScratch {
    jacdif: Vec<Real>,
    jac1: Vec<Real>,
    jac2: Vec<Real>,
    jacn: Vec<Real>,
    chain: Vec<i32>,
    flex_scale: Vec<Real>,
    kcon: Vec<Real>,
    cache_adr: Vec<usize>,
    cache_nb: Vec<usize>,
    cache_bid: Vec<i32>,
    cache_bw: Vec<Real>,
}

#[derive(Default)]
struct MetricScratch {
    solve: SolveScratch,
    sgs: SgsScratch,
    newton: NewtonScratch,
    lower: LowerScratch,
    sym_scratch: Vec<i32>,
    con_k_btri: Vec<Real>,
    con_k_res: ConKReserveScratch,
    prec: PrecScratch,
    fold_tree: FoldTreeScratch,
    set_const: SetConstScratch,
    shift: ShiftScratch,
    island_build: IslandBuildScratch,
    island_mul: IslandMulScratch,
    contact_build: ContactBuildScratch,
    contact_passive_scale: Vec<Real>,
}

// ------------------------------ Private sparse ordering & reverse-Cholesky kernels ------------------------------

#[inline]
fn bucket_insert(
    v: usize,
    dg: usize,
    deg: &mut [i32],
    head: &mut [i32],
    prev: &mut [i32],
    next: &mut [i32],
    mindeg: &mut usize,
) {
    deg[v] = to_i32(dg);
    let h = head[dg];
    prev[v] = -1;
    next[v] = h;
    if h >= 0 {
        prev[idx(h)] = to_i32(v);
    }
    head[dg] = to_i32(v);
    if dg < *mindeg {
        *mindeg = dg;
    }
}

/// Degree-bucketed greedy minimum-degree ordering on undirected bitset graph `adj` (`nb x words`,
/// modified in place), writing reverse-Cholesky block permutation `bperm[v]` in `[0, nb)` (`mju_minDegree`).
fn min_degree(
    bperm: &mut [i32],
    adj: &mut [u64],
    nb: usize,
    deg_scratch: &mut [i32],
    nz_bits: &mut [u64],
) {
    if nb == 0 {
        return;
    }
    let words = nb.div_ceil(64);
    let (deg, rest) = deg_scratch.split_at_mut(nb);
    let (head, rest) = rest.split_at_mut(nb);
    let (next, rest) = rest.split_at_mut(nb);
    let (prev, rest) = rest.split_at_mut(nb);
    let (nbr, nz_w) = rest.split_at_mut(nb);

    head.fill(-1);

    let mut mindeg = nb;
    for k in (0..nb).rev() {
        let ak = &mut adj[k * words..(k + 1) * words];
        ak[k >> 6] &= !(1_u64 << (k & 63));
        let mut dg = 0_usize;
        for &w in ak.iter() {
            dg += w.count_ones() as usize;
        }
        bucket_insert(k, dg, deg, head, prev, next, &mut mindeg);
    }

    for step in 0..nb {
        while head[mindeg] < 0 {
            mindeg += 1;
        }
        let v = idx(head[mindeg]);
        let nxt = next[v];
        head[mindeg] = nxt;
        if nxt >= 0 {
            prev[idx(nxt)] = -1;
        }
        deg[v] = -1;

        let mut nw = 0_usize;
        let mut nnbr = 0_usize;
        for w in 0..words {
            let mut bits = adj[v * words + w];
            if bits != 0 {
                nz_w[nw] = to_i32(w);
                nz_bits[nw] = bits;
                nw += 1;
                while bits != 0 {
                    let u = (w << 6) + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    nbr[nnbr] = to_i32(u);
                    nnbr += 1;
                }
            }
        }

        bperm[v] = to_i32(nb - 1 - step);

        let vw = v >> 6;
        let vmask = !(1_u64 << (v & 63));
        for idx_n in 0..nnbr {
            let u = idx(nbr[idx_n]);
            let old_dg = idx(deg[u]);
            let p = prev[u];
            let n = next[u];
            if p >= 0 {
                next[idx(p)] = n;
            } else {
                head[old_dg] = n;
            }
            if n >= 0 {
                prev[idx(n)] = p;
            }

            let au = &mut adj[u * words..(u + 1) * words];
            au[vw] &= vmask;
            let mut dg = old_dg - 1;
            let uw = u >> 6;
            let ubit = 1_u64 << (u & 63);
            for i in 0..nw {
                let w = idx(nz_w[i]);
                let mut add = nz_bits[i] & !au[w];
                if w == uw {
                    add &= !ubit;
                }
                if add != 0 {
                    au[w] |= add;
                    dg += add.count_ones() as usize;
                }
            }

            bucket_insert(u, dg, deg, head, prev, next, &mut mindeg);
        }
    }
}

/// Index of first upper-triangular column (`> r`) in sorted `colind[start..end]` (`upperStart`).
#[inline]
fn upper_start(colind: &[i32], start: usize, end: usize, r: i32) -> usize {
    if start < end && colind[start] <= r {
        if colind[start] == r {
            return start + 1;
        }
        let mut lo = start + 1;
        let mut hi = end;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if colind[mid] <= r {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }
    start
}

#[inline]
fn chol_upper_merge(
    colind: &[i32],
    u_prev: usize,
    len_prev: usize,
    u_cur: usize,
    len_cur: usize,
    r: i32,
) -> bool {
    if len_prev != len_cur + 1 || colind[u_prev] != r {
        return false;
    }
    colind[u_prev + 1..u_prev + 1 + len_cur] == colind[u_cur..u_cur + len_cur]
}

fn extend_upper_chain(
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    r_end: usize,
) -> (usize, usize, usize) {
    let end_r = idx(rowadr[r_end]) + idx(rownnz[r_end]);
    let u_end = upper_start(colind, idx(rowadr[r_end]), end_r, to_i32(r_end));
    let mut u_cur = u_end;
    let mut len_cur = end_r - u_end;

    let mut r_start = r_end;
    while r_start > 0 {
        let r_prev = r_start - 1;
        let end_p = idx(rowadr[r_prev]) + idx(rownnz[r_prev]);
        let u_p = upper_start(colind, idx(rowadr[r_prev]), end_p, to_i32(r_prev));
        let len_p = end_p - u_p;
        if !chol_upper_merge(colind, u_p, len_p, u_cur, len_cur, to_i32(r_start)) {
            break;
        }
        r_start = r_prev;
        u_cur = u_p;
        len_cur = len_p;
    }

    (r_start, u_end, end_r)
}

/// Symbolic reverse-Cholesky of a matrix of dense `bs x bs` blocks from its block pattern (`mju_cholFactorSymbolicBlocked`).
///
/// Counting mode (`l_colind == None`) populates `l_rownnz`, `l_rowadr`, and `bt_adr` and returns total `nnz`.
/// Filling mode (`l_colind == Some`) populates `l_colind`, `bt_row`, and `bt_off` and returns `0`.
fn chol_factor_symbolic_blocked(
    l_colind: Option<&mut [i32]>,
    l_rownnz: &mut [i32],
    l_rowadr: &mut [i32],
    bt_adr: &mut [i32],
    bt_row: Option<&mut [i32]>,
    bt_off: Option<&mut [i32]>,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    nb: usize,
    bs: usize,
    scratch: &mut [i32],
) -> usize {
    let (parent, rest) = scratch.split_at_mut(nb);
    let (flag, rest) = rest.split_at_mut(nb);
    let count = &mut rest[..nb];

    let Some(l_colind) = l_colind else {
        for q in (0..nb).rev() {
            let q_i32 = to_i32(q);
            parent[q] = -1;
            flag[q] = q_i32;
            count[q] = 0;
            let mut ncol = 0_i32;
            let start = idx(rowadr[q]);
            let end = start + idx(rownnz[q]);
            for j in upper_start(colind, start, end, q_i32)..end {
                let mut p = idx(colind[j]);
                while flag[p] != q_i32 {
                    flag[p] = q_i32;
                    count[p] += 1;
                    ncol += 1;
                    let par = parent[p];
                    if par == -1 {
                        parent[p] = q_i32;
                        break;
                    }
                    p = idx(par);
                }
            }
            bt_adr[q] = ncol;
        }
        let mut nnz = 0_usize;
        let mut nnz_t = 0_i32;
        let bs_i32 = to_i32(bs);
        for p in 0..nb {
            let ncol = bt_adr[p];
            bt_adr[p] = nnz_t;
            nnz_t += ncol;
            for a in 0..bs {
                let r = bs * p + a;
                let r_nnz = bs_i32 * count[p] + to_i32(a) + 1;
                l_rownnz[r] = r_nnz;
                l_rowadr[r] = to_i32(nnz);
                nnz += idx(r_nnz);
            }
        }
        bt_adr[nb] = nnz_t;
        return nnz;
    };

    let bt_row = bt_row.expect("BT_row required in fill phase");
    let bt_off = bt_off.expect("BT_off required in fill phase");
    let bs_i32 = to_i32(bs);

    for q in (0..nb).rev() {
        let q_i32 = to_i32(q);
        let mut x = idx(bt_adr[q]);
        parent[q] = -1;
        flag[q] = q_i32;
        count[q] = (l_rownnz[bs * q] - 1) / bs_i32;
        let start = idx(rowadr[q]);
        let end = start + idx(rownnz[q]);
        for j in upper_start(colind, start, end, q_i32)..end {
            let mut p = idx(colind[j]);
            while flag[p] != q_i32 {
                flag[p] = q_i32;
                count[p] -= 1;
                let ip = idx(count[p]);
                let col_base = idx(l_rowadr[bs * p]) + bs * ip;
                for b in 0..bs {
                    l_colind[col_base + b] = to_i32(bs * q + b);
                }
                bt_row[x] = to_i32(p);
                bt_off[x] = to_i32(bs * ip);
                x += 1;
                let par = parent[p];
                if par == -1 {
                    parent[p] = q_i32;
                    break;
                }
                p = idx(par);
            }
        }
    }

    for p in 0..nb {
        let off = idx(l_rownnz[bs * p] - 1);
        let r0_adr = idx(l_rowadr[bs * p]);
        l_colind[r0_adr + off] = to_i32(bs * p);
        for c in 1..bs {
            let rc_adr = idx(l_rowadr[bs * p + c]);
            if off > 0 {
                l_colind.copy_within(r0_adr..r0_adr + off, rc_adr);
            }
            for b in 0..=c {
                l_colind[rc_adr + off + b] = to_i32(bs * p + b);
            }
        }
    }

    0
}

/// Symbolic reverse-Cholesky computing both `L` (`CSR`) and `LT` (`CSC`) structures (`mju_cholFactorSymbolic`).
fn chol_factor_symbolic(
    l_colind: Option<&mut [i32]>,
    l_rownnz: &mut [i32],
    l_rowadr: &mut [i32],
    lt_colind: Option<&mut [i32]>,
    lt_rownnz: &mut [i32],
    lt_rowadr: &mut [i32],
    lt_map: Option<&mut [i32]>,
    l_super: Option<&mut [i32]>,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    n: usize,
    arena: &mut Arena,
    scratch_buf: &mut Vec<i32>,
) -> usize {
    if n == 0 {
        return 0;
    }

    let nscratch = if l_colind.is_some() { 3 * n } else { 2 * n };
    let mark = stack_mark(arena);
    stack_account::<i32>(arena, nscratch);
    reuse_zero(scratch_buf, nscratch);
    let scratch = scratch_buf.as_mut_slice();

    let Some(l_colind) = l_colind else {
        let (parent, flag) = scratch.split_at_mut(n);
        let chain = &mut *l_rowadr;

        let mut r_end_opt = Some(n - 1);
        while let Some(r_end) = r_end_opt {
            let (r_start, u_end, end_r) = extend_upper_chain(rownnz, rowadr, colind, r_end);
            let r_end_i32 = to_i32(r_end);
            let s = r_end - r_start + 1;
            let s_i32 = to_i32(s);

            for a in 0..s {
                let row = r_start + a;
                l_rownnz[row] = to_i32(a + 1);
                flag[row] = r_end_i32;
                parent[row] = if a > 0 { to_i32(row - 1) } else { -1 };
                chain[row] = to_i32(row);
            }
            chain[r_end] = to_i32(r_start);

            let mut lt_nnz = 1_i32;
            for c in (u_end..end_r).rev() {
                let mut i = idx(colind[c]);
                while flag[i] != r_end_i32 {
                    let head = idx(chain[i]);
                    if head < i && flag[head] != r_end_i32 {
                        lt_nnz += to_i32(i - head + 1);
                        for k in head..=i {
                            l_rownnz[k] += s_i32;
                            flag[k] = r_end_i32;
                        }
                        let p = parent[head];
                        if p == -1 {
                            parent[head] = r_end_i32;
                            break;
                        }
                        i = idx(p);
                    } else {
                        l_rownnz[i] += s_i32;
                        lt_nnz += 1;
                        flag[i] = r_end_i32;
                        let p = parent[i];
                        if p == -1 {
                            parent[i] = r_end_i32;
                            break;
                        }
                        i = idx(p);
                    }
                }
            }

            for a in 0..s {
                lt_rownnz[r_end - a] = lt_nnz + to_i32(a);
            }
            r_end_opt = r_start.checked_sub(1);
        }

        stack_free(arena, mark);

        let mut nnz = idx(l_rownnz[0]);
        l_rowadr[0] = 0;
        lt_rowadr[0] = 0;
        for r in 1..n {
            l_rowadr[r] = l_rowadr[r - 1] + l_rownnz[r - 1];
            lt_rowadr[r] = lt_rowadr[r - 1] + lt_rownnz[r - 1];
            nnz += idx(l_rownnz[r]);
        }
        return nnz;
    };

    let lt_colind = lt_colind.expect("LT_colind required in fill phase");
    let lt_map = lt_map.expect("LT_map required in fill phase");
    let l_super = l_super.expect("L_super required in fill phase");

    let (parent, rest) = scratch.split_at_mut(n);
    let (flag, cursor) = rest.split_at_mut(n);

    let mut r_end_opt = Some(n - 1);
    while let Some(r_end) = r_end_opt {
        let (r_start, u_end, end_r) = extend_upper_chain(rownnz, rowadr, colind, r_end);
        let r_start_i32 = to_i32(r_start);
        let r_end_i32 = to_i32(r_end);
        let s = r_end - r_start + 1;

        for a in 0..s {
            let row = r_start + a;
            let diag_idx = idx(l_rowadr[row] + l_rownnz[row] - 1);
            let dst_base = diag_idx - a;
            for k in 0..=a {
                l_colind[dst_base + k] = to_i32(r_start + k);
            }
            cursor[row] = to_i32(diag_idx) - to_i32(a) - 1;
            parent[row] = if a > 0 { to_i32(row - 1) } else { -1 };
            flag[row] = r_start_i32;
        }

        let mut lt_write = idx(lt_rowadr[r_end]);
        lt_colind[lt_write] = r_end_i32;
        lt_map[lt_write] = l_rowadr[r_end] + l_rownnz[r_end] - 1;
        lt_write += 1;

        let mut overlap = 0_i32;
        if s == 1 {
            for c in u_end..end_r {
                let mut i = idx(colind[c]);
                while flag[i] != r_start_i32 {
                    overlap += i32::from(flag[i] == r_end_i32 + 1);
                    let l_idx = idx(cursor[i]);
                    cursor[i] -= 1;
                    l_colind[l_idx] = r_end_i32;
                    lt_colind[lt_write] = to_i32(i);
                    lt_map[lt_write] = to_i32(l_idx);
                    lt_write += 1;
                    flag[i] = r_start_i32;
                    let p = parent[i];
                    if p == -1 {
                        parent[i] = r_end_i32;
                        break;
                    }
                    i = idx(p);
                }
            }
        } else if s == 3 {
            for c in u_end..end_r {
                let mut i = idx(colind[c]);
                while flag[i] != r_start_i32 {
                    overlap += i32::from(flag[i] == r_end_i32 + 1);
                    let l_idx = idx(cursor[i]);
                    cursor[i] -= 3;
                    l_colind[l_idx - 2] = r_start_i32;
                    l_colind[l_idx - 1] = r_start_i32 + 1;
                    l_colind[l_idx] = r_end_i32;
                    lt_colind[lt_write] = to_i32(i);
                    lt_map[lt_write] = to_i32(l_idx);
                    lt_write += 1;
                    flag[i] = r_start_i32;
                    let p = parent[i];
                    if p == -1 {
                        parent[i] = r_end_i32;
                        break;
                    }
                    i = idx(p);
                }
            }
        } else {
            let s_i32 = to_i32(s);
            for c in u_end..end_r {
                let mut i = idx(colind[c]);
                while flag[i] != r_start_i32 {
                    overlap += i32::from(flag[i] == r_end_i32 + 1);
                    let l_idx = idx(cursor[i]);
                    cursor[i] -= s_i32;
                    let dst_base = l_idx + 1 - s;
                    for k in 0..s {
                        l_colind[dst_base + k] = to_i32(r_start + k);
                    }
                    lt_colind[lt_write] = to_i32(i);
                    lt_map[lt_write] = to_i32(l_idx);
                    lt_write += 1;
                    flag[i] = r_start_i32;
                    let p = parent[i];
                    if p == -1 {
                        parent[i] = r_end_i32;
                        break;
                    }
                    i = idx(p);
                }
            }
        }

        if r_end < n - 1 {
            l_super[r_end + 1] = i32::from(
                parent[r_end + 1] == r_end_i32
                    && l_rownnz[r_end] == l_rownnz[r_end + 1] - 1
                    && lt_rownnz[r_end] == lt_rownnz[r_end + 1] + 1
                    && overlap == lt_rownnz[r_end + 1],
            );
        }

        for a in 1..s {
            let r = r_end - a;
            let dst_adr = idx(lt_rowadr[r]);
            let prev_adr = idx(lt_rowadr[r + 1]);
            let prev_len = idx(lt_rownnz[r + 1]);
            lt_colind[dst_adr] = to_i32(r);
            lt_map[dst_adr] = l_rowadr[r] + l_rownnz[r] - 1;
            lt_colind.copy_within(prev_adr..prev_adr + prev_len, dst_adr + 1);
            for t in 0..prev_len {
                lt_map[dst_adr + 1 + t] = lt_map[prev_adr + t] - 1;
            }
            l_super[r + 1] = i32::from(l_rownnz[r] == l_rownnz[r + 1] - 1);
        }

        r_end_opt = r_start.checked_sub(1);
    }

    l_super[0] = 0;
    for r in (0..n).rev() {
        let merge = l_super[r];
        let merge_prev = i32::from(merge != 0 && r > 0 && l_super[r - 1] != 0);
        l_super[r] = 1 + merge + merge_prev;
    }

    stack_free(arena, mark);
    0
}

#[inline]
fn ensure_pos_map(l_colptr: &[i32], l_nnz: usize, mapped: &mut bool, pos_map: &mut [i32]) {
    if !*mapped {
        for i in 0..l_nnz {
            pos_map[idx(l_colptr[i])] = to_i32(i);
        }
        *mapped = true;
    }
}

fn chol_init_mapped_h(
    ns: usize,
    r: usize,
    s_start: usize,
    l_nnz: usize,
    l_colptr: &[i32],
    l_val: &mut [Real],
    l_bases: &[usize; 3],
    h_val: &[Real],
    h_rownnz: &[i32],
    h_rowadr: &[i32],
    h_colind: &[i32],
    mapped: &mut bool,
    pos_map: &mut [i32],
) {
    if ns == 3 && s_start == 0 {
        let h0 = idx(h_rowadr[r]);
        let n0 = idx(h_rownnz[r]);
        let h1 = idx(h_rowadr[r - 1]);
        let n1 = idx(h_rownnz[r - 1]);
        let h2 = idx(h_rowadr[r - 2]);
        let n2 = idx(h_rownnz[r - 2]);
        let r2 = to_i32(r - 2);
        let ci0 = &h_colind[h0..h0 + n0];
        let ci1 = &h_colind[h1..h1 + n1];
        let ci2 = &h_colind[h2..h2 + n2];
        let n_min = n0.min(n1).min(n2);

        let mut n_match = 0_usize;
        let mut mismatch = false;
        while n_match < n_min {
            let c = ci2[n_match];
            if c > r2 {
                break;
            }
            if ci0[n_match] != c || ci1[n_match] != c {
                mismatch = true;
                break;
            }
            n_match += 1;
        }

        if !mismatch
            && (n_match == n2 || ci2[n_match] > r2)
            && (n_match == n1 || ci1[n_match] > r2)
            && (n_match == n0 || ci0[n_match] > r2)
        {
            let (b0, b1, b2) = (l_bases[0], l_bases[1], l_bases[2]);
            let n_off = l_nnz - 3;
            let mut j = 0_usize;
            for i in 0..n_match {
                let c = ci2[i];
                while l_colptr[j] < c {
                    l_val[b0 + j] = 0.0;
                    l_val[b1 + j] = 0.0;
                    l_val[b2 + j] = 0.0;
                    j += 1;
                }
                l_val[b0 + j] = h_val[h0 + i];
                l_val[b1 + j] = h_val[h1 + i];
                l_val[b2 + j] = h_val[h2 + i];
                j += 1;
            }
            while j <= n_off {
                l_val[b0 + j] = 0.0;
                l_val[b1 + j] = 0.0;
                l_val[b2 + j] = 0.0;
                j += 1;
            }

            let r1_i32 = to_i32(r - 1);
            let r_i32 = to_i32(r);
            l_val[b1 + n_off + 1] = if n_match < n1 && ci1[n_match] == r1_i32 {
                h_val[h1 + n_match]
            } else {
                0.0
            };
            let mut i0 = n_match;
            l_val[b0 + n_off + 1] = if i0 < n0 && ci0[i0] == r1_i32 {
                let v = h_val[h0 + i0];
                i0 += 1;
                v
            } else {
                0.0
            };
            l_val[b0 + n_off + 2] = if i0 < n0 && ci0[i0] == r_i32 {
                h_val[h0 + i0]
            } else {
                0.0
            };
            return;
        }
    }

    ensure_pos_map(l_colptr, l_nnz, mapped, pos_map);
    for s in s_start..ns {
        let row = r - s;
        let row_i32 = to_i32(row);
        let nnz_s = l_nnz - s;
        let h_adr = idx(h_rowadr[row]);
        let h_nnz = idx(h_rownnz[row]);
        let dst_base = l_bases[s];
        if h_nnz >= nnz_s && h_colind[h_adr + nnz_s - 1] == row_i32 {
            l_val[dst_base..dst_base + nnz_s].copy_from_slice(&h_val[h_adr..h_adr + nnz_s]);
        } else {
            l_val[dst_base..dst_base + nnz_s].fill(0.0);
            for i in 0..h_nnz {
                let c = h_colind[h_adr + i];
                if c > row_i32 {
                    break;
                }
                l_val[dst_base + idx(pos_map[idx(c)])] = h_val[h_adr + i];
            }
        }
    }
}

#[inline]
fn chol_update_step_scalar(
    ns: usize,
    batch: usize,
    s_off: usize,
    l_val: &mut [Real],
    d_bases: &[usize; 3],
    dst: usize,
    p_bases: &[usize; 4],
    src: usize,
) {
    let mut v = [0.0 as Real; 4];
    for b in 0..batch {
        v[b] = l_val[p_bases[b] + src];
    }
    for t in 0..ns {
        let mut a = l_val[d_bases[t] + dst];
        for b in 0..batch {
            a -= l_val[p_bases[b] + s_off - t] * v[b];
        }
        l_val[d_bases[t] + dst] = a;
    }
}

#[inline]
fn chol_update_tail(
    ns: usize,
    batch: usize,
    s_off: usize,
    tail_pos: usize,
    l_val: &mut [Real],
    d_bases: &[usize; 3],
    p_bases: &[usize; 4],
) {
    for u in 0..(ns - 1) {
        let pos = tail_pos + u;
        let col_t = ns - 2 - u;
        let mut v = [0.0 as Real; 4];
        for b in 0..batch {
            v[b] = l_val[p_bases[b] + s_off - col_t];
        }
        let mut a0 = l_val[d_bases[0] + pos];
        for b in 0..batch {
            a0 -= l_val[p_bases[b] + s_off] * v[b];
        }
        l_val[d_bases[0] + pos] = a0;

        if u == 0 && ns >= 3 {
            let mut a1 = l_val[d_bases[1] + pos];
            for b in 0..batch {
                a1 -= v[b] * v[b];
            }
            l_val[d_bases[1] + pos] = a1;
        }
    }
}

#[inline]
fn chol_suffix_update(
    ns: usize,
    batch: usize,
    nlead: usize,
    l_val: &mut [Real],
    d_bases: &[usize; 3],
    p_bases: &[usize; 4],
) {
    let s_off = nlead + ns - 2;
    for i in 0..nlead {
        chol_update_step_scalar(ns, batch, s_off, l_val, d_bases, i, p_bases, i);
    }
    chol_update_tail(ns, batch, s_off, nlead, l_val, d_bases, p_bases);
}

#[inline]
fn chol_mapped_update(
    ns: usize,
    batch: usize,
    nlead: usize,
    l_nnz: usize,
    pos_map: &[i32],
    colptr: &[i32],
    l_val: &mut [Real],
    l_bases: &[usize; 3],
    p_bases: &[usize; 4],
) {
    let s_off = nlead + ns - 2;
    for i in 0..nlead {
        let pos = idx(pos_map[idx(colptr[i])]);
        chol_update_step_scalar(ns, batch, s_off, l_val, l_bases, pos, p_bases, i);
    }
    chol_update_tail(ns, batch, s_off, l_nnz - ns + 1, l_val, l_bases, p_bases);
}

fn chol_mapped_run(
    ns: usize,
    mut k: usize,
    lt_nnz: usize,
    lt_adr: usize,
    l_nnz: usize,
    l_colptr: &[i32],
    l_val: &mut [Real],
    l_rownnz: &[i32],
    l_rowadr: &[i32],
    l_colind: &[i32],
    lt_colind: &[i32],
    lt_map: &[i32],
    l_bases: &[usize; 3],
    mapped: &mut bool,
    pos_map: &mut [i32],
) -> usize {
    ensure_pos_map(l_colptr, l_nnz, mapped, pos_map);

    while k < lt_nnz {
        let c0 = idx(lt_colind[lt_adr + k]);
        let idx0 = idx(lt_map[lt_adr + k]);
        let c0_adr = idx(l_rowadr[c0]);
        let num_cols = idx0 - c0_adr + 1;
        let colptr = &l_colind[c0_adr..];
        if l_colptr[l_nnz - num_cols] == colptr[0] {
            break;
        }

        let mut p_bases = [c0_adr, 0, 0, 0];
        let mut batch = 1_usize;
        let mut prev_c = c0;
        let mut prev_adr = c0_adr;

        while k + batch < lt_nnz && batch < 4 {
            let next_c = idx(lt_colind[lt_adr + k + batch]);
            let next_idx = idx(lt_map[lt_adr + k + batch]);
            let next_adr = idx(l_rowadr[next_c]);
            if next_idx - next_adr + 1 != num_cols {
                break;
            }
            let (hi, lo, hi_adr) = if next_c > prev_c {
                (next_c, prev_c, next_adr)
            } else {
                (prev_c, next_c, prev_adr)
            };
            let lo_nnz = idx(l_rownnz[lo]);
            if lo_nnz >= idx(l_rownnz[hi]) || l_colind[hi_adr + lo_nnz - 1] != to_i32(lo) {
                break;
            }
            prev_c = next_c;
            prev_adr = next_adr;
            p_bases[batch] = next_adr;
            batch += 1;
        }

        let nlead = num_cols - (ns - 1);
        chol_mapped_update(
            ns, batch, nlead, l_nnz, pos_map, colptr, l_val, l_bases, &p_bases,
        );
        k += batch;
    }

    k
}

fn chol_factor_supernode_general(
    ns: usize,
    l_nnz: usize,
    mindiag: Real,
    l_val: &mut [Real],
    l_bases: &[usize; 3],
) -> usize {
    let mut rank_dec = 0_usize;
    let n_off = l_nnz - ns;
    for s in 0..ns {
        let base_s = l_bases[s];
        let nnz_s = l_nnz - s;
        let mut diag = l_val[base_s + nnz_s - 1];
        let deficient = below_or_nan(diag, mindiag);
        if deficient {
            diag = mindiag;
            rank_dec += 1;
        }
        let l_rr = diag.sqrt();
        if deficient {
            l_val[base_s..base_s + nnz_s - 1].fill(0.0);
        } else {
            let l_rr_inv = 1.0 / l_rr;
            let mut s_st = [0.0 as Real; 3];
            for t in (s + 1)..ns {
                let slot = base_s + l_nnz - 1 - t;
                l_val[slot] *= l_rr_inv;
                s_st[t] = l_val[slot];
            }

            scl_in_place(&mut l_val[base_s..base_s + n_off], l_rr_inv);
            for t in (s + 1)..ns {
                let base_t = l_bases[t];
                let scale_t = -s_st[t];
                for i in 0..n_off {
                    let rs = l_val[base_s + i];
                    l_val[base_t + i] += rs * scale_t;
                }
            }

            for t in (s + 1)..ns {
                let base_t = l_bases[t];
                for u in t..ns {
                    l_val[base_t + l_nnz - 1 - u] -= s_st[t] * s_st[u];
                }
            }
        }
        l_val[base_s + nnz_s - 1] = l_rr;
    }
    rank_dec
}

fn chol_factor_diag3(
    l_val: &mut [Real],
    l_bases: &[usize; 3],
    l_nnz: usize,
    mindiag: Real,
) -> usize {
    let (b0, b1, b2) = (l_bases[0], l_bases[1], l_bases[2]);
    let n_off = l_nnz - 3;
    let d00 = l_val[b0 + n_off + 2];
    if below_or_nan(d00, mindiag) {
        return chol_factor_supernode_general(3, l_nnz, mindiag, l_val, l_bases);
    }
    let l00 = d00.sqrt();
    let inv0 = 1.0 / l00;
    let s01 = l_val[b0 + n_off + 1] * inv0;
    let s02 = l_val[b0 + n_off] * inv0;
    let d11 = l_val[b1 + n_off + 1] - s01 * s01;
    if below_or_nan(d11, mindiag) {
        return chol_factor_supernode_general(3, l_nnz, mindiag, l_val, l_bases);
    }
    let l11 = d11.sqrt();
    let inv1 = 1.0 / l11;
    let s12 = (l_val[b1 + n_off] - s01 * s02) * inv1;
    let d22 = (l_val[b2 + n_off] - s02 * s02) - s12 * s12;
    if below_or_nan(d22, mindiag) {
        return chol_factor_supernode_general(3, l_nnz, mindiag, l_val, l_bases);
    }
    let l22 = d22.sqrt();
    let inv2 = 1.0 / l22;

    l_val[b0 + n_off + 2] = l00;
    l_val[b0 + n_off + 1] = s01;
    l_val[b0 + n_off] = s02;
    l_val[b1 + n_off + 1] = l11;
    l_val[b1 + n_off] = s12;
    l_val[b2 + n_off] = l22;

    let ns01 = -s01;
    let ns02 = -s02;
    let ns12 = -s12;
    for i in 0..n_off {
        let r0 = l_val[b0 + i] * inv0;
        let r1 = (l_val[b1 + i] + r0 * ns01) * inv1;
        let r2 = ((l_val[b2 + i] + r0 * ns02) + r1 * ns12) * inv2;
        l_val[b0 + i] = r0;
        l_val[b1 + i] = r1;
        l_val[b2 + i] = r2;
    }
    0
}

fn chol_factor_supernode(
    r: usize,
    ns: usize,
    mindiag: Real,
    l_val: &mut [Real],
    l_rownnz: &[i32],
    l_rowadr: &[i32],
    l_colind: &[i32],
    lt_rownnz: &[i32],
    lt_rowadr: &[i32],
    lt_colind: &[i32],
    lt_map: &[i32],
    h_val: &[Real],
    h_rownnz: &[i32],
    h_rowadr: &[i32],
    h_colind: &[i32],
    pos_map: &mut [i32],
) -> usize {
    let l_adr = idx(l_rowadr[r]);
    let l_nnz = idx(l_rownnz[r]);
    let l_colptr = &l_colind[l_adr..l_adr + l_nnz];
    let lt_adr = idx(lt_rowadr[r]);
    let lt_nnz = idx(lt_rownnz[r]);
    let mut mapped = false;

    let l_bases = [
        l_adr,
        if ns >= 2 { idx(l_rowadr[r - 1]) } else { 0 },
        if ns >= 3 { idx(l_rowadr[r - 2]) } else { 0 },
    ];

    for s in 0..ns {
        let row = r - s;
        let nnz_s = l_nnz - s;
        let h_adr = idx(h_rowadr[row]);
        let h_nnz = idx(h_rownnz[row]);
        if h_nnz >= nnz_s && h_colind[h_adr + nnz_s - 1] == to_i32(row) {
            let b = l_bases[s];
            l_val[b..b + nnz_s].copy_from_slice(&h_val[h_adr..h_adr + nnz_s]);
        } else {
            chol_init_mapped_h(
                ns,
                r,
                s,
                l_nnz,
                l_colptr,
                l_val,
                &l_bases,
                h_val,
                h_rownnz,
                h_rowadr,
                h_colind,
                &mut mapped,
                pos_map,
            );
            break;
        }
    }

    let mut k = 1_usize;
    while k < lt_nnz {
        let c0 = idx(lt_colind[lt_adr + k]);
        let idx0 = idx(lt_map[lt_adr + k]);
        let c0_adr = idx(l_rowadr[c0]);
        let num_cols = idx0 - c0_adr + 1;
        let col0 = l_colind[c0_adr];

        if l_colptr[l_nnz - num_cols] == col0 {
            let mut p_bases = [c0_adr, 0, 0, 0];
            let mut batch = 1_usize;
            while k + batch < lt_nnz && batch < 4 {
                let next_c = idx(lt_colind[lt_adr + k + batch]);
                let next_idx = idx(lt_map[lt_adr + k + batch]);
                let next_adr = idx(l_rowadr[next_c]);
                if next_idx - next_adr + 1 != num_cols || l_colind[next_adr] != col0 {
                    break;
                }
                p_bases[batch] = next_adr;
                batch += 1;
            }

            let off = l_nnz - num_cols;
            let nlead = num_cols - (ns - 1);
            let d_bases = [
                l_bases[0] + off,
                if ns >= 2 { l_bases[1] + off } else { 0 },
                if ns >= 3 { l_bases[2] + off } else { 0 },
            ];
            chol_suffix_update(ns, batch, nlead, l_val, &d_bases, &p_bases);
            k += batch;
        } else {
            k = chol_mapped_run(
                ns,
                k,
                lt_nnz,
                lt_adr,
                l_nnz,
                l_colptr,
                l_val,
                l_rownnz,
                l_rowadr,
                l_colind,
                lt_colind,
                lt_map,
                &l_bases,
                &mut mapped,
                pos_map,
            );
        }
    }

    if ns == 3 {
        chol_factor_diag3(l_val, &l_bases, l_nnz, mindiag)
    } else if ns == 1 {
        let b0 = l_bases[0];
        let d00 = l_val[b0 + l_nnz - 1];
        if below_or_nan(d00, mindiag) {
            return chol_factor_supernode_general(1, l_nnz, mindiag, l_val, &l_bases);
        }
        let l00 = d00.sqrt();
        scl_in_place(&mut l_val[b0..b0 + l_nnz - 1], 1.0 / l00);
        l_val[b0 + l_nnz - 1] = l00;
        0
    } else {
        chol_factor_supernode_general(ns, l_nnz, mindiag, l_val, &l_bases)
    }
}

/// Numeric reverse-Cholesky factorization given fixed sparsity pattern (`mju_cholFactorNumeric`), returning rank.
fn chol_factor_numeric(
    l_val: &mut [Real],
    n: usize,
    mindiag: Real,
    l_rownnz: &[i32],
    l_rowadr: &[i32],
    l_colind: &[i32],
    lt_rownnz: &[i32],
    lt_rowadr: &[i32],
    lt_colind: &[i32],
    lt_map: &[i32],
    l_super: &[i32],
    h_val: &[Real],
    h_rownnz: &[i32],
    h_rowadr: &[i32],
    h_colind: &[i32],
    scratch: &mut [i32],
) -> usize {
    if n == 0 {
        return 0;
    }
    let mut rank = n;
    let pos_map = &mut scratch[..n];

    let mut r_opt = Some(n - 1);
    while let Some(r) = r_opt {
        let lt_nnz = idx(lt_rownnz[r]);
        if lt_nnz == 1 {
            let l_nnz = idx(l_rownnz[r]);
            let h_adr = idx(h_rowadr[r]);
            let h_nnz = idx(h_rownnz[r]);
            if h_nnz >= l_nnz && h_colind[h_adr + l_nnz - 1] == to_i32(r) {
                let l_adr = idx(l_rowadr[r]);
                let mut diag = h_val[h_adr + l_nnz - 1];
                let deficient = below_or_nan(diag, mindiag);
                if deficient {
                    diag = mindiag;
                    rank -= 1;
                }
                let l_rr = diag.sqrt();
                if deficient {
                    l_val[l_adr..l_adr + l_nnz - 1].fill(0.0);
                } else {
                    scl(
                        &mut l_val[l_adr..l_adr + l_nnz - 1],
                        &h_val[h_adr..h_adr + l_nnz - 1],
                        1.0 / l_rr,
                    );
                }
                l_val[l_adr + l_nnz - 1] = l_rr;
                r_opt = r.checked_sub(1);
                continue;
            }
        }

        let ns = idx(l_super[r]);
        rank -= chol_factor_supernode(
            r, ns, mindiag, l_val, l_rownnz, l_rowadr, l_colind, lt_rownnz, lt_rowadr, lt_colind,
            lt_map, h_val, h_rownnz, h_rowadr, h_colind, pos_map,
        );
        r_opt = r.checked_sub(ns);
    }

    rank
}

// ------------------------------ Metric status tags & constants ------------------------------

const EFM_ACTIVE: i32 = 1;
const EFM_ACTIVE_GENERAL: i32 = 2;

const EFF_CHOL_PENDING: Real = 2.0;
const EFF_ISLAND_TAG: Real = -1.0;
const EFF_CHOL_FAILED: Real = -2.0;
const EFF_NOMF_TAG: Real = -3.0;
const EFF_CHOL_FAILED_NOMF: Real = -4.0;
const EFF_CHOL_MAXVERT: usize = 8192;
const EFF_CHOL_PIVOT: Real = f64_to_real(1e-12);
const EFF_CHOL_MF_BIT: i32 = 1_i32 << 30;
const EFF_ISLAND_NOCHOL_BIT: i32 = 1_i32 << 29;
const EFF_TREE_BLK_MAX: usize = 36;
const EFF_TREE_BLK_CAP: usize = 16384;

const EFF_CONK_READY: Real = 1.0;
const EFF_CONK_PENDING: Real = 2.0;
const EFF_CONK_HDRINTS: usize = 6;
const EFF_HT_INIT: usize = 16;
const EFF_HT_MAX: usize = 1_usize << 24;

const EFF_BEND_FLAP_RATIO: Real = f64_to_real(0.05);
const EFF_ROW_STACK_CAP: usize = 64;

// ------------------------------ Rank-1 coupling cursor & predicates ------------------------------

/// Torsion scale `(s1 + s2 * damping) * 2 * kt` and twist `DoF` pair `(dof0, dof1)` for hinge `h`
/// of `1D` `DER` rod `f` (`effTwistHinge`).
#[inline]
fn eff_twist_hinge(
    model: &MjModel,
    f: usize,
    h: usize,
    s1: Real,
    s2: Real,
) -> (Real, Option<usize>, Option<usize>) {
    let base = idx(model.flex_bendingadr[f]) + 1 + MJ_ROD_HINGE_SIZE * h;
    let kt = model.flex_bending[base + 8];
    let scale = (s1 + s2 * eff_flex_damping(model, f)) * 2.0 * kt;
    let dof0 = rod_chain_twist_dof(model, f, h);
    let dof1 = rod_chain_twist_dof(model, f, h + 1);
    if scale <= 0.0 || (dof0.is_none() && dof1.is_none()) {
        return (0.0, dof0, dof1);
    }
    (scale, dof0, dof1)
}

#[derive(Clone, Copy)]
enum Rank1Row<'a> {
    Slice { colind: &'a [i32], val: &'a [Real] },
    Inline1 { colind: [i32; 1], val: [Real; 1] },
    Inline2 { colind: [i32; 2], val: [Real; 2] },
}

#[derive(Clone, Copy)]
struct EffRank1<'a> {
    row: Rank1Row<'a>,
    nnz: usize,
    scale: Real,
}

impl EffRank1<'_> {
    #[inline]
    const fn colind(&self) -> &[i32] {
        match &self.row {
            Rank1Row::Slice { colind, .. } => colind,
            Rank1Row::Inline1 { colind, .. } => colind,
            Rank1Row::Inline2 { colind, .. } => colind,
        }
    }

    #[inline]
    const fn val(&self) -> &[Real] {
        match &self.row {
            Rank1Row::Slice { val, .. } => val,
            Rank1Row::Inline1 { val, .. } => val,
            Rank1Row::Inline2 { val, .. } => val,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct EffRank1Iter {
    cls: usize,
    i: usize,
    k: usize,
}

/// Yield the next live rank-1 coupling term of the effective metric (`mj_effRank1Next`).
#[allow(clippy::float_cmp)]
fn eff_rank1_next<'a>(
    model: &'a MjModel,
    data: &'a MjData,
    it: &mut EffRank1Iter,
    flg_contact: bool,
) -> Option<EffRank1<'a>> {
    // Class 0: one entry per tendon with metric terms.
    while it.cls == 0 {
        let nefm_t = idx(data.nefmT);
        if it.i >= nefm_t {
            it.cls = 1;
            it.i = 0;
            break;
        }
        let t = it.i;
        it.i += 1;
        let s = data.efm_ts[t];
        let id = idx(data.efm_tid[t]);
        let nnz = idx(model.ten_J_rownnz[id]);
        if s == 0.0 || nnz == 0 {
            continue;
        }
        let adr = idx(model.ten_J_rowadr[id]);
        return Some(EffRank1 {
            row: Rank1Row::Slice {
                colind: &model.ten_J_colind[adr..adr + nnz],
                val: &data.ten_J[adr..adr + nnz],
            },
            nnz,
            scale: s,
        });
    }

    // Class 1: one entry per output row of each actuator with metric terms.
    while it.cls == 1 {
        let nefm_a = idx(data.nefmA);
        if it.i >= nefm_a {
            it.cls = 2;
            it.i = 0;
            it.k = 0;
            break;
        }
        let id = idx(data.efm_aid[it.i]);
        let outnum = idx(model.actuator_outnum[id]);
        if it.k >= outnum {
            it.i += 1;
            it.k = 0;
            continue;
        }
        let s = data.efm_as[it.i];
        let r = idx(model.actuator_outadr[id]) + it.k;
        it.k += 1;
        let nnz = idx(data.moment_rownnz[r]);
        if s == 0.0 || nnz == 0 {
            continue;
        }
        let adr = idx(data.moment_rowadr[r]);
        return Some(EffRank1 {
            row: Rank1Row::Slice {
                colind: &data.moment_colind[adr..adr + nnz],
                val: &data.actuator_moment[adr..adr + nnz],
            },
            nnz,
            scale: s,
        });
    }

    // Class 2: one entry per passive flex contact row (`efm_con_ind` / `efm_con_val`).
    while it.cls == 2 {
        let nefmcon = idx(data.nefmcon);
        if !flg_contact || it.k >= nefmcon {
            it.cls = 3;
            it.i = 0;
            it.k = 0;
            break;
        }
        let adr = it.k;
        let nnz = idx(data.efm_con_ind[adr]);
        let s = data.efm_con_val[adr];
        it.k = adr + 2 + nnz;
        if s == 0.0 || nnz == 0 {
            continue;
        }
        return Some(EffRank1 {
            row: Rank1Row::Slice {
                colind: &data.efm_con_ind[adr + 2..adr + 2 + nnz],
                val: &data.efm_con_val[adr + 2..adr + 2 + nnz],
            },
            nnz,
            scale: s,
        });
    }

    // Class 3: one entry per torsion hinge of 1D DER rods.
    if it.cls == 3 {
        let passive = !(model_disabled(model, DisableFlags::SPRING)
            && model_disabled(model, DisableFlags::DAMPER));
        if !passive || !eff_couplings(model) {
            it.cls = 4;
            return None;
        }
        let h_dt = model.opt.timestep;
        let s1 = if model_disabled(model, DisableFlags::SPRING) {
            0.0
        } else {
            h_dt * h_dt
        };
        let s2 = if model_disabled(model, DisableFlags::DAMPER) {
            0.0
        } else {
            h_dt
        };
        let sleep_filter =
            model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;
        let nflex = mjsize_usize(model.nflex);
        while it.i < nflex {
            let f = it.i;
            if it.k == 0
                && (model.flex_rigid[f]
                    || !rod_has_twist(model, f)
                    || (sleep_filter
                        && sleep_state_or_awake(model, data, ObjType::Flex, f)
                            != SleepState::Awake))
            {
                it.i += 1;
                continue;
            }
            let nhinge = real_to_usize(model.flex_bending[idx(model.flex_bendingadr[f])]);
            if it.k >= nhinge {
                it.i += 1;
                it.k = 0;
                continue;
            }
            let h = it.k;
            it.k += 1;
            let (scale, dof0_opt, dof1_opt) = eff_twist_hinge(model, f, h, s1, s2);
            if scale == 0.0 {
                continue;
            }
            return match (dof0_opt, dof1_opt) {
                (Some(d0), Some(d1)) => {
                    let (colind, val) = if d0 < d1 {
                        ([to_i32(d0), to_i32(d1)], [-1.0, 1.0])
                    } else {
                        ([to_i32(d1), to_i32(d0)], [1.0, -1.0])
                    };
                    Some(EffRank1 {
                        row: Rank1Row::Inline2 { colind, val },
                        nnz: 2,
                        scale,
                    })
                }
                (None, Some(d1)) => Some(EffRank1 {
                    row: Rank1Row::Inline1 {
                        colind: [to_i32(d1)],
                        val: [1.0],
                    },
                    nnz: 1,
                    scale,
                }),
                (Some(d0), None) => Some(EffRank1 {
                    row: Rank1Row::Inline1 {
                        colind: [to_i32(d0)],
                        val: [-1.0],
                    },
                    nnz: 1,
                    scale,
                }),
                (None, None) => None,
            };
        }
        it.cls = 4;
    }

    None
}

/// True when `i` starts a 3-`DoF` world-translation root body (`effSimpleTriple`).
#[inline]
fn eff_simple_triple(model: &MjModel, i: usize) -> bool {
    let nv = mjsize_usize(model.nv);
    if i + 3 > nv {
        return false;
    }
    let b = idx(model.body_weldid[idx(model.dof_bodyid[i])]);
    model.body_dofadr[b] == to_i32(i)
        && model.body_dofnum[b] == 3
        && (model.body_simple[b] == 2 || flex_body_simple(model, b))
}

/// True when every active flex can be assembled by the simple `3x3` vertex fast path (`efmAllSimple`).
fn efm_all_simple(model: &MjModel) -> bool {
    if !flex_interp_assemblable(model) {
        return false;
    }
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if model.flex_interp[f] <= 0
            && flex_stiff_active_gen(model, f, true, true, true)
            && !flex_simple(model, f)
        {
            return false;
        }
    }
    true
}

/// True when `data.efm_K` was assembled in general articulated mode (`efmGeneralCSR`).
#[inline]
const fn efm_general_csr(data: &MjData) -> bool {
    data.efm_active == EFM_ACTIVE_GENERAL
}

// ------------------------------ Packed `efm_L` Cholesky & island layouts ------------------------------

#[derive(Clone, Copy)]
struct EffCholLayout {
    nb: usize,
    n: usize,
    n_l: usize,
    perm_off: usize,
    l_rownnz_off: usize,
    l_rowadr_off: usize,
    l_colind_off: usize,
    bt_adr_off: usize,
    bt_row_off: usize,
    bt_off_off: usize,
    val_off: usize,
}

impl EffCholLayout {
    const fn from_counts(nb: usize, n_l: usize) -> Self {
        let n = 3 * nb;
        let nblk = eff_chol_blocks(nb, n_l);
        let perm_off = 1;
        let l_rownnz_off = perm_off + nb;
        let l_rowadr_off = l_rownnz_off + n;
        let l_colind_off = l_rowadr_off + n;
        let bt_adr_off = l_colind_off + n_l;
        let bt_row_off = bt_adr_off + nb + 1;
        let bt_off_off = bt_row_off + nblk;
        let val_off = EFF_HDR + eff_pack_nums(nb, n_l);
        Self {
            nb,
            n,
            n_l,
            perm_off,
            l_rownnz_off,
            l_rowadr_off,
            l_colind_off,
            bt_adr_off,
            bt_row_off,
            bt_off_off,
            val_off,
        }
    }

    fn unpack(data: &MjData) -> Self {
        let nb = idx(data.nefmdof);
        let n_l = idx(packed_read_i32(&data.efm_L, 0) & !EFF_CHOL_MF_BIT);
        Self::from_counts(nb, n_l)
    }
}

#[inline]
const fn eff_chol_blocks(nb: usize, n_l: usize) -> usize {
    (n_l - 6 * nb) / 9
}

#[inline]
const fn eff_pack_nums(nb: usize, n_l: usize) -> usize {
    let ints = 2 + 8 * nb + n_l + 2 * eff_chol_blocks(nb, n_l);
    packed_num_slots(ints)
}

#[inline]
fn eff_chol_reserved(data: &MjData) -> bool {
    data.nefmdof > 0 && idx(data.nefmL) > EFF_HDR && !data.efm_L.is_empty() && data.efm_L[0] >= 0.0
}

#[inline]
fn eff_chol_no_mf(data: &MjData) -> bool {
    if !eff_chol_reserved(data) {
        return false;
    }
    (packed_read_i32(&data.efm_L, 0) & EFF_CHOL_MF_BIT) == 0
}

#[derive(Clone, Copy)]
#[allow(clippy::struct_field_names)]
struct EffIslandLayout {
    cov_adr_off: usize,
    cov_ind_off: usize,
    flex_adr_off: usize,
    flex_ind_off: usize,
}

impl EffIslandLayout {
    const fn from_counts(nisland: usize, nb: usize) -> Self {
        let cov_adr_off = 3;
        let cov_ind_off = cov_adr_off + nisland + 1;
        let flex_adr_off = cov_ind_off + nb;
        let flex_ind_off = flex_adr_off + nisland + 1;
        Self {
            cov_adr_off,
            cov_ind_off,
            flex_adr_off,
            flex_ind_off,
        }
    }
}

#[inline]
fn eff_island_tail(model: &MjModel, data: &MjData, nb: usize) -> usize {
    let nisland = idx(data.nisland);
    let nflex = mjsize_usize(model.nflex);
    let ints = 3 + 2 * (nisland + 1) + nb + nflex;
    EFF_HDR + packed_num_slots(ints)
}

#[inline]
#[allow(clippy::float_cmp)]
fn eff_island_step(data: &MjData) -> Option<EffIslandLayout> {
    if idx(data.nefmL) <= EFF_HDR || data.efm_L.is_empty() || data.efm_L[0] != EFF_ISLAND_TAG {
        return None;
    }
    let nisland_raw = packed_read_i32(&data.efm_L, 0);
    if nisland_raw != data.nisland {
        return None;
    }
    let nb = idx(packed_read_i32(&data.efm_L, 1));
    Some(EffIslandLayout::from_counts(idx(nisland_raw), nb))
}

#[inline]
#[allow(clippy::float_cmp)]
fn eff_chol_failed(data: &MjData) -> bool {
    if data.nefmL <= 0 || data.efm_L.is_empty() {
        return false;
    }
    let tag = data.efm_L[0];
    if tag == EFF_CHOL_FAILED || tag == EFF_CHOL_FAILED_NOMF {
        return true;
    }
    if idx(data.nefmL) > EFF_HDR && tag == EFF_ISLAND_TAG {
        return (packed_read_i32(&data.efm_L, 2) & EFF_ISLAND_NOCHOL_BIT) != 0;
    }
    false
}

#[inline]
#[allow(clippy::float_cmp)]
fn eff_no_matrix_free(data: &MjData) -> bool {
    if eff_chol_no_mf(data) {
        return true;
    }
    if data.efm_L.is_empty() {
        return false;
    }
    let tag = data.efm_L[0];
    if idx(data.nefmL) == EFF_HDR && (tag == EFF_NOMF_TAG || tag == EFF_CHOL_FAILED_NOMF) {
        return true;
    }
    if idx(data.nefmL) > EFF_HDR && tag == EFF_ISLAND_TAG {
        return (packed_read_i32(&data.efm_L, 2) & EFF_CHOL_MF_BIT) == 0;
    }
    false
}

// ------------------------------ Aggregated passive-contact lower-triangle CSR ------------------------------

#[derive(Clone, Copy)]
struct EffConKLayout {
    nv: usize,
    nnz: usize,
    n_r_max: usize,
    n_r_con: usize,
    ngroup: usize,
    rownnz_off: usize,
    rowadr_off: usize,
    colind_off: usize,
    grp_adr_off: usize,
    grp_con_off: usize,
    val_off: usize,
}

impl EffConKLayout {
    fn unpack(buf: &[Real]) -> Self {
        let nv = idx(packed_read_i32(buf, 0));
        let nnz = idx(packed_read_i32(buf, 1));
        let n_r_max = idx(packed_read_i32(buf, 2));
        let n_r_con = idx(packed_read_i32(buf, 3));
        let ngroup = idx(packed_read_i32(buf, 4));
        let nbundle = idx(packed_read_i32(buf, 5));
        let rownnz_off = EFF_CONK_HDRINTS;
        let rowadr_off = rownnz_off + nv;
        let colind_off = rowadr_off + nv;
        let grp_adr_off = colind_off + nnz;
        let grp_con_off = grp_adr_off + ngroup + 1;
        let val_off = EFF_HDR + eff_con_k_pack_nums(nv, nnz, ngroup, nbundle);
        Self {
            nv,
            nnz,
            n_r_max,
            n_r_con,
            ngroup,
            rownnz_off,
            rowadr_off,
            colind_off,
            grp_adr_off,
            grp_con_off,
            val_off,
        }
    }
}

#[inline]
const fn eff_con_k_pack_nums(nv: usize, nnz: usize, ngroup: usize, nbundle: usize) -> usize {
    let ints = EFF_CONK_HDRINTS + 2 * nv + nnz + (ngroup + 1) + 2 * nbundle;
    packed_num_slots(ints)
}

#[inline]
fn eff_con_k_reserved(data: &MjData) -> bool {
    data.nefmconK > 0 && !data.efm_conK.is_empty() && data.efm_conK[0] > 0.0
}

/// Advance past one passive-contact row bundle sharing identical `colind` (`effConKNextBundle`).
fn eff_con_k_next_bundle(ind: &[i32], nefmcon: usize, adr: usize) -> (usize, usize) {
    let nnz = idx(ind[adr]);
    let tag = ind[adr + 1];
    let col = &ind[adr + 2..adr + 2 + nnz];
    let mut nrows = 1_usize;
    let mut next = adr + 2 + nnz;
    if tag >= 0 {
        while next < nefmcon
            && ind[next + 1] == !tag
            && nrows < 3
            && idx(ind[next]) == nnz
            && ind[next + 2..next + 2 + nnz] == *col
        {
            nrows += 1;
            next += 2 + nnz;
        }
    } else if next < nefmcon
        && ind[next + 1] == tag
        && idx(ind[next]) == nnz
        && ind[next + 2..next + 2 + nnz] == *col
    {
        nrows += 1;
        next += 2 + nnz;
    }
    (next, nrows)
}

/// FNV-1a hash of a sorted `colind` slice with avalanche finalizer (`effConKHash`).
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn eff_con_k_hash(col: &[i32]) -> u32 {
    let mut h = 0x811c_9dc5_u32 ^ (col.len() as u32);
    for &c in col {
        h ^= c as u32;
        h = h.wrapping_mul(16_777_619_u32);
    }
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d_u32);
    h ^= h >> 12;
    h
}

/// Group passive contacts with identical `DoF` supports, construct their lower-triangular + diagonal
/// `CSR` pattern, and reserve `data.efm_conK` on the persistent arena (`effConKReserveFrac`).
fn eff_con_k_reserve_frac(
    model: &MjModel,
    data: &mut MjData,
    frac_shift: u32,
    sc: &mut ConKReserveScratch,
) {
    let nv = mjsize_usize(model.nv);
    let nefmcon = idx(data.nefmcon);
    if nefmcon == 0 || nv == 0 {
        return;
    }

    let mut nbundle = 0_usize;
    let mut n_r_max = 0_i32;
    {
        let ind = &data.efm_con_ind;
        let mut adr = 0_usize;
        while adr < nefmcon {
            let nnz = idx(ind[adr]);
            let (next, nrows) = eff_con_k_next_bundle(ind, nefmcon, adr);
            if nnz > 0 {
                nbundle += 1;
                let prod = i32::try_from(nrows.saturating_mul(nnz)).unwrap_or(i32::MAX);
                n_r_max = n_r_max.saturating_add(prod);
            }
            adr = next;
        }
    }
    if nbundle == 0 {
        return;
    }

    let mut htsize = EFF_HT_INIT;
    while htsize < 2 * nbundle && htsize <= EFF_HT_MAX {
        htsize <<= 1;
    }
    let hash_bytes = c_stack_frame_bytes() + 5 * eff_int_bytes(nbundle) + eff_int_bytes(htsize);
    if htsize < 2 * nbundle || data.arena.bytes_available() < hash_bytes {
        return;
    }

    let mark = stack_mark(&mut data.arena);
    stack_account::<i32>(&mut data.arena, nbundle.max(1));
    stack_account::<i32>(&mut data.arena, nbundle.max(1));
    stack_account::<i32>(&mut data.arena, nbundle.max(1));
    stack_account::<i32>(&mut data.arena, nbundle.max(1));
    stack_account::<i32>(&mut data.arena, nbundle.max(1));
    stack_account::<i32>(&mut data.arena, htsize.max(1));

    reuse_zero(&mut sc.b_adr, nbundle);
    reuse_zero(&mut sc.b_nrows, nbundle);
    reuse_zero(&mut sc.b_gid, nbundle);
    reuse_zero(&mut sc.grp_rep, nbundle);
    reuse_zero(&mut sc.grp_cnt, nbundle);
    reuse_fill(&mut sc.ht_grp, htsize, -1_i32);
    let b_adr = &mut sc.b_adr;
    let b_nrows = &mut sc.b_nrows;
    let b_gid = &mut sc.b_gid;
    let grp_rep = &mut sc.grp_rep;
    let grp_cnt = &mut sc.grp_cnt;
    let ht_grp = &mut sc.ht_grp;

    let htmask = htsize - 1;
    let mut ngroup = 0_usize;
    let mut bi = 0_usize;
    let mut n_g_nnz = 0_usize;
    {
        let ind = &data.efm_con_ind;
        let mut adr = 0_usize;
        while adr < nefmcon {
            let nnz = idx(ind[adr]);
            let (next, nrows) = eff_con_k_next_bundle(ind, nefmcon, adr);
            if nnz > 0 {
                let col = &ind[adr + 2..adr + 2 + nnz];
                let mut slot = (eff_con_k_hash(col) as usize) & htmask;
                let mut g_opt: Option<usize> = None;
                while ht_grp[slot] >= 0 {
                    let cand = idx(ht_grp[slot]);
                    let radr = idx(b_adr[idx(grp_rep[cand])]);
                    if idx(ind[radr]) == nnz && ind[radr + 2..radr + 2 + nnz] == *col {
                        g_opt = Some(cand);
                        break;
                    }
                    slot = (slot + 1) & htmask;
                }
                let g = if let Some(existing) = g_opt {
                    existing
                } else {
                    let new_g = ngroup;
                    ngroup += 1;
                    ht_grp[slot] = to_i32(new_g);
                    grp_rep[new_g] = to_i32(bi);
                    grp_cnt[new_g] = 0;
                    n_g_nnz += nnz;
                    new_g
                };
                b_adr[bi] = to_i32(adr);
                b_nrows[bi] = to_i32(nrows);
                b_gid[bi] = to_i32(g);
                grp_cnt[g] += 1;
                bi += 1;
            }
            adr = next;
        }
    }

    let phase2 = eff_int_bytes(ngroup + 1)
        + eff_int_bytes(2 * nbundle)
        + 3 * eff_int_bytes(nv)
        + eff_int_bytes(nv + 1)
        + eff_int_bytes(n_g_nnz);
    if data.arena.bytes_available() < phase2 {
        stack_free(&mut data.arena, mark);
        return;
    }

    stack_account::<i32>(&mut data.arena, (ngroup + 1).max(1));
    stack_account::<i32>(&mut data.arena, (2 * nbundle).max(1));
    stack_account::<i32>(&mut data.arena, nv.max(1));
    stack_account::<i32>(&mut data.arena, (nv + 1).max(1));
    stack_account::<i32>(&mut data.arena, n_g_nnz.max(1));
    stack_account::<i32>(&mut data.arena, nv.max(1));
    stack_account::<i32>(&mut data.arena, nv.max(1));

    reuse_zero(&mut sc.g_adr, ngroup + 1);
    reuse_zero(&mut sc.g_con, 2 * nbundle);
    reuse_zero(&mut sc.gt_rownnz, nv);
    reuse_zero(&mut sc.gt_rowadr, nv + 1);
    reuse_zero(&mut sc.gt_gid, n_g_nnz);
    reuse_zero(&mut sc.rownnz, nv);
    reuse_fill(&mut sc.marker, nv, -1_i32);
    let g_adr = &mut sc.g_adr;
    let g_con = &mut sc.g_con;
    let gt_rownnz = &mut sc.gt_rownnz;
    let gt_rowadr = &mut sc.gt_rowadr;
    let gt_gid = &mut sc.gt_gid;
    let rownnz = &mut sc.rownnz;
    let marker = &mut sc.marker;

    g_adr[0] = 0;
    for g in 0..ngroup {
        g_adr[g + 1] = g_adr[g] + grp_cnt[g];
        grp_cnt[g] = g_adr[g];
    }
    for b in 0..nbundle {
        let gid = idx(b_gid[b]);
        let dst = idx(grp_cnt[gid]);
        grp_cnt[gid] += 1;
        g_con[2 * dst] = b_adr[b];
        g_con[2 * dst + 1] = b_nrows[b];
    }

    let nnz_tot: u64 = {
        let ind = &data.efm_con_ind;
        for g in 0..ngroup {
            let radr = idx(g_con[2 * idx(g_adr[g])]);
            let glen = idx(ind[radr]);
            let gcol = &ind[radr + 2..radr + 2 + glen];
            for &c in gcol {
                gt_rownnz[idx(c)] += 1;
            }
        }
        let mut tadr = 0_i32;
        for i in 0..nv {
            gt_rowadr[i] = tadr;
            tadr += gt_rownnz[i];
            gt_rownnz[i] = 0;
            marker[i] = -1;
        }
        gt_rowadr[nv] = tadr;
        for g in 0..ngroup {
            let radr = idx(g_con[2 * idx(g_adr[g])]);
            let glen = idx(ind[radr]);
            let gcol = &ind[radr + 2..radr + 2 + glen];
            for &c in gcol {
                let r = idx(c);
                let pos = idx(gt_rowadr[r] + gt_rownnz[r]);
                gt_rownnz[r] += 1;
                gt_gid[pos] = to_i32(g);
            }
        }

        let mut total = 0_u64;
        for i in 0..nv {
            let i_i32 = to_i32(i);
            let mut cnt = 0_i32;
            for k in idx(gt_rowadr[i])..idx(gt_rowadr[i + 1]) {
                let radr = idx(g_con[2 * idx(g_adr[idx(gt_gid[k])])]);
                let glen = idx(ind[radr]);
                let gcol = &ind[radr + 2..radr + 2 + glen];
                for &lc in gcol {
                    if lc > i_i32 {
                        break;
                    }
                    let lcu = idx(lc);
                    if marker[lcu] != i_i32 {
                        marker[lcu] = i_i32;
                        cnt += 1;
                    }
                }
            }
            rownnz[i] = cnt;
            total += u64::try_from(cnt).unwrap_or(0);
        }
        total
    };

    let budget = data.arena.bytes_available() >> frac_shift;
    let max_i32_u64 = i32::MAX as u64;
    if nnz_tot == 0 || nnz_tot > max_i32_u64 || nnz_tot > ((budget / size_of::<Real>()) as u64) {
        stack_free(&mut data.arena, mark);
        return;
    }
    let nnz = usize::try_from(nnz_tot).unwrap_or(0);
    let npack = eff_con_k_pack_nums(nv, nnz, ngroup, nbundle);
    let tail = EFF_HDR + npack + nnz;
    if (tail as u64) > max_i32_u64
        || tail > budget / size_of::<Real>()
        || eff_num_bytes(tail) > budget
    {
        stack_free(&mut data.arena, mark);
        return;
    }

    efm_alloc(&mut data.arena, &mut data.efm_conK, tail);
    data.efm_conK[0] = EFF_CONK_PENDING;
    if npack > 0 {
        data.efm_conK[EFF_HDR + npack - 1] = 0.0;
    }
    packed_write_i32(&mut data.efm_conK, 0, to_i32(nv));
    packed_write_i32(&mut data.efm_conK, 1, to_i32(nnz));
    packed_write_i32(&mut data.efm_conK, 2, n_r_max);
    packed_write_i32(&mut data.efm_conK, 3, 0);
    packed_write_i32(&mut data.efm_conK, 4, to_i32(ngroup));
    packed_write_i32(&mut data.efm_conK, 5, to_i32(nbundle));
    data.nefmconK = to_i32(tail);

    let ck = EffConKLayout::unpack(&data.efm_conK);
    packed_write_slice(&mut data.efm_conK, ck.rownnz_off, rownnz);
    reuse_zero(&mut sc.rowadr, nv);
    let rowadr = &mut sc.rowadr;
    let mut running = 0_i32;
    for i in 0..nv {
        rowadr[i] = running;
        running += rownnz[i];
        marker[i] = -1;
    }
    packed_write_slice(&mut data.efm_conK, ck.rowadr_off, rowadr);
    packed_write_slice(&mut data.efm_conK, ck.grp_adr_off, g_adr);
    packed_write_slice(&mut data.efm_conK, ck.grp_con_off, g_con);

    reuse_zero(&mut sc.colind, nnz);
    let colind = &mut sc.colind;
    {
        let ind = &data.efm_con_ind;
        for i in 0..nv {
            let i_i32 = to_i32(i);
            let start = idx(rowadr[i]);
            let mut pos = start;
            for k in idx(gt_rowadr[i])..idx(gt_rowadr[i + 1]) {
                let radr = idx(g_con[2 * idx(g_adr[idx(gt_gid[k])])]);
                let glen = idx(ind[radr]);
                let gcol = &ind[radr + 2..radr + 2 + glen];
                for &lc in gcol {
                    if lc > i_i32 {
                        break;
                    }
                    let lcu = idx(lc);
                    if marker[lcu] != i_i32 {
                        marker[lcu] = i_i32;
                        colind[pos] = lc;
                        pos += 1;
                    }
                }
            }
            insertion_sort_int(&mut colind[start..pos]);
        }
    }
    packed_write_slice(&mut data.efm_conK, ck.colind_off, colind);

    stack_free(&mut data.arena, mark);
}

#[inline]
fn eff_con_k_reserve(model: &MjModel, data: &mut MjData, sc: &mut ConKReserveScratch) {
    eff_con_k_reserve_frac(model, data, 1, sc);
}

/// Build the aggregated passive-contact lower-triangular `CSR` (`data.efm_conK`) on the caller's
/// scratch stack frame without growing `data.arena.parena` (`mj_effConKReserveStack`).
pub fn eff_con_k_reserve_stack(model: &MjModel, data: &mut MjData) {
    data.efm_conK.clear();
    data.nefmconK = 0;
    if data.nefmcon <= 0 || model.nv <= 0 {
        return;
    }
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        let saved_parena = data.arena.parena();
        eff_con_k_reserve_frac(model, data, 2, &mut sc.con_k_res);
        if !eff_con_k_reserved(data) {
            return;
        }
        let tail = idx(data.nefmconK);
        let budget = data.arena.bytes_available() >> 1;
        if tail > budget / size_of::<Real>() || eff_num_bytes(tail) > budget {
            data.efm_conK.clear();
            data.nefmconK = 0;
            data.arena.truncate_arena(saved_parena);
            return;
        }
        stack_account::<Real>(&mut data.arena, tail);
        data.arena.truncate_arena(saved_parena);
    });
}

/// Collect active rows (`scale > 0`) of one contact bundle into `(s, r_offs)` (`effConKActiveRows`).
#[inline]
fn eff_con_k_active_rows(
    val: &[Real],
    adr: usize,
    nrows: usize,
    len: usize,
    s: &mut [Real; 3],
    r_offs: &mut [usize; 3],
    n_r_con: &mut i32,
) -> usize {
    let mut na = 0_usize;
    let mut off = adr;
    let len_i32 = to_i32(len);
    for _ in 0..nrows {
        if val[off] > 0.0 {
            s[na] = val[off];
            r_offs[na] = off + 2;
            na += 1;
            *n_r_con += len_i32;
        }
        off += 2 + len;
    }
    na
}

/// Scatter one passive-contact bundle directly into `ck_val` without scratch allocation (`effConKScatterBundle`).
fn eff_con_k_scatter_bundle(
    meta: &[Real],
    ck: &EffConKLayout,
    ck_val: &mut [Real],
    gcol: &[i32],
    len: usize,
    val: &[Real],
    adr: usize,
    nrows: usize,
    n_r_con: &mut i32,
) {
    let mut s = [0.0 as Real; 3];
    let mut r_offs = [0_usize; 3];
    let na = eff_con_k_active_rows(val, adr, nrows, len, &mut s, &mut r_offs, n_r_con);
    if na == 0 {
        return;
    }
    let r0 = &val[r_offs[0]..r_offs[0] + len];
    let r1 = if na > 1 {
        &val[r_offs[1]..r_offs[1] + len]
    } else {
        &[]
    };
    let r2 = if na > 2 {
        &val[r_offs[2]..r_offs[2] + len]
    } else {
        &[]
    };

    for p in 0..len {
        let row = idx(gcol[p]);
        let row_start = idx(packed_read_i32(meta, ck.rowadr_off + row));
        let a0 = s[0] * r0[p];
        let a1 = if na > 1 { s[1] * r1[p] } else { 0.0 };
        let a2 = if na > 2 { s[2] * r2[p] } else { 0.0 };
        let mut k = 0_usize;
        for q in 0..=p {
            let target = gcol[q];
            while packed_read_i32(meta, ck.colind_off + row_start + k) < target {
                k += 1;
            }
            let mut sum = a0 * r0[q];
            if na > 1 {
                sum += a1 * r1[q];
            }
            if na > 2 {
                sum += a2 * r2[q];
            }
            ck_val[row_start + k] += sum;
            k += 1;
        }
    }
}

/// Populate `data.efm_conK` numeric values from current scales in `data.efm_con_val` (`effConKFill`).
fn eff_con_k_fill(data: &mut MjData, b_tri_buf: &mut Vec<Real>) {
    let ck = EffConKLayout::unpack(&data.efm_conK);
    let mut n_r_con = 0_i32;

    {
        let (meta, val_tail) = data.efm_conK.split_at_mut(ck.val_off);
        let ck_val = &mut val_tail[..ck.nnz];
        zero(ck_val);

        for g in 0..ck.ngroup {
            let b0 = idx(packed_read_i32(meta, ck.grp_adr_off + g));
            let b1 = idx(packed_read_i32(meta, ck.grp_adr_off + g + 1));
            let g_cnt = b1 - b0;
            let rep_adr = idx(packed_read_i32(meta, ck.grp_con_off + 2 * b0));
            let len = idx(data.efm_con_ind[rep_adr]);
            let ntri = len * (len + 1) / 2;

            if g_cnt == 1
                || ntri > (i32::MAX as usize)
                || data.arena.bytes_available() < c_stack_frame_bytes() + eff_num_bytes(ntri)
            {
                let gcol = &data.efm_con_ind[rep_adr + 2..rep_adr + 2 + len];
                let val = &data.efm_con_val;
                for b in b0..b1 {
                    let badr = idx(packed_read_i32(meta, ck.grp_con_off + 2 * b));
                    let bnrows = idx(packed_read_i32(meta, ck.grp_con_off + 2 * b + 1));
                    eff_con_k_scatter_bundle(
                        meta,
                        &ck,
                        ck_val,
                        gcol,
                        len,
                        val,
                        badr,
                        bnrows,
                        &mut n_r_con,
                    );
                }
                continue;
            }

            let mark = stack_mark(&mut data.arena);
            stack_account::<Real>(&mut data.arena, ntri);
            reuse_zero(b_tri_buf, ntri);
            let b_tri = b_tri_buf.as_mut_slice();
            {
                let val = &data.efm_con_val;
                for b in b0..b1 {
                    let badr = idx(packed_read_i32(meta, ck.grp_con_off + 2 * b));
                    let bnrows = idx(packed_read_i32(meta, ck.grp_con_off + 2 * b + 1));
                    let mut s = [0.0 as Real; 3];
                    let mut r_offs = [0_usize; 3];
                    let na = eff_con_k_active_rows(
                        val,
                        badr,
                        bnrows,
                        len,
                        &mut s,
                        &mut r_offs,
                        &mut n_r_con,
                    );
                    if na == 0 {
                        continue;
                    }
                    let r0 = &val[r_offs[0]..r_offs[0] + len];
                    for p in 0..len {
                        let a0 = s[0] * r0[p];
                        let brow_start = p * (p + 1) / 2;
                        let brow = &mut b_tri[brow_start..=brow_start + p];
                        if na == 3 {
                            let r1 = &val[r_offs[1]..r_offs[1] + len];
                            let r2 = &val[r_offs[2]..r_offs[2] + len];
                            let a1 = s[1] * r1[p];
                            let a2 = s[2] * r2[p];
                            for q in 0..=p {
                                brow[q] += a0 * r0[q] + a1 * r1[q] + a2 * r2[q];
                            }
                        } else if na == 2 {
                            let r1 = &val[r_offs[1]..r_offs[1] + len];
                            let a1 = s[1] * r1[p];
                            for q in 0..=p {
                                brow[q] += a0 * r0[q] + a1 * r1[q];
                            }
                        } else {
                            for q in 0..=p {
                                brow[q] += a0 * r0[q];
                            }
                        }
                    }
                }
            }
            {
                let gcol = &data.efm_con_ind[rep_adr + 2..rep_adr + 2 + len];
                for p in 0..len {
                    let row = idx(gcol[p]);
                    let row_start = idx(packed_read_i32(meta, ck.rowadr_off + row));
                    let brow_start = p * (p + 1) / 2;
                    let brow = &b_tri[brow_start..=brow_start + p];
                    let mut k = 0_usize;
                    for q in 0..=p {
                        let target = gcol[q];
                        while packed_read_i32(meta, ck.colind_off + row_start + k) < target {
                            k += 1;
                        }
                        ck_val[row_start + k] += brow[q];
                        k += 1;
                    }
                }
            }
            stack_free(&mut data.arena, mark);
        }
    }

    packed_write_i32(&mut data.efm_conK, 3, n_r_con);
    data.efm_conK[0] = EFF_CONK_READY;
}

/// Populate `data.efm_conK` numeric values if currently pending (`effConKEnsure`).
#[inline]
#[allow(clippy::float_cmp)]
fn eff_con_k_ensure(data: &mut MjData, b_tri_buf: &mut Vec<Real>) {
    if !eff_con_k_reserved(data) || data.efm_conK[0] != EFF_CONK_PENDING {
        return;
    }
    eff_con_k_fill(data, b_tri_buf);
}

/// Pre-fill the aggregated passive-contact `CSR` (`data.efm_conK`) single-threaded before island
/// solves read it (`mj_effEnsureConK`).
#[inline]
#[allow(clippy::float_cmp)]
pub fn eff_ensure_con_k(data: &mut MjData) {
    if data.nefc > 0 && eff_con_k_reserved(data) && data.efm_conK[0] == EFF_CONK_PENDING {
        with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
            eff_con_k_ensure(data, &mut sc.con_k_btri);
        });
    }
}

#[inline]
#[allow(clippy::float_cmp)]
fn eff_con_k_ready(data: &mut MjData, b_tri_buf: &mut Vec<Real>) -> Option<EffConKLayout> {
    if !eff_con_k_reserved(data) {
        return None;
    }
    eff_con_k_ensure(data, b_tri_buf);
    if data.efm_conK[0] != EFF_CONK_READY {
        return None;
    }
    Some(EffConKLayout::unpack(&data.efm_conK))
}

#[inline]
fn eff_con_k_island_empty(data: &MjData, ck: &EffConKLayout, island: usize) -> bool {
    let nv = idx(data.island_nv[island]);
    let idofadr = idx(data.island_idofadr[island]);
    let idof2dof = &data.map_idof2dof[idofadr..idofadr + nv];
    for &dof in idof2dof {
        if packed_read_i32(&data.efm_conK, ck.rownnz_off + idx(dof)) != 0 {
            return false;
        }
    }
    true
}

/// Apply aggregated passive-contact `CSR` `res += K_con * vec` when beneficial (`effConKMulAdd`).
#[allow(clippy::float_cmp)]
fn eff_con_k_mul_add(
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    island: Option<usize>,
    b_tri_buf: &mut Vec<Real>,
) -> bool {
    if !eff_con_k_reserved(data) {
        return false;
    }
    let mut ck = EffConKLayout::unpack(&data.efm_conK);
    if data.efm_conK[0] == EFF_CONK_PENDING {
        if let Some(isl) = island
            && eff_con_k_island_empty(data, &ck, isl)
        {
            return true;
        }
        if ck.nnz >= ck.n_r_max {
            return false;
        }
        eff_con_k_fill(data, b_tri_buf);
        ck = EffConKLayout::unpack(&data.efm_conK);
    }
    if data.efm_conK[0] != EFF_CONK_READY || ck.nnz >= ck.n_r_con {
        return island.is_some_and(|isl| eff_con_k_island_empty(data, &ck, isl));
    }

    let buf = &data.efm_conK;
    let ck_val = &buf[ck.val_off..ck.val_off + ck.nnz];
    if let Some(isl) = island {
        let nv = idx(data.island_nv[isl]);
        let idofadr_i32 = data.island_idofadr[isl];
        let idofadr = idx(idofadr_i32);
        let idof2dof = &data.map_idof2dof[idofadr..idofadr + nv];
        for k in 0..nv {
            let i = idx(idof2dof[k]);
            let nnz = idx(packed_read_i32(buf, ck.rownnz_off + i));
            if nnz == 0 {
                continue;
            }
            let start = idx(packed_read_i32(buf, ck.rowadr_off + i));
            let last = start + nnz - 1;
            let vk = vec[k];
            let mut acc = ck_val[last] * vk;
            for a in start..last {
                let col = idx(packed_read_i32(buf, ck.colind_off + a));
                let kc = idx(data.map_dof2idof[col] - idofadr_i32);
                let k_val = ck_val[a];
                acc += k_val * vec[kc];
                res[kc] += k_val * vk;
            }
            res[k] += acc;
        }
    } else {
        for i in 0..ck.nv {
            let nnz = idx(packed_read_i32(buf, ck.rownnz_off + i));
            if nnz == 0 {
                continue;
            }
            let start = idx(packed_read_i32(buf, ck.rowadr_off + i));
            let last = start + nnz - 1;
            let vi = vec[i];
            let mut acc = ck_val[last] * vi;
            for a in start..last {
                let c = idx(packed_read_i32(buf, ck.colind_off + a));
                let k_val = ck_val[a];
                acc += k_val * vec[c];
                res[c] += k_val * vi;
            }
            res[i] += acc;
        }
    }
    true
}

// ------------------------------ Global effective-metric product `res += B * vec` ------------------------------

#[inline]
#[allow(clippy::float_cmp)]
fn eff_mul_add_rank1(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    flg_contact: bool,
    b_tri_buf: &mut Vec<Real>,
) {
    let mut it = EffRank1Iter::default();
    while let Some(e) = eff_rank1_next(model, data, &mut it, false) {
        let ci = e.colind();
        let rv = e.val();
        let mut dot_val: Real = 0.0;
        for j in 0..e.nnz {
            dot_val += rv[j] * vec[idx(ci[j])];
        }
        dot_val *= e.scale;
        for j in 0..e.nnz {
            res[idx(ci[j])] += dot_val * rv[j];
        }
    }

    if flg_contact && data.nefmcon > 0 {
        if eff_con_k_mul_add(data, res, vec, None, b_tri_buf) {
            return;
        }
        let nefmcon = idx(data.nefmcon);
        let ind = &data.efm_con_ind;
        let val = &data.efm_con_val;
        let mut adr = 0_usize;
        while adr < nefmcon {
            let nnz = idx(ind[adr]);
            let s = val[adr];
            let ci = &ind[adr + 2..adr + 2 + nnz];
            let rv = &val[adr + 2..adr + 2 + nnz];
            adr += 2 + nnz;
            if s == 0.0 || nnz == 0 {
                continue;
            }
            let mut dot_val: Real = 0.0;
            for j in 0..nnz {
                dot_val += rv[j] * vec[idx(ci[j])];
            }
            dot_val *= s;
            for j in 0..nnz {
                res[idx(ci[j])] += dot_val * rv[j];
            }
        }
    }
}

fn eff_mul_add_matrix_free(model: &MjModel, data: &mut MjData, res: &mut [Real], vec: &[Real]) {
    let h = model.opt.timestep;
    let s1 = if model_disabled(model, DisableFlags::SPRING) {
        0.0
    } else {
        h * h
    };
    let s2 = if model_disabled(model, DisableFlags::DAMPER) {
        0.0
    } else {
        h
    };
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if model.flex_interp[f] > 0 || model.flex_rigid[f] {
            continue;
        }
        if model.flex_interp[f] == 0 && model.flex_dim[f] == 1 && model.flex_bendingadr[f] < 0 {
            continue;
        }
        if data.nefmK == 0 || !flex_simple(model, f) {
            flex_bend_mul_range(model, data, res, vec, s1, s2, f, f + 1);
            flex_stretch_mul_range(model, data, res, vec, s1, s2, f, f + 1);
        }
    }
    if data.nefmK == 0 || !flex_interp_assemblable(model) {
        let krot = core::mem::take(&mut data.flexelem_krot);
        let krot_opt = (!krot.is_empty()).then_some(krot.as_slice());
        flex_interp_mul(model, data, res, vec, -s1, -s2, krot_opt);
        data.flexelem_krot = krot;
    }
}

fn eff_mul_add_inner(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    flg_contact: bool,
    b_tri_buf: &mut Vec<Real>,
) {
    let nv = mjsize_usize(model.nv);
    if !data.efm_diag.is_empty() {
        let diag = &data.efm_diag;
        for i in 0..nv {
            res[i] += diag[i] * vec[i];
        }
    }

    if !data.efm_fluid.is_empty() {
        let fluid = &data.efm_fluid;
        for i in 0..nv {
            let start = idx(model.M_rowadr[i]);
            let diag = start + idx(model.M_rownnz[i]) - 1;
            let xi = vec[i];
            let mut acc = fluid[diag] * xi;
            for a in start..diag {
                let c = idx(model.M_colind[a]);
                let f_val = fluid[a];
                acc += f_val * vec[c];
                res[c] += f_val * xi;
            }
            res[i] += acc;
        }
    }

    eff_mul_add_rank1(model, data, res, vec, flg_contact, b_tri_buf);

    let gen_csr = efm_general_csr(data);
    if data.nefmK > 0 && data.nefmdof > 0 && !gen_csr {
        let dofid = &data.efm_dofid;
        let rowadr = &data.efm_K_rowadr;
        let rownnz = &data.efm_K_rownnz;
        let colind = &data.efm_K_colind;
        let val = &data.efm_K_val;
        let nb = idx(data.nefmdof);
        for k in 0..nb {
            let i = idx(dofid[k]);
            let ra0 = idx(rowadr[i]);
            let ra1 = idx(rowadr[i + 1]);
            let ra2 = idx(rowadr[i + 2]);
            let nnz = idx(rownnz[i]);
            let v0 = &val[ra0..ra0 + nnz];
            let v1 = &val[ra1..ra1 + nnz];
            let v2 = &val[ra2..ra2 + nnz];
            let ci = &colind[ra0..ra0 + nnz];
            let mut r0: Real = 0.0;
            let mut r1: Real = 0.0;
            let mut r2: Real = 0.0;
            let mut j = 0_usize;
            while j < nnz {
                let c = idx(ci[j]);
                let (x0, x1, x2) = (vec[c], vec[c + 1], vec[c + 2]);
                r0 += v0[j] * x0 + v0[j + 1] * x1 + v0[j + 2] * x2;
                r1 += v1[j] * x0 + v1[j + 1] * x1 + v1[j + 2] * x2;
                r2 += v2[j] * x0 + v2[j + 1] * x1 + v2[j + 2] * x2;
                j += 3;
            }
            res[i] += r0;
            res[i + 1] += r1;
            res[i + 2] += r2;
        }
    } else if data.nefmK > 0 {
        for i in 0..nv {
            let nnz = idx(data.efm_K_rownnz[i]);
            if nnz == 0 {
                continue;
            }
            let adr = idx(data.efm_K_rowadr[i]);
            res[i] += dot_sparse(
                &data.efm_K_val[adr..adr + nnz],
                vec,
                nnz,
                &data.efm_K_colind[adr..adr + nnz],
            );
        }
    }

    if !gen_csr && !eff_no_matrix_free(data) {
        eff_mul_add_matrix_free(model, data, res, vec);
    }
}

/// Accumulate `res += B * vec` for the stiffness/damping portion `B` of the effective metric (`mj_effMulAdd`).
///
/// The caller supplies the `M * vec` inertia part separately; `flg_contact` includes the passive
/// flex-contact class (`efm_conK` or raw `efm_con_*` rows).
pub fn eff_mul_add(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    flg_contact: bool,
) {
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        eff_mul_add_inner(model, data, res, vec, flg_contact, &mut sc.con_k_btri);
    });
}

// ------------------------------ `3x3`-blocked sparse Cholesky ordering & factor ------------------------------

/// Count (when `dofid` is `None`) or populate `dofid` with starting `DoF` indices of covered
/// 3-`DoF` vertex triples whose `rownnz[i] != 0` (`effCoveredBlocks`).
fn eff_covered_blocks(
    model: &MjModel,
    nv: usize,
    rownnz: &[i32],
    mut dofid: Option<&mut [i32]>,
) -> usize {
    let mut nb = 0_usize;
    let mut i = 0_usize;
    while i < nv {
        if rownnz[i] != 0 && eff_simple_triple(model, i) {
            if let Some(ref mut out) = dofid {
                out[nb] = to_i32(i);
            }
            nb += 1;
            i += 3;
        } else {
            i += 1;
        }
    }
    nb
}

/// Map each `DoF` in `0..nv` to its covered triple index in `0..nb`, or `-1` if uncovered (`effCovered`).
#[inline]
fn eff_covered(nv: usize, nb: usize, dofid: &[i32], cov: &mut [i32]) {
    cov[..nv].fill(-1);
    for k in 0..nb {
        let base = idx(dofid[k]);
        let k_i32 = to_i32(k);
        cov[base] = k_i32;
        cov[base + 1] = k_i32;
        cov[base + 2] = k_i32;
    }
}

/// Greedy minimum-degree ordering on either `(kadr/knbr + eadr/enbr)` or `(madr/mcnt/mnbr)` (`effCholMinDegree`).
fn eff_chol_min_degree(
    arena: &mut Arena,
    nb: usize,
    k_graph: Option<(&[i32], &[i32])>,
    e_graph: (&[i32], &[i32]),
    m_graph: Option<(&[i32], &[i32], &[i32])>,
    perm: &mut [i32],
    adj_buf: &mut Vec<u64>,
    nz_bits_buf: &mut Vec<u64>,
    scratch_buf: &mut Vec<i32>,
) {
    let words = nb.div_ceil(64);
    stack_account::<u64>(arena, (nb * words).max(1));
    stack_account::<u64>(arena, words.max(1));
    stack_account::<i32>(arena, (5 * nb + words).max(1));

    reuse_zero(adj_buf, nb * words);
    reuse_zero(nz_bits_buf, words.max(1));
    reuse_zero(scratch_buf, 5 * nb + words);
    let adj = adj_buf.as_mut_slice();
    let nz_bits = nz_bits_buf.as_mut_slice();
    let scratch = scratch_buf.as_mut_slice();

    for k in 0..nb {
        if let Some((kadr, knbr)) = k_graph {
            for j in idx(kadr[k])..idx(kadr[k + 1]) {
                let q = idx(knbr[j]);
                adj[k * words + (q >> 6)] |= 1_u64 << (q & 63);
                adj[q * words + (k >> 6)] |= 1_u64 << (k & 63);
            }
            let (eadr, enbr) = e_graph;
            for j in idx(eadr[k])..idx(eadr[k + 1]) {
                let q = idx(enbr[j]);
                adj[k * words + (q >> 6)] |= 1_u64 << (q & 63);
                adj[q * words + (k >> 6)] |= 1_u64 << (k & 63);
            }
        } else if let Some((madr, mcnt, mnbr)) = m_graph {
            let start = idx(madr[k]);
            let end = start + idx(mcnt[k]);
            for &q_raw in &mnbr[start..end] {
                let q = idx(q_raw);
                adj[k * words + (q >> 6)] |= 1_u64 << (q & 63);
                adj[q * words + (k >> 6)] |= 1_u64 << (k & 63);
            }
        }
    }

    min_degree(perm, adj, nb, scratch, nz_bits);
}

/// Count or collect unordered covered-vertex block pairs coupled by fully-covered passive flex
/// contacts (`effCholContactPairs`).
fn eff_chol_contact_pairs(
    model: &MjModel,
    data: &MjData,
    blk: &[i32],
    nb: usize,
    vmark: &mut [i32],
    vlist: &mut [i32],
    mut cpair: Option<&mut [i32]>,
) -> usize {
    let mut np = 0_usize;
    let mut last_conid = -1_i32;
    let sparse_mode = is_sparse(model);
    vmark[..nb].fill(-1);

    let nefmcon = idx(data.nefmcon);
    let mut adr = 0_usize;
    let mut cid = 0_i32;
    while adr < nefmcon {
        let nnz = idx(data.efm_con_ind[adr]);
        let tag = data.efm_con_ind[adr + 1];
        let scale = data.efm_con_val[adr];
        let ci = &data.efm_con_ind[adr + 2..adr + 2 + nnz];
        adr += 2 + nnz;
        if scale <= 0.0 {
            cid += 1;
            continue;
        }
        if sparse_mode && tag < 0 && last_conid >= 0 && tag == !last_conid {
            cid += 1;
            continue;
        }
        let mut mvert = 0_usize;
        let mut all_cov = true;
        for &dof in ci {
            let k_raw = blk[idx(dof)];
            if k_raw < 0 {
                all_cov = false;
                break;
            }
            let k = idx(k_raw);
            if vmark[k] != cid {
                vmark[k] = cid;
                vlist[mvert] = k_raw;
                mvert += 1;
            }
        }
        if !all_cov {
            if tag >= 0 {
                last_conid = -1;
            }
            cid += 1;
            continue;
        }
        if tag >= 0 {
            last_conid = tag;
        }
        if let Some(ref mut out) = cpair {
            for u in 0..mvert {
                for v in (u + 1)..mvert {
                    out[2 * np] = vlist[u];
                    out[2 * np + 1] = vlist[v];
                    np += 1;
                }
            }
        } else {
            np += mvert * mvert.saturating_sub(1) / 2;
        }
        cid += 1;
    }

    np
}

#[inline]
fn eff_allow(amark: &mut [i32], eadr: &[i32], enbr: &[i32], k: usize) {
    let k_i32 = to_i32(k);
    for j in idx(eadr[k])..idx(eadr[k + 1]) {
        amark[idx(enbr[j])] = k_i32;
    }
}

#[inline]
fn eff_allowed(amark: &[i32], ne: usize, k: usize, q: usize) -> bool {
    ne == 0 || amark[q] == to_i32(k)
}

#[inline]
fn eff_chol_cage_flap_bytes(model: &MjModel, f: usize) -> usize {
    let nce = flex_cage_elem_num(model, f);
    let ncg = flex_cage_edge_num(model, f);
    let nn = idx(model.flex_nodenum[f]);
    let frame = c_stack_frame_bytes();
    let topo = frame + eff_int_bytes(3 * nce) + 2 * eff_int_bytes(2 * ncg);
    let tail = (frame + eff_int_bytes(17 * nn)).max(eff_num_bytes(ncg));
    topo + tail
}

/// Account on `arena` for `mj_flexCageTopoStack` allocations and populate `cage_topo` in place.
fn cage_topo_on_stack(
    model: &MjModel,
    arena: &mut Arena,
    f: usize,
    want_elem: bool,
    want_ee: bool,
    want_ef: bool,
    cage_topo: &mut FlexCageTopoScratch,
) {
    let nce = flex_cage_elem_num(model, f);
    let ncg = flex_cage_edge_num(model, f);
    let nn = idx(model.flex_nodenum[f]);
    if want_elem {
        stack_account::<i32>(arena, (3 * nce).max(1));
    }
    if want_ee {
        stack_account::<i32>(arena, (3 * nce).max(1));
    }
    stack_account::<i32>(arena, (2 * ncg).max(1));
    if want_ef {
        stack_account::<i32>(arena, (2 * ncg).max(1));
    }
    let inner = stack_mark(arena);
    stack_account::<i32>(arena, (17 * nn).max(1));
    stack_free(arena, inner);
    flex_cage_topo_model_into(model, f, true, cage_topo);
}

/// True when `2D` flex `f` needs its 2-hop bending flap pairs in the sparse factor (`effCholBendFlaps`).
fn eff_chol_bend_flaps(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    cage_rest_buf: &mut Vec<Real>,
    cage_topo: &mut FlexCageTopoScratch,
) -> bool {
    let is_cage = model.flex_interp[f] < 0;
    if (!is_cage && model.flex_dim[f] != 2)
        || model.flex_rigid[f]
        || model.flex_interp[f] > 0
        || model.flex_bendingadr[f] < 0
    {
        return false;
    }
    let h = model.opt.timestep;
    let s1 = if model_disabled(model, DisableFlags::SPRING) {
        0.0
    } else {
        h * h
    };
    let s2 = if model_disabled(model, DisableFlags::DAMPER) {
        0.0
    } else {
        h
    };
    let scale = s1 + s2 * eff_flex_damping(model, f);
    if scale <= 0.0 {
        return false;
    }

    let ne = if is_cage {
        flex_cage_edge_num(model, f)
    } else {
        idx(model.flex_edgenum[f])
    };
    let nt = if is_cage {
        flex_cage_elem_num(model, f)
    } else {
        idx(model.flex_elemnum[f])
    };
    let m_base_adr = idx(model.flex_bendingadr[f]) + ne;

    let mut cage_mark: Option<StackMark> = None;
    if is_cage {
        if data.arena.bytes_available() < eff_chol_cage_flap_bytes(model, f) {
            return true;
        }
        let mark = stack_mark(&mut data.arena);
        cage_topo_on_stack(model, &mut data.arena, f, false, true, true, cage_topo);
        stack_account::<Real>(&mut data.arena, ne);
        reuse_zero(cage_rest_buf, ne);
        flex_cage_edge_len0(model, f, &cage_topo.topo.edge, ne, cage_rest_buf);
        cage_mark = Some(mark);
    }

    let eedges: &[i32] = if is_cage {
        &cage_topo.topo.elemedge
    } else {
        &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..]
    };
    let fflap: &[i32] = if is_cage {
        &cage_topo.topo.edgeflap
    } else {
        &model.flex_edgeflap[2 * idx(model.flex_edgeadr[f])..]
    };
    let rest: &[Real] = if is_cage {
        cage_rest_buf
    } else {
        &model.flexedge_length0[idx(model.flex_edgeadr[f])..]
    };
    let vadr = if is_cage {
        idx(model.flex_nodeadr[f])
    } else {
        idx(model.flex_vertadr[f])
    };
    let bodyid: &[i32] = if is_cage {
        &model.flex_nodebodyid
    } else {
        &model.flex_vertbodyid
    };

    let diag_idx: [usize; 3] = [0, 3, 5];
    let mut found = false;
    let min_sq = MJ_MINVAL * MJ_MINVAL;
    for t in 0..nt {
        if found {
            break;
        }
        let mt = &model.flex_bending[m_base_adr + MJ_SHELL_BEND_SIZE * t..];
        let l0 = rest[idx(eedges[3 * t])];
        let l1 = rest[idx(eedges[3 * t + 1])];
        let l2 = rest[idx(eedges[3 * t + 2])];
        let two_a_sq = ((l0 + l1 + l2) / 4.0) * (-l0 + l1 + l2) * (l0 - l1 + l2) * (l0 + l1 - l2);
        if two_a_sq <= min_sq {
            continue;
        }
        let ls = [l0, l1, l2];
        for k in 0..3 {
            let e = idx(eedges[3 * t + k]);
            let flap = &fflap[2 * e..2 * e + 2];
            if flap[1] == -1 {
                continue;
            }
            let q = scale * 2.0 * mt[diag_idx[k]].abs() * (ls[k] * ls[k]) / two_a_sq;
            let b0 = bodyid[vadr + idx(flap[0])];
            let b1 = bodyid[vadr + idx(flap[1])];
            let m0 = if b0 >= 0 && model.body_dofnum[idx(b0)] == 3 {
                model.dof_M0[idx(model.body_dofadr[idx(b0)])]
            } else {
                0.0
            };
            let m1 = if b1 >= 0 && model.body_dofnum[idx(b1)] == 3 {
                model.dof_M0[idx(model.body_dofadr[idx(b1)])]
            } else {
                0.0
            };
            let mmin = if m0 > 0.0 && m1 > 0.0 {
                mju_min(m0, m1)
            } else {
                mju_max(m0, m1)
            };
            if mmin > 0.0 && q > EFF_BEND_FLAP_RATIO * mmin {
                found = true;
                break;
            }
        }
    }

    if let Some(mark) = cage_mark {
        stack_free(&mut data.arena, mark);
    }
    found
}

/// Upper bound on allowed flex vertex pairs (`effCholFlexPairs`).
fn eff_chol_flex_pairs(
    model: &MjModel,
    data: &mut MjData,
    mut need_flaps: Option<&mut [bool]>,
    cage_rest_buf: &mut Vec<Real>,
    cage_topo: &mut FlexCageTopoScratch,
) -> usize {
    let mut np = mjsize_usize(model.nflexedge);
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if let Some(ref mut flaps) = need_flaps {
            flaps[f] = false;
        }
        if model.flex_interp[f] < 0 {
            np += flex_cage_edge_num(model, f);
        }
        if model.flex_interp[f] == 0
            && model.flex_dim[f] == 1
            && !model.flex_rigid[f]
            && model.flex_bendingadr[f] >= 0
        {
            let badr = idx(model.flex_bendingadr[f]);
            let bend = &model.flex_bending[badr..];
            let nhinge = real_to_usize(bend[0]);
            for h in 0..nhinge {
                let hinge = &bend[1 + MJ_ROD_HINGE_SIZE * h..];
                np += if rod_hinge_vert(hinge) == 3 { 1 } else { 3 };
            }
        } else if eff_chol_bend_flaps(model, data, f, cage_rest_buf, cage_topo) {
            if let Some(ref mut flaps) = need_flaps {
                flaps[f] = true;
            }
            let nt = if model.flex_interp[f] < 0 {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            np += 15 * nt;
        }
    }
    np
}

/// Build sorted, deduplicated symmetric `CSR` `(ea, en)` of `np` vertex pairs `apair` (`effPairCSR`).
fn eff_pair_csr(
    arena: &mut Arena,
    nb: usize,
    apair: &[i32],
    np: usize,
    ea: &mut Vec<i32>,
    en: &mut Vec<i32>,
    cur: &mut Vec<i32>,
) {
    stack_account::<i32>(arena, (nb + 1).max(1));
    stack_account::<i32>(arena, (2 * np).max(1));
    stack_account::<i32>(arena, nb.max(1));

    reuse_zero(ea, nb + 1);
    reuse_zero(en, 2 * np);
    reuse_zero(cur, nb);

    for x in 0..(2 * np) {
        ea[idx(apair[x]) + 1] += 1;
    }
    for k in 0..nb {
        ea[k + 1] += ea[k];
    }
    cur[..nb].copy_from_slice(&ea[..nb]);
    for x in 0..np {
        let u = idx(apair[2 * x]);
        let v = idx(apair[2 * x + 1]);
        let cu = idx(cur[u]);
        cur[u] += 1;
        en[cu] = apair[2 * x + 1];
        let cv = idx(cur[v]);
        cur[v] += 1;
        en[cv] = apair[2 * x];
    }

    let mut ne = 0_usize;
    let mut start = 0_usize;
    for k in 0..nb {
        let end = idx(ea[k + 1]);
        insertion_sort_int(&mut en[start..end]);
        ea[k] = to_i32(ne);
        for x in start..end {
            if x == start || en[x] != en[x - 1] {
                en[ne] = en[x];
                ne += 1;
            }
        }
        start = end;
    }
    ea[nb] = to_i32(ne);
}

/// Build the allowed flex edge `CSR` (`ch.eadr`, `ch.enbr`) and optional `K` vertex graph (`ch.kadr`, `ch.knbr`) (`effCholGraph`).
fn eff_chol_graph(
    model: &MjModel,
    data: &mut MjData,
    nb: usize,
    dofid: &[i32],
    blk: &[i32],
    k_rownnz: &[i32],
    k_rowadr: &[i32],
    k_colind: &[i32],
    want_k_graph: bool,
    ch: &mut CholBuildScratch,
) -> (usize, bool) {
    if want_k_graph {
        let mut kcap = 0_usize;
        for k in 0..nb {
            kcap += idx(k_rownnz[idx(dofid[k])]);
        }
        stack_account::<i32>(&mut data.arena, (nb + 1).max(1));
        stack_account::<i32>(&mut data.arena, kcap.max(1));
        reuse_zero(&mut ch.kadr, nb + 1);
        reuse_zero(&mut ch.knbr, kcap);
        ch.kadr[0] = 0;
        for k in 0..nb {
            let i = idx(dofid[k]);
            let mut w = idx(ch.kadr[k]);
            let start = idx(k_rowadr[i]);
            let end = start + idx(k_rownnz[i]);
            for &col in &k_colind[start..end] {
                let q_raw = blk[idx(col)];
                if q_raw >= 0 {
                    let q = idx(q_raw);
                    if q != k && col == dofid[q] {
                        ch.knbr[w] = q_raw;
                        w += 1;
                    }
                }
            }
            ch.kadr[k + 1] = to_i32(w);
        }
    }

    let nflex = mjsize_usize(model.nflex);
    stack_account::<i32>(&mut data.arena, nflex.max(1));
    reuse_zero(&mut ch.flex_flaps, nflex);
    let pair_cap = eff_chol_flex_pairs(
        model,
        data,
        Some(&mut ch.flex_flaps),
        &mut ch.cage_rest,
        &mut ch.cage_topo,
    );
    stack_account::<i32>(&mut data.arena, (2 * pair_cap).max(1));
    reuse_zero(&mut ch.apair, 2 * pair_cap);
    let flex_flaps = &ch.flex_flaps;
    let apair = &mut ch.apair;
    let mut np = 0_usize;

    for f in 0..nflex {
        let is_cage = model.flex_interp[f] < 0;
        let ne = if is_cage {
            flex_cage_edge_num(model, f)
        } else {
            idx(model.flex_edgenum[f])
        };
        let f_eadr = if is_cage {
            0
        } else {
            idx(model.flex_edgeadr[f])
        };
        let vadr = if is_cage {
            idx(model.flex_nodeadr[f])
        } else {
            idx(model.flex_vertadr[f])
        };
        let bodyid: &[i32] = if is_cage {
            &model.flex_nodebodyid
        } else {
            &model.flex_vertbodyid
        };
        let need_flaps = flex_flaps[f];

        let mut cage_mark: Option<StackMark> = None;
        if is_cage {
            let mark = stack_mark(&mut data.arena);
            cage_topo_on_stack(
                model,
                &mut data.arena,
                f,
                need_flaps,
                need_flaps,
                need_flaps,
                &mut ch.cage_topo,
            );
            cage_mark = Some(mark);
        }

        let edgebase: &[i32] = if is_cage {
            &ch.cage_topo.topo.edge
        } else {
            &model.flex_edge
        };
        let flapbase: &[i32] = if is_cage {
            &ch.cage_topo.topo.edgeflap
        } else {
            &model.flex_edgeflap
        };

        for e in 0..ne {
            let mut ke = [-1_i32; 2];
            for s in 0..2 {
                let v = idx(edgebase[2 * (f_eadr + e) + s]);
                let b = bodyid[vadr + v];
                let da = if b >= 0 && model.body_dofnum[idx(b)] == 3 {
                    model.body_dofadr[idx(b)]
                } else {
                    -1
                };
                if da >= 0 {
                    let bk = blk[idx(da)];
                    if bk >= 0 && dofid[idx(bk)] == da {
                        ke[s] = bk;
                    }
                }
            }
            if ke[0] >= 0 && ke[1] >= 0 && ke[0] != ke[1] {
                apair[2 * np] = ke[0];
                apair[2 * np + 1] = ke[1];
                np += 1;
            }
        }

        if !is_cage
            && model.flex_dim[f] == 1
            && !model.flex_rigid[f]
            && model.flex_bendingadr[f] >= 0
        {
            const SPAN: [[usize; 2]; 3] = [[0, 2], [1, 3], [0, 3]];
            let bend = &model.flex_bending[idx(model.flex_bendingadr[f])..];
            let nhinge = real_to_usize(bend[0]);
            for h in 0..nhinge {
                let hinge = &bend[1 + MJ_ROD_HINGE_SIZE * h..];
                let nr = rod_hinge_vert(hinge);
                let mut kv = [-1_i32; 4];
                for s in 0..nr {
                    let v = real_to_usize(hinge[s]);
                    let b = model.flex_vertbodyid[idx(model.flex_vertadr[f]) + v];
                    let da = if b >= 0 && model.body_dofnum[idx(b)] == 3 {
                        model.body_dofadr[idx(b)]
                    } else {
                        -1
                    };
                    if da >= 0 {
                        let bk = blk[idx(da)];
                        if bk >= 0 && dofid[idx(bk)] == da {
                            kv[s] = bk;
                        }
                    }
                }
                let nspan = if nr == 3 { 1 } else { 3 };
                for sp in SPAN.iter().take(nspan) {
                    let (k0, k1) = (kv[sp[0]], kv[sp[1]]);
                    if k0 >= 0 && k1 >= 0 && k0 != k1 {
                        apair[2 * np] = k0;
                        apair[2 * np + 1] = k1;
                        np += 1;
                    }
                }
            }
        } else if need_flaps {
            let nt = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let fflap = &flapbase[2 * f_eadr..];
            let eedges: &[i32] = if is_cage {
                &ch.cage_topo.topo.elemedge
            } else {
                &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..]
            };
            let elems: &[i32] = if is_cage {
                &ch.cage_topo.topo.elem
            } else {
                &model.flex_elem[idx(model.flex_elemdataadr[f])..]
            };
            for t in 0..nt {
                let elem_t = [elems[3 * t], elems[3 * t + 1], elems[3 * t + 2]];
                let eedge_t = [eedges[3 * t], eedges[3 * t + 1], eedges[3 * t + 2]];
                let mut patch = [0_i32; 6];
                let npatch = shell_bend_patch(&elem_t, &eedge_t, fflap, &mut patch);
                let mut kp = [-1_i32; 6];
                for s in 0..npatch {
                    let b = bodyid[vadr + idx(patch[s])];
                    let da = if b >= 0 && model.body_dofnum[idx(b)] == 3 {
                        model.body_dofadr[idx(b)]
                    } else {
                        -1
                    };
                    if da >= 0 {
                        let bk = blk[idx(da)];
                        if bk >= 0 && dofid[idx(bk)] == da {
                            kp[s] = bk;
                        }
                    }
                }
                for i in 0..npatch {
                    if kp[i] < 0 {
                        continue;
                    }
                    for j in (i + 1)..npatch {
                        if kp[j] >= 0 && kp[i] != kp[j] {
                            apair[2 * np] = kp[i];
                            apair[2 * np + 1] = kp[j];
                            np += 1;
                        }
                    }
                }
            }
        }

        if let Some(mark) = cage_mark {
            stack_free(&mut data.arena, mark);
        }
    }

    eff_pair_csr(
        &mut data.arena,
        nb,
        &ch.apair,
        np,
        &mut ch.eadr,
        &mut ch.enbr,
        &mut ch.pair_cur,
    );
    (2 * np, want_k_graph)
}

/// Single-pass symbolic analysis on the scratch stack (`effCholBegin`), populating `ch` and
/// returning `(n_l, nfe)`.
fn eff_chol_begin(
    model: &MjModel,
    data: &mut MjData,
    nb: usize,
    dofid: &[i32],
    blk: &[i32],
    k_rownnz: &[i32],
    k_rowadr: &[i32],
    k_colind: &[i32],
    np_con: usize,
    order: bool,
    perm: &mut [i32],
    ch: &mut CholBuildScratch,
) -> Option<(usize, usize)> {
    if nb == 0 || nb > EFF_CHOL_MAXVERT {
        return None;
    }
    let n = 3 * nb;
    let (nfe, has_k_graph) = eff_chol_graph(
        model, data, nb, dofid, blk, k_rownnz, k_rowadr, k_colind, order, ch,
    );
    let ne = idx(ch.eadr[nb]);
    if !order && nfe == 0 {
        return None;
    }

    let use_merged = order || np_con > 0;
    #[allow(clippy::if_not_else)]
    let nnbr_cap = if !use_merged {
        ne
    } else {
        stack_account::<i32>(&mut data.arena, nb.max(1));
        stack_account::<i32>(&mut data.arena, nb.max(1));
        stack_account::<i32>(&mut data.arena, nb.max(1));
        if order {
            stack_account::<i32>(&mut data.arena, nb.max(1));
        }

        reuse_fill(&mut ch.mark_arr, nb, -1_i32);
        reuse_zero(&mut ch.adr, nb);
        reuse_zero(&mut ch.cnt, nb);
        if order {
            reuse_fill(&mut ch.amark, nb, -1_i32);
        }

        if np_con > 0 {
            stack_account::<i32>(&mut data.arena, (2 * np_con).max(1));
            reuse_zero(&mut ch.cpair, 2 * np_con);
            let _ = eff_chol_contact_pairs(
                model,
                data,
                blk,
                nb,
                &mut ch.mark_arr,
                &mut ch.adr,
                Some(&mut ch.cpair),
            );
            eff_pair_csr(
                &mut data.arena,
                nb,
                &ch.cpair,
                np_con,
                &mut ch.cadr,
                &mut ch.cnbr,
                &mut ch.pair_cur,
            );
        }
        let nc = if np_con > 0 { idx(ch.cadr[nb]) } else { 0 };
        let k_nnz = if has_k_graph { idx(ch.kadr[nb]) } else { 0 };
        let cap = k_nnz + ne + nc;
        stack_account::<i32>(&mut data.arena, cap.max(1));
        reuse_zero(&mut ch.nbr, cap);
        ch.mark_arr.fill(-1);

        let mut tot = 0_usize;
        let mut has_new_con = false;
        for k in 0..nb {
            let k_i32 = to_i32(k);
            ch.adr[k] = to_i32(tot);
            ch.mark_arr[k] = k_i32;
            if order && has_k_graph {
                eff_allow(&mut ch.amark, &ch.eadr, &ch.enbr, k);
                for j in idx(ch.kadr[k])..idx(ch.kadr[k + 1]) {
                    let q = idx(ch.knbr[j]);
                    if eff_allowed(&ch.amark, ne, k, q) && ch.mark_arr[q] != k_i32 {
                        ch.mark_arr[q] = k_i32;
                        ch.nbr[tot] = ch.knbr[j];
                        tot += 1;
                    }
                }
            }
            for j in idx(ch.eadr[k])..idx(ch.eadr[k + 1]) {
                let q = idx(ch.enbr[j]);
                if ch.mark_arr[q] != k_i32 {
                    ch.mark_arr[q] = k_i32;
                    ch.nbr[tot] = ch.enbr[j];
                    tot += 1;
                }
            }
            if np_con > 0 {
                for j in idx(ch.cadr[k])..idx(ch.cadr[k + 1]) {
                    let q = idx(ch.cnbr[j]);
                    if ch.mark_arr[q] != k_i32 {
                        has_new_con = true;
                        ch.mark_arr[q] = k_i32;
                        ch.nbr[tot] = ch.cnbr[j];
                        tot += 1;
                    }
                }
            }
            ch.cnt[k] = to_i32(tot) - ch.adr[k];
        }

        if order {
            debug_assert!(has_k_graph);
            eff_chol_min_degree(
                &mut data.arena,
                nb,
                Some((&ch.kadr, &ch.knbr)),
                (&ch.eadr, &ch.enbr),
                None,
                perm,
                &mut ch.md_adj,
                &mut ch.md_nz_bits,
                &mut ch.md_scratch,
            );
        } else if has_new_con {
            eff_chol_min_degree(
                &mut data.arena,
                nb,
                None,
                (&ch.eadr, &ch.enbr),
                Some((&ch.adr, &ch.cnt, &ch.nbr)),
                perm,
                &mut ch.md_adj,
                &mut ch.md_nz_bits,
                &mut ch.md_scratch,
            );
        }

        cap
    };

    stack_account::<i32>(&mut data.arena, nb.max(1));
    stack_account::<i32>(&mut data.arena, nb.max(1));
    stack_account::<i32>(&mut data.arena, nnbr_cap.max(1));
    stack_account::<i32>(&mut data.arena, (3 * nb).max(1));

    reuse_zero(&mut ch.rownnz, nb);
    reuse_zero(&mut ch.rowadr, nb);
    reuse_zero(&mut ch.colind, nnbr_cap);
    reuse_zero(&mut ch.sym_scratch, 3 * nb);

    let (g_adr_vec, g_cnt_opt, g_nbr_vec): (&[i32], Option<&[i32]>, &[i32]) = if use_merged {
        (&ch.adr, Some(&ch.cnt), &ch.nbr)
    } else {
        (&ch.eadr, None, &ch.enbr)
    };

    for k in 0..nb {
        let pk = idx(perm[k]);
        ch.rownnz[pk] = g_cnt_opt.map_or_else(|| g_adr_vec[k + 1] - g_adr_vec[k], |c| c[k]);
    }
    let mut running = 0_i32;
    for pos in 0..nb {
        ch.rowadr[pos] = running;
        running += ch.rownnz[pos];
    }
    for k in 0..nb {
        let pk = idx(perm[k]);
        let r_start = idx(ch.rowadr[pk]);
        let start = idx(g_adr_vec[k]);
        let ck = idx(g_cnt_opt.map_or_else(|| g_adr_vec[k + 1] - g_adr_vec[k], |c| c[k]));
        let row = &mut ch.colind[r_start..r_start + ck];
        for j in 0..ck {
            let v = perm[idx(g_nbr_vec[start + j])];
            let mut y = j;
            while y > 0 && row[y - 1] > v {
                row[y] = row[y - 1];
                y -= 1;
            }
            row[y] = v;
        }
    }

    stack_account::<i32>(&mut data.arena, n.max(1));
    stack_account::<i32>(&mut data.arena, n.max(1));
    stack_account::<i32>(&mut data.arena, (nb + 1).max(1));
    reuse_zero(&mut ch.l_rownnz, n);
    reuse_zero(&mut ch.l_rowadr, n);
    reuse_zero(&mut ch.bt_adr, nb + 1);
    let n_l = chol_factor_symbolic_blocked(
        None,
        &mut ch.l_rownnz,
        &mut ch.l_rowadr,
        &mut ch.bt_adr,
        None,
        None,
        &ch.rownnz,
        &ch.rowadr,
        &ch.colind,
        nb,
        3,
        &mut ch.sym_scratch,
    );

    Some((n_l, nfe))
}

/// Populate blocked Cholesky symbolic arrays inside packed `efm_L` buffer `buf` (`effCholFinish`).
fn eff_chol_finish(ch: &mut CholBuildScratch, layout: &EffCholLayout, buf: &mut [Real]) {
    let nblk = eff_chol_blocks(layout.nb, layout.n_l);
    reuse_zero(&mut ch.l_colind, layout.n_l);
    reuse_zero(&mut ch.bt_row, nblk);
    reuse_zero(&mut ch.bt_off, nblk);

    let _ = chol_factor_symbolic_blocked(
        Some(&mut ch.l_colind),
        &mut ch.l_rownnz,
        &mut ch.l_rowadr,
        &mut ch.bt_adr,
        Some(&mut ch.bt_row),
        Some(&mut ch.bt_off),
        &ch.rownnz,
        &ch.rowadr,
        &ch.colind,
        layout.nb,
        3,
        &mut ch.sym_scratch,
    );

    packed_write_slice(buf, layout.l_rownnz_off, &ch.l_rownnz);
    packed_write_slice(buf, layout.l_rowadr_off, &ch.l_rowadr);
    packed_write_slice(buf, layout.l_colind_off, &ch.l_colind);
    packed_write_slice(buf, layout.bt_adr_off, &ch.bt_adr);
    packed_write_slice(buf, layout.bt_row_off, &ch.bt_row);
    packed_write_slice(buf, layout.bt_off_off, &ch.bt_off);
}

/// True when every covered flex qualifies for the sparse Cholesky factor or ordering (`effCholDimOk`).
fn eff_chol_dim_ok(model: &MjModel, allow2d: bool, allow3d: bool, flg_general: bool) -> bool {
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        let covered = flex_stiff_active_gen(model, f, true, true, flg_general)
            || flex_interp_processed(model, f)
            || eff_flex_contact_possible(model, f);
        if !covered {
            continue;
        }
        if model.flex_interp[f] > 0 {
            return false;
        }
        let dim = if model.flex_interp[f] < 0 {
            2
        } else {
            model.flex_dim[f]
        };
        if dim != 1 && !(allow2d && dim == 2) && !(allow3d && dim == 3) {
            return false;
        }
    }
    true
}

/// True when the current step qualifies for the `3x3`-blocked sparse Cholesky factor (`effCholApplies`).
fn eff_chol_applies(model: &MjModel, data: &MjData, nb: usize, dofid: &[i32]) -> bool {
    if nb == 0
        || nb > EFF_CHOL_MAXVERT
        || model.nefmCvert <= 0
        || model.efmC_perm.is_empty()
        || model.efmC_perm[0] < 0
        || !eff_chol_dim_ok(model, true, false, efm_general_csr(data))
    {
        return false;
    }
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if flex_interp_processed(model, f) {
            return false;
        }
    }
    i64::from(dofid[nb - 1]) + 3 <= model.nv
}

#[inline]
fn eff_chol_kcap(data: &MjData, nb: usize, dofid: &[i32]) -> usize {
    let mut cap = 0_usize;
    for k in 0..nb {
        cap += idx(data.efm_K_rownnz[idx(dofid[k])]);
    }
    cap
}

/// Upper bound on scratch stack bytes required by [`eff_chol_begin`] (`effCholAnalysisBytes`).
fn eff_chol_analysis_bytes(
    model: &MjModel,
    data: &mut MjData,
    nb: usize,
    kcap: usize,
    np_con: usize,
    cage_rest_buf: &mut Vec<Real>,
    cage_topo: &mut FlexCageTopoScratch,
) -> usize {
    let ne = eff_chol_flex_pairs(model, data, None, cage_rest_buf, cage_topo);
    let nnbr = kcap + 2 * ne + 2 * np_con;
    let words = nb.div_ceil(64);
    let con_bytes = if np_con > 0 {
        eff_int_bytes(nb + 1) + 2 * eff_int_bytes(2 * np_con) + eff_int_bytes(nb)
    } else {
        0
    };
    let mut cage_bytes = 0_usize;
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if model.flex_interp[f] < 0 {
            let nce = flex_cage_elem_num(model, f);
            let ncg = flex_cage_edge_num(model, f);
            let nn = idx(model.flex_nodenum[f]);
            let cb = 2 * c_stack_frame_bytes()
                + 2 * eff_int_bytes(3 * nce)
                + 2 * eff_int_bytes(2 * ncg)
                + eff_int_bytes(17 * nn);
            cage_bytes = cage_bytes.max(cb.max(eff_chol_cage_flap_bytes(model, f)));
        }
    }

    c_stack_frame_bytes()
        + 2 * eff_int_bytes(nb + 1)
        + eff_int_bytes(kcap)
        + eff_int_bytes(nflex)
        + 2 * eff_int_bytes(2 * ne)
        + eff_int_bytes(nb)
        + 4 * eff_int_bytes(nb)
        + con_bytes
        + eff_int_bytes(nnbr)
        + eff_bit_bytes(nb * words)
        + eff_bit_bytes(words)
        + eff_int_bytes(5 * nb + words)
        + 2 * eff_int_bytes(nb)
        + eff_int_bytes(nnbr)
        + eff_int_bytes(3 * nb)
        + 2 * eff_int_bytes(3 * nb)
        + eff_int_bytes(nb + 1)
        + cage_bytes
}

#[inline]
const fn eff_fill_bytes(nb: usize, nv: usize) -> usize {
    c_stack_frame_bytes() + eff_num_bytes(12 * nb) + eff_int_bytes(nv) + 4 * eff_int_bytes(nb)
}

#[inline]
const fn eff_chol_reserve_bytes(nb: usize, nv: usize, n_l: usize, npack: usize) -> usize {
    eff_num_bytes(EFF_HDR + npack + n_l)
        + eff_num_bytes(EFF_HDR + n_l)
        + 2 * eff_int_bytes(nb)
        + eff_num_bytes(3 * nb)
        + eff_fill_bytes(nb, nv)
}

/// Compute `model.efmC_perm` minimum-degree vertex ordering for `1D` rod and `2D`/`3D` flex
/// stencils during `mj_setConst` (`mj_effCholSetConst`).
pub fn eff_chol_set_const(model: &mut MjModel, data: &mut MjData) {
    let ncap = mjsize_usize(model.nefmCvert);
    let nv = mjsize_usize(model.nv);
    if ncap == 0 {
        return;
    }
    model.efmC_perm[..ncap].fill(-1);

    let nflex = mjsize_usize(model.nflex);
    let mut use_gen = false;
    if model.opt.solver == (SolverType::Newton as i32) {
        for f in 0..nflex {
            if model.flex_interp[f] <= 0
                && flex_stiff_active_gen(model, f, true, true, true)
                && !flex_simple(model, f)
            {
                use_gen = true;
                break;
            }
        }
    }
    if !eff_chol_dim_ok(model, true, true, use_gen) {
        return;
    }

    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        let sc_set = &mut sc.set_const;
        let ch = &mut sc.prec.chol;

        let mark = stack_mark(&mut data.arena);
        let avail = data.arena.bytes_available();
        let mut need = c_stack_frame_bytes() + 3 * eff_int_bytes(nv) + eff_int_bytes(ncap + 1);

        if use_gen && avail < need + flex_stiff_assemble_gen_stack(model, true, true, false) {
            use_gen = false;
        }
        if avail < need {
            stack_free(&mut data.arena, mark);
            warning(data, WarningType::CnstrFull, arena_info(data.narena));
            return;
        }

        stack_account::<i32>(&mut data.arena, nv.max(1));
        stack_account::<i32>(&mut data.arena, nv.max(1));
        stack_account::<i32>(&mut data.arena, nv.max(1));
        stack_account::<i32>(&mut data.arena, (ncap + 1).max(1));

        reuse_zero(&mut sc_set.k_rownnz, nv);
        reuse_zero(&mut sc_set.k_rowadr, nv);
        reuse_zero(&mut sc_set.blk, nv);
        reuse_zero(&mut sc_set.dofid, ncap + 1);

        let n_k = flex_stiff_assemble_gen(
            model,
            data,
            &mut sc_set.k_rownnz,
            Some(&mut sc_set.k_rowadr),
            None,
            None,
            0.0,
            0.0,
            true,
            true,
            None,
            use_gen,
        );
        sc_set.blk.copy_from_slice(&sc_set.k_rownnz);

        for f in 0..nflex {
            if model.flex_edgeequality[f] != 1
                || model.flex_interp[f] != 0
                || model.flex_rigid[f]
                || model.flex_dim[f] < 2
            {
                continue;
            }
            let vadr = idx(model.flex_vertadr[f]);
            let vnum = idx(model.flex_vertnum[f]);
            for v in 0..vnum {
                let b = model.flex_vertbodyid[vadr + v];
                if b >= 0 && model.body_dofnum[idx(b)] == 3 {
                    let da = idx(model.body_dofadr[idx(b)]);
                    sc_set.blk[da] = 1;
                    sc_set.blk[da + 1] = 1;
                    sc_set.blk[da + 2] = 1;
                }
            }
        }

        let nb = eff_covered_blocks(model, nv, &sc_set.blk, None);
        if nb == 0 || nb > ncap || nb > EFF_CHOL_MAXVERT {
            stack_free(&mut data.arena, mark);
            return;
        }
        let _ = eff_covered_blocks(model, nv, &sc_set.blk, Some(&mut sc_set.dofid));
        if idx(sc_set.dofid[nb - 1]) + 3 > nv {
            stack_free(&mut data.arena, mark);
            return;
        }
        let mut kcap = 0_usize;
        for k in 0..nb {
            kcap += idx(sc_set.k_rownnz[idx(sc_set.dofid[k])]);
        }
        need += eff_int_bytes(n_k)
            + eff_int_bytes(nb)
            + eff_chol_analysis_bytes(
                model,
                data,
                nb,
                kcap,
                0,
                &mut ch.cage_rest,
                &mut ch.cage_topo,
            );
        if avail < need {
            stack_free(&mut data.arena, mark);
            warning(data, WarningType::CnstrFull, arena_info(data.narena));
            return;
        }

        stack_account::<i32>(&mut data.arena, n_k.max(1));
        stack_account::<i32>(&mut data.arena, nb.max(1));
        reuse_zero(&mut sc_set.k_colind, n_k);
        reuse_zero(&mut sc_set.perm, nb);
        let _ = flex_stiff_assemble_gen(
            model,
            data,
            &mut sc_set.k_rownnz,
            Some(&mut sc_set.k_rowadr),
            Some(&mut sc_set.k_colind),
            None,
            0.0,
            0.0,
            true,
            true,
            None,
            use_gen,
        );
        eff_covered(nv, nb, &sc_set.dofid, &mut sc_set.blk);
        if eff_chol_begin(
            model,
            data,
            nb,
            &sc_set.dofid,
            &sc_set.blk,
            &sc_set.k_rownnz,
            &sc_set.k_rowadr,
            &sc_set.k_colind,
            0,
            true,
            &mut sc_set.perm,
            ch,
        )
        .is_some()
        {
            for k in 0..nb {
                model.efmC_perm[idx(sc_set.perm[k])] = sc_set.dofid[k];
            }
        }

        stack_free(&mut data.arena, mark);
    });
}

/// Numeric reverse-Cholesky factorization by `3x3` vertex blocks (`H = L^T * L`, `effCholNumericBlocked`).
fn eff_chol_numeric_blocked(
    meta: &[Real],
    c: &EffCholLayout,
    l_val: &mut [Real],
    mindiag: Real,
    dense: &mut [Real],
) -> usize {
    let nb = c.nb;
    let mut rank = c.n;

    for p in (0..nb).rev() {
        let r0 = 3 * p;
        let nob = idx(packed_read_i32(meta, c.l_rownnz_off + r0)) - 1;
        let ra0 = idx(packed_read_i32(meta, c.l_rowadr_off + r0));
        let ra1 = idx(packed_read_i32(meta, c.l_rowadr_off + r0 + 1));
        let ra2 = idx(packed_read_i32(meta, c.l_rowadr_off + r0 + 2));
        let ra = [ra0, ra1, ra2];

        let mut used_dense = false;
        let mut d00 = l_val[ra0 + nob];
        let mut d10 = l_val[ra1 + nob];
        let mut d11 = l_val[ra1 + nob + 1];
        let mut d20 = l_val[ra2 + nob];
        let mut d21 = l_val[ra2 + nob + 1];
        let mut d22 = l_val[ra2 + nob + 2];

        let bt_start = idx(packed_read_i32(meta, c.bt_adr_off + p));
        let bt_end = idx(packed_read_i32(meta, c.bt_adr_off + p + 1));
        for k in bt_start..bt_end {
            let qrow = 3 * idx(packed_read_i32(meta, c.bt_row_off + k));
            let off = idx(packed_read_i32(meta, c.bt_off_off + k));
            let qa0 = idx(packed_read_i32(meta, c.l_rowadr_off + qrow));
            let qa1 = idx(packed_read_i32(meta, c.l_rowadr_off + qrow + 1));
            let qa2 = idx(packed_read_i32(meta, c.l_rowadr_off + qrow + 2));

            let (l00, l01, l02) = (l_val[qa0 + off], l_val[qa0 + off + 1], l_val[qa0 + off + 2]);
            let (l10, l11, l12) = (l_val[qa1 + off], l_val[qa1 + off + 1], l_val[qa1 + off + 2]);
            let (l20, l21, l22) = (l_val[qa2 + off], l_val[qa2 + off + 1], l_val[qa2 + off + 2]);

            let suffix_match = !used_dense
                && (off == 0
                    || packed_read_i32(meta, c.l_colind_off + qa0)
                        == packed_read_i32(meta, c.l_colind_off + ra0 + nob - off));
            if suffix_match {
                let dst_off = nob - off;
                for i in 0..off {
                    let y0 = l_val[qa0 + i];
                    let y1 = l_val[qa1 + i];
                    let y2 = l_val[qa2 + i];
                    l_val[ra0 + dst_off + i] -= (l00 * y0 + l10 * y1) + l20 * y2;
                    l_val[ra1 + dst_off + i] -= (l01 * y0 + l11 * y1) + l21 * y2;
                    l_val[ra2 + dst_off + i] -= (l02 * y0 + l12 * y1) + l22 * y2;
                }
            } else {
                if !used_dense {
                    used_dense = true;
                    let mut i = 0_usize;
                    while i < nob {
                        let col = idx(packed_read_i32(meta, c.l_colind_off + ra0 + i));
                        let dd = &mut dense[4 * col..4 * col + 12];
                        dd[0] = l_val[ra0 + i];
                        dd[1] = l_val[ra1 + i];
                        dd[2] = l_val[ra2 + i];
                        dd[3] = 0.0;
                        dd[4] = l_val[ra0 + i + 1];
                        dd[5] = l_val[ra1 + i + 1];
                        dd[6] = l_val[ra2 + i + 1];
                        dd[7] = 0.0;
                        dd[8] = l_val[ra0 + i + 2];
                        dd[9] = l_val[ra1 + i + 2];
                        dd[10] = l_val[ra2 + i + 2];
                        dd[11] = 0.0;
                        i += 3;
                    }
                }
                let mut i = 0_usize;
                while i < off {
                    let col = idx(packed_read_i32(meta, c.l_colind_off + qa0 + i));
                    let dd = &mut dense[4 * col..4 * col + 12];
                    let (q00, q10, q20) = (l_val[qa0 + i], l_val[qa1 + i], l_val[qa2 + i]);
                    let (q01, q11, q21) =
                        (l_val[qa0 + i + 1], l_val[qa1 + i + 1], l_val[qa2 + i + 1]);
                    let (q02, q12, q22) =
                        (l_val[qa0 + i + 2], l_val[qa1 + i + 2], l_val[qa2 + i + 2]);
                    dd[0] -= (l00 * q00 + l10 * q10) + l20 * q20;
                    dd[1] -= (l01 * q00 + l11 * q10) + l21 * q20;
                    dd[2] -= (l02 * q00 + l12 * q10) + l22 * q20;
                    dd[4] -= (l00 * q01 + l10 * q11) + l20 * q21;
                    dd[5] -= (l01 * q01 + l11 * q11) + l21 * q21;
                    dd[6] -= (l02 * q01 + l12 * q11) + l22 * q21;
                    dd[8] -= (l00 * q02 + l10 * q12) + l20 * q22;
                    dd[9] -= (l01 * q02 + l11 * q12) + l21 * q22;
                    dd[10] -= (l02 * q02 + l12 * q12) + l22 * q22;
                    i += 3;
                }
            }

            d00 -= (l00 * l00 + l10 * l10) + l20 * l20;
            d10 -= (l01 * l00 + l11 * l10) + l21 * l20;
            d20 -= (l02 * l00 + l12 * l10) + l22 * l20;
            d11 -= (l01 * l01 + l11 * l11) + l21 * l21;
            d21 -= (l02 * l01 + l12 * l11) + l22 * l21;
            d22 -= (l02 * l02 + l12 * l12) + l22 * l22;
        }

        if used_dense {
            let mut i = 0_usize;
            while i < nob {
                let col = idx(packed_read_i32(meta, c.l_colind_off + ra0 + i));
                let dd = &mut dense[4 * col..4 * col + 12];
                l_val[ra0 + i] = dd[0];
                l_val[ra1 + i] = dd[1];
                l_val[ra2 + i] = dd[2];
                l_val[ra0 + i + 1] = dd[4];
                l_val[ra1 + i + 1] = dd[5];
                l_val[ra2 + i + 1] = dd[6];
                l_val[ra0 + i + 2] = dd[8];
                l_val[ra1 + i + 2] = dd[9];
                l_val[ra2 + i + 2] = dd[10];
                dd.fill(0.0);
                i += 3;
            }
        }

        l_val[ra0 + nob] = d00;
        l_val[ra1 + nob] = d10;
        l_val[ra1 + nob + 1] = d11;
        l_val[ra2 + nob] = d20;
        l_val[ra2 + nob + 1] = d21;
        l_val[ra2 + nob + 2] = d22;

        for a in (0..3).rev() {
            let base_a = ra[a];
            let mut diag = l_val[base_a + nob + a];
            let deficient = diag < mindiag;
            if deficient {
                diag = mindiag;
                rank -= 1;
            }
            let l_rr = diag.sqrt();
            let inv = 1.0 / l_rr;
            let len = nob + a;
            if deficient {
                l_val[base_a..base_a + len].fill(0.0);
            } else {
                for slot in &mut l_val[base_a..base_a + len] {
                    *slot *= inv;
                }
            }
            l_val[base_a + nob + a] = l_rr;
            for e in 0..a {
                let le = l_val[base_a + nob + e];
                if le == 0.0 {
                    continue;
                }
                let base_e = ra[e];
                let elen = nob + e + 1;
                for i in 0..elen {
                    let ra_i = l_val[base_a + i];
                    l_val[base_e + i] -= le * ra_i;
                }
            }
        }
    }

    rank
}

/// Assemble the covered block of `M + K` into `data.efm_L` and factor it in place (`effCholFill`).
#[allow(clippy::float_cmp)]
fn eff_chol_fill(
    model: &MjModel,
    data: &mut MjData,
    c: &EffCholLayout,
    fill: &mut CholFillScratch,
) {
    let nb = c.nb;
    let n = c.n;
    let n_l = c.n_l;
    let nv = mjsize_usize(model.nv);

    data.efm_L[0] = 0.0;
    let mark = stack_mark(&mut data.arena);
    stack_account::<Real>(&mut data.arena, 4 * n);
    stack_account::<i32>(&mut data.arena, nv.max(1));
    stack_account::<i32>(&mut data.arena, (4 * nb).max(1));

    reuse_zero(&mut fill.dense_work, 4 * n);
    reuse_fill(&mut fill.blk, nv, -1_i32);
    reuse_fill(&mut fill.slot, nb, -1_i32);
    reuse_fill(&mut fill.qmark, nb, -1_i32);
    reuse_zero(&mut fill.qlist, nb);
    reuse_zero(&mut fill.qpos, nb);
    let scratch = &mut fill.dense_work;
    let blk = &mut fill.blk;
    let slot = &mut fill.slot;
    let qmark = &mut fill.qmark;
    let qlist = &mut fill.qlist;
    let qpos = &mut fill.qpos;
    eff_covered(nv, nb, &data.efm_dofid, blk);

    let full_rank = {
        let (meta, val_tail) = data.efm_L.split_at_mut(c.val_off);
        let h_val = &mut val_tail[..n_l];
        zero(h_val);

        let dofid = &data.efm_dofid;
        let k_rowadr = &data.efm_K_rowadr;
        let k_rownnz = &data.efm_K_rownnz;
        let k_colind = &data.efm_K_colind;
        let k_val = &data.efm_K_val;

        for k in 0..nb {
            let p = idx(packed_read_i32(meta, c.perm_off + k));
            let i0 = idx(dofid[k]);
            let vc_base = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * p));
            let nvc = idx(packed_read_i32(meta, c.l_rownnz_off + 3 * p) - 1) / 3;
            let mut nq = 0_usize;
            for i in 0..nvc {
                let col_blk = idx(packed_read_i32(meta, c.l_colind_off + vc_base + 3 * i)) / 3;
                slot[col_blk] = to_i32(i);
            }

            let mut ra = [0_usize; 3];
            let mut da = [0_usize; 3];
            let mut kv_adr = [0_usize; 3];
            for a in 0..3 {
                ra[a] = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * p + a));
                da[a] = ra[a] + 3 * nvc;
                kv_adr[a] = idx(k_rowadr[i0 + a]);
            }
            let ci_base = idx(k_rowadr[i0]);
            let rownnz = idx(k_rownnz[i0]);
            let mut j = 0_usize;
            while j < rownnz {
                let q_raw = blk[idx(k_colind[ci_base + j])];
                if q_raw < 0 {
                    j += 1;
                    continue;
                }
                let q = idx(q_raw);
                if q == k {
                    for a in 0..3 {
                        for b in 0..=a {
                            h_val[da[a] + b] += k_val[kv_adr[a] + j + b];
                        }
                    }
                    j += 3;
                    continue;
                }

                let pq = idx(packed_read_i32(meta, c.perm_off + q));
                if pq > p {
                    j += 3;
                    continue;
                }
                let s_raw = slot[pq];
                if s_raw >= 0 {
                    let s = idx(s_raw);
                    for a in 0..3 {
                        let h_base = ra[a] + 3 * s;
                        h_val[h_base] += k_val[kv_adr[a] + j];
                        h_val[h_base + 1] += k_val[kv_adr[a] + j + 1];
                        h_val[h_base + 2] += k_val[kv_adr[a] + j + 2];
                    }
                } else {
                    let k_i32 = to_i32(k);
                    if qmark[q] != k_i32 {
                        qmark[q] = k_i32;
                        qlist[nq] = q;
                        qpos[q] = nq;
                        nq += 1;
                    }
                    let acc = &mut scratch[6 * qpos[q]..6 * qpos[q] + 6];
                    for a in 0..3 {
                        for b in 0..3 {
                            let av = k_val[kv_adr[a] + j + b].abs();
                            acc[a] += av;
                            acc[3 + b] += av;
                        }
                    }
                }
                j += 3;
            }

            let has_fluid = !data.efm_fluid.is_empty();
            let has_diag = !data.efm_diag.is_empty();
            for a in 0..3 {
                let i = i0 + a;
                let m_start = idx(model.M_rowadr[i]);
                let m_end = m_start + idx(model.M_rownnz[i]);
                for m_idx in m_start..m_end {
                    let col = idx(model.M_colind[m_idx]);
                    if col >= i0 {
                        let f_term = if has_fluid {
                            data.efm_fluid[m_idx]
                        } else {
                            0.0
                        };
                        h_val[da[a] + col - i0] += data.M[m_idx] + f_term;
                    }
                }
                if has_diag {
                    h_val[da[a] + a] += data.efm_diag[i];
                }
            }

            for i in 0..nvc {
                let col_blk = idx(packed_read_i32(meta, c.l_colind_off + vc_base + 3 * i)) / 3;
                slot[col_blk] = -1;
            }
            for idx_q in 0..nq {
                let pk = 3 * p;
                let pq = 3 * idx(packed_read_i32(meta, c.perm_off + qlist[idx_q]));
                let acc = &scratch[6 * idx_q..6 * idx_q + 6];
                for a in 0..3 {
                    let dk = idx(packed_read_i32(meta, c.l_rowadr_off + pk + a)
                        + packed_read_i32(meta, c.l_rownnz_off + pk + a)
                        - 1);
                    let dq = idx(packed_read_i32(meta, c.l_rowadr_off + pq + a)
                        + packed_read_i32(meta, c.l_rownnz_off + pq + a)
                        - 1);
                    h_val[dk] += acc[a];
                    h_val[dq] += acc[3 + a];
                }
            }
            scratch[..6 * nq].fill(0.0);
        }

        // Single-DoF tendon diagonal stiffness on covered triples.
        let nefm_t = idx(data.nefmT);
        for t in 0..nefm_t {
            let s = data.efm_ts[t];
            let id = idx(data.efm_tid[t]);
            if s == 0.0 || model.ten_J_rownnz[id] != 1 {
                continue;
            }
            let j = idx(model.ten_J_rowadr[id]);
            let dof = idx(model.ten_J_colind[j]);
            let k_raw = blk[dof];
            if k_raw >= 0 {
                let k = idx(k_raw);
                let row = 3 * idx(packed_read_i32(meta, c.perm_off + k)) + (dof - idx(dofid[k]));
                let diag_pos = idx(packed_read_i32(meta, c.l_rowadr_off + row)
                    + packed_read_i32(meta, c.l_rownnz_off + row)
                    - 1);
                let tj = data.ten_J[j];
                h_val[diag_pos] += s * tj * tj;
            }
        }

        // Single-DoF actuator diagonal stiffness on covered triples.
        let nefm_a = idx(data.nefmA);
        for t in 0..nefm_a {
            let s = data.efm_as[t];
            if s == 0.0 {
                continue;
            }
            let id = idx(data.efm_aid[t]);
            let oadr = idx(model.actuator_outadr[id]);
            let outnum = idx(model.actuator_outnum[id]);
            for m_out in 0..outnum {
                let r = oadr + m_out;
                if data.moment_rownnz[r] != 1 {
                    continue;
                }
                let j = idx(data.moment_rowadr[r]);
                let dof = idx(data.moment_colind[j]);
                let k_raw = blk[dof];
                if k_raw >= 0 {
                    let k = idx(k_raw);
                    let row =
                        3 * idx(packed_read_i32(meta, c.perm_off + k)) + (dof - idx(dofid[k]));
                    let diag_pos = idx(packed_read_i32(meta, c.l_rowadr_off + row)
                        + packed_read_i32(meta, c.l_rownnz_off + row)
                        - 1);
                    let mj = data.actuator_moment[j];
                    h_val[diag_pos] += s * mj * mj;
                }
            }
        }

        // Passive flex-contact rank-1 terms on fully-covered triples.
        let nefmcon = idx(data.nefmcon);
        if nefmcon > 0 {
            qmark.fill(-1);
            let mut adr = 0_usize;
            let mut cid = 0_i32;
            while adr < nefmcon {
                let nnz = idx(data.efm_con_ind[adr]);
                let scale = data.efm_con_val[adr];
                let ci = &data.efm_con_ind[adr + 2..adr + 2 + nnz];
                let rv = &data.efm_con_val[adr + 2..adr + 2 + nnz];
                adr += 2 + nnz;
                if scale <= 0.0 {
                    cid += 1;
                    continue;
                }
                let mut mvert = 0_usize;
                let mut all_cov = true;
                for a in 0..nnz {
                    let dof = idx(ci[a]);
                    let k_raw = blk[dof];
                    if k_raw < 0 {
                        all_cov = false;
                        break;
                    }
                    let k = idx(k_raw);
                    let u = if qmark[k] == cid {
                        qpos[k]
                    } else {
                        qmark[k] = cid;
                        let u_new = mvert;
                        mvert += 1;
                        qpos[k] = u_new;
                        qlist[u_new] = k;
                        scratch[3 * u_new] = 0.0;
                        scratch[3 * u_new + 1] = 0.0;
                        scratch[3 * u_new + 2] = 0.0;
                        u_new
                    };
                    scratch[3 * u + (dof - idx(dofid[k]))] += rv[a];
                }
                if !all_cov {
                    scratch[..3 * mvert].fill(0.0);
                    cid += 1;
                    continue;
                }

                for u in 0..mvert {
                    let ku = qlist[u];
                    let pu = idx(packed_read_i32(meta, c.perm_off + ku));
                    let wu = [scratch[3 * u], scratch[3 * u + 1], scratch[3 * u + 2]];
                    let (su0, su1, su2) = (scale * wu[0], scale * wu[1], scale * wu[2]);
                    let nob = idx(packed_read_i32(meta, c.l_rownnz_off + 3 * pu)) - 1;
                    let r_pu0 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * pu));
                    let r_pu1 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * pu + 1));
                    let r_pu2 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * pu + 2));
                    h_val[r_pu0 + nob] += su0 * wu[0];
                    h_val[r_pu1 + nob] += su1 * wu[0];
                    h_val[r_pu1 + nob + 1] += su1 * wu[1];
                    h_val[r_pu2 + nob] += su2 * wu[0];
                    h_val[r_pu2 + nob + 1] += su2 * wu[1];
                    h_val[r_pu2 + nob + 2] += su2 * wu[2];

                    for v in 0..u {
                        let kv = qlist[v];
                        let pv = idx(packed_read_i32(meta, c.perm_off + kv));
                        let wv = [scratch[3 * v], scratch[3 * v + 1], scratch[3 * v + 2]];
                        let (ph, pl, wh, wl) = if pu > pv {
                            (pu, pv, wu, wv)
                        } else {
                            (pv, pu, wv, wu)
                        };
                        let vc_ph = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * ph));
                        let nvc_ph = idx(packed_read_i32(meta, c.l_rownnz_off + 3 * ph) - 1) / 3;
                        let target = to_i32(3 * pl);
                        let mut lo = 0_usize;
                        let mut hi = nvc_ph;
                        while lo < hi {
                            let mid = (lo + hi) >> 1;
                            if packed_read_i32(meta, c.l_colind_off + vc_ph + 3 * mid) < target {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        if lo < nvc_ph
                            && packed_read_i32(meta, c.l_colind_off + vc_ph + 3 * lo) == target
                        {
                            let h0 = vc_ph + 3 * lo;
                            let h1 =
                                idx(packed_read_i32(meta, c.l_rowadr_off + 3 * ph + 1)) + 3 * lo;
                            let h2 =
                                idx(packed_read_i32(meta, c.l_rowadr_off + 3 * ph + 2)) + 3 * lo;
                            let (sh0, sh1, sh2) = (scale * wh[0], scale * wh[1], scale * wh[2]);
                            h_val[h0] += sh0 * wl[0];
                            h_val[h0 + 1] += sh0 * wl[1];
                            h_val[h0 + 2] += sh0 * wl[2];
                            h_val[h1] += sh1 * wl[0];
                            h_val[h1 + 1] += sh1 * wl[1];
                            h_val[h1 + 2] += sh1 * wl[2];
                            h_val[h2] += sh2 * wl[0];
                            h_val[h2 + 1] += sh2 * wl[1];
                            h_val[h2 + 2] += sh2 * wl[2];
                        }
                    }
                }
                scratch[..3 * mvert].fill(0.0);
                cid += 1;
            }
        }

        let mut maxdiag: Real = 0.0;
        for r in 0..n {
            let diag_pos = idx(packed_read_i32(meta, c.l_rowadr_off + r)
                + packed_read_i32(meta, c.l_rownnz_off + r)
                - 1);
            maxdiag = mju_max(maxdiag, h_val[diag_pos]);
        }
        let mindiag = mju_max(MJ_MINVAL, EFF_CHOL_PIVOT * maxdiag);
        eff_chol_numeric_blocked(meta, c, h_val, mindiag, scratch) == n
    };

    if full_rank {
        data.efm_L[0] = 1.0;
    }
    stack_free(&mut data.arena, mark);
}

#[inline]
fn eff_chol_can_reserve(model: &MjModel, data: &MjData) -> bool {
    data.nefmK > 0
        && data.nefmdof > 0
        && !data.efm_dofid.is_empty()
        && model.nflexedge > 0
        && !eff_chol_reserved(data)
        && !eff_chol_failed(data)
        && !model_enabled(model, EnableFlags::IPC)
        && eff_chol_applies(model, data, idx(data.nefmdof), &data.efm_dofid)
}

#[allow(clippy::float_cmp)]
fn eff_chol_mark_failed(data: &mut MjData) {
    if idx(data.nefmL) > EFF_HDR && !data.efm_L.is_empty() && data.efm_L[0] == EFF_ISLAND_TAG {
        let old = packed_read_i32(&data.efm_L, 2);
        packed_write_i32(&mut data.efm_L, 2, old | EFF_ISLAND_NOCHOL_BIT);
        return;
    }
    if idx(data.nefmL) == EFF_HDR && !data.efm_L.is_empty() && data.efm_L[0] == EFF_NOMF_TAG {
        data.efm_L[0] = EFF_CHOL_FAILED_NOMF;
        return;
    }
    if data.nefmL == 0
        && data.arena.bytes_available() >= eff_num_bytes(EFF_HDR)
        && data
            .arena
            .alloc_arena(size_of::<Real>() * EFF_HDR, align_of::<Real>())
            .is_ok()
    {
        data.efm_L.clear();
        data.efm_L.push(EFF_CHOL_FAILED);
        data.nefmL = to_i32(EFF_HDR);
    }
}

/// Analyse the step's `efm_K` (+ passive contact) pattern and allocate `data.efm_L` in place,
/// returning `Some(tail)` on success (`effCholReserve`).
fn eff_chol_reserve(
    model: &MjModel,
    data: &mut MjData,
    nb: usize,
    dofid: &[i32],
    extra_headroom: usize,
    res: &mut CholReserveScratch,
    ch: &mut CholBuildScratch,
) -> Option<usize> {
    if !eff_chol_applies(model, data, nb, dofid) {
        return None;
    }
    let nv = mjsize_usize(model.nv);
    let kcap = eff_chol_kcap(data, nb, dofid);
    let avail = data.arena.bytes_available();
    let base_bytes = c_stack_frame_bytes() + eff_int_bytes(nv) + eff_int_bytes(nb);
    let count_bytes = if data.nefmcon > 0 {
        c_stack_frame_bytes() + 2 * eff_int_bytes(nb)
    } else {
        0
    };
    let sym_bytes = base_bytes
        + eff_chol_analysis_bytes(
            model,
            data,
            nb,
            kcap,
            0,
            &mut ch.cage_rest,
            &mut ch.cage_topo,
        );
    if avail < sym_bytes.max(base_bytes + count_bytes) {
        warning(data, WarningType::CnstrFull, arena_info(data.narena));
        return None;
    }

    let mark = stack_mark(&mut data.arena);
    stack_account::<i32>(&mut data.arena, nv.max(1));
    stack_account::<i32>(&mut data.arena, nb.max(1));
    reuse_fill(&mut res.blk, nv, -1_i32);
    reuse_zero(&mut res.perm, nb);
    eff_covered(nv, nb, dofid, &mut res.blk);

    let mut np_con = 0_usize;
    if data.nefmcon > 0 {
        let cmark = stack_mark(&mut data.arena);
        stack_account::<i32>(&mut data.arena, nb.max(1));
        stack_account::<i32>(&mut data.arena, nb.max(1));
        reuse_fill(&mut res.vmark, nb, -1_i32);
        reuse_zero(&mut res.vlist, nb);
        np_con = eff_chol_contact_pairs(
            model,
            data,
            &res.blk,
            nb,
            &mut res.vmark,
            &mut res.vlist,
            None,
        );
        stack_free(&mut data.arena, cmark);
        if np_con > 0 {
            let con_sym = base_bytes
                + eff_chol_analysis_bytes(
                    model,
                    data,
                    nb,
                    kcap,
                    np_con,
                    &mut ch.cage_rest,
                    &mut ch.cage_topo,
                );
            if avail < con_sym {
                stack_free(&mut data.arena, mark);
                warning(data, WarningType::CnstrFull, arena_info(data.narena));
                return None;
            }
        }
    }

    let mut pos = 0_usize;
    let ncap = mjsize_usize(model.nefmCvert);
    for t in 0..ncap {
        let p_dof = model.efmC_perm[t];
        if p_dof < 0 {
            break;
        }
        let k_raw = if idx(p_dof) < nv {
            res.blk[idx(p_dof)]
        } else {
            -1
        };
        if k_raw >= 0 && dofid[idx(k_raw)] == p_dof {
            res.perm[idx(k_raw)] = to_i32(pos);
            pos += 1;
        }
    }

    if pos != nb {
        stack_free(&mut data.arena, mark);
        return None;
    }

    let k_rownnz = core::mem::take(&mut data.efm_K_rownnz);
    let k_rowadr = core::mem::take(&mut data.efm_K_rowadr);
    let k_colind = core::mem::take(&mut data.efm_K_colind);
    let pass_opt = eff_chol_begin(
        model,
        data,
        nb,
        dofid,
        &res.blk,
        &k_rownnz,
        &k_rowadr,
        &k_colind,
        np_con,
        false,
        &mut res.perm,
        ch,
    );
    data.efm_K_rownnz = k_rownnz;
    data.efm_K_rowadr = k_rowadr;
    data.efm_K_colind = k_colind;

    let Some((n_l, nfe)) = pass_opt else {
        stack_free(&mut data.arena, mark);
        return None;
    };
    if nfe == 0 {
        stack_free(&mut data.arena, mark);
        return None;
    }

    let npack = eff_pack_nums(nb, n_l);
    let tail = EFF_HDR + npack + n_l;
    let tail_bytes = eff_num_bytes(tail);
    let mut need_res = eff_chol_reserve_bytes(nb, nv, n_l, npack);
    if extra_headroom > 0 && tail_bytes + extra_headroom > need_res {
        need_res = tail_bytes + extra_headroom;
    }
    if avail < need_res || data.arena.bytes_available() < tail_bytes {
        stack_free(&mut data.arena, mark);
        warning(data, WarningType::CnstrFull, arena_info(data.narena));
        return None;
    }
    if data
        .arena
        .alloc_arena(size_of::<Real>() * tail, align_of::<Real>())
        .is_err()
    {
        stack_free(&mut data.arena, mark);
        warning(data, WarningType::CnstrFull, arena_info(data.narena));
        return None;
    }

    let mut b_buf = core::mem::take(&mut data.efm_L);
    reuse_zero(&mut b_buf, tail);
    b_buf[0] = EFF_CHOL_PENDING;
    let mf_bit = if eff_matrix_free(model, data) {
        EFF_CHOL_MF_BIT
    } else {
        0
    };
    packed_write_i32(&mut b_buf, 0, to_i32(n_l) | mf_bit);
    let layout = EffCholLayout::from_counts(nb, n_l);
    packed_write_slice(&mut b_buf, layout.perm_off, &res.perm);
    eff_chol_finish(ch, &layout, &mut b_buf);
    data.efm_L = b_buf;
    stack_free(&mut data.arena, mark);
    Some(tail)
}

#[allow(clippy::float_cmp)]
fn eff_chol_ensure(model: &MjModel, data: &mut MjData, prec: &mut PrecScratch) {
    if !eff_chol_reserved(data) {
        if !eff_chol_can_reserve(model, data) {
            return;
        }
        let nb = idx(data.nefmdof);
        let nv = mjsize_usize(model.nv);
        let extra = c_stack_frame_bytes()
            + 4 * eff_num_bytes(nv)
            + (c_stack_frame_bytes() + 2 * eff_num_bytes(3 * nb))
                .max(eff_mul_add_scratch(model, data));
        let dofid = core::mem::take(&mut data.efm_dofid);
        let res = eff_chol_reserve(
            model,
            data,
            nb,
            &dofid,
            extra,
            &mut prec.chol_res,
            &mut prec.chol,
        );
        data.efm_dofid = dofid;
        let Some(ntail) = res else {
            eff_chol_mark_failed(data);
            return;
        };
        data.nefmL = to_i32(ntail);
    }
    if data.efm_L[0] != EFF_CHOL_PENDING {
        return;
    }
    data.efm_L[0] = 0.0;
    let c = EffCholLayout::unpack(data);
    let nv = mjsize_usize(model.nv);
    if data.arena.bytes_available() >= eff_fill_bytes(c.nb, nv) {
        eff_chol_fill(model, data, &c, &mut prec.chol_fill);
    }
}

/// Solve `(L^T * L) * res = vec` using the `3x3`-blocked sparse factor `l_val` (`effCholSolveBlocked`).
fn eff_chol_solve_blocked(
    res: &mut [Real],
    meta: &[Real],
    l_val: &[Real],
    vec: &[Real],
    c: &EffCholLayout,
) {
    let nb = c.nb;
    copy(&mut res[..3 * nb], &vec[..3 * nb]);

    for p in (0..nb).rev() {
        let nob = idx(packed_read_i32(meta, c.l_rownnz_off + 3 * p)) - 1;
        let ra0 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * p));
        let ra1 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * p + 1));
        let ra2 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * p + 2));
        let l0 = &l_val[ra0..=ra0 + nob];
        let l1 = &l_val[ra1..=ra1 + nob + 1];
        let l2 = &l_val[ra2..=ra2 + nob + 2];

        let x2 = res[3 * p + 2] / l2[nob + 2];
        let x1 = (res[3 * p + 1] - l2[nob + 1] * x2) / l1[nob + 1];
        let x0 = (res[3 * p] - l2[nob] * x2 - l1[nob] * x1) / l0[nob];
        res[3 * p] = x0;
        res[3 * p + 1] = x1;
        res[3 * p + 2] = x2;

        let mut j = 0_usize;
        while j < nob {
            let col = idx(packed_read_i32(meta, c.l_colind_off + ra0 + j));
            res[col] -= l0[j] * x0 + l1[j] * x1 + l2[j] * x2;
            res[col + 1] -= l0[j + 1] * x0 + l1[j + 1] * x1 + l2[j + 1] * x2;
            res[col + 2] -= l0[j + 2] * x0 + l1[j + 2] * x1 + l2[j + 2] * x2;
            j += 3;
        }
    }

    for p in 0..nb {
        let nob = idx(packed_read_i32(meta, c.l_rownnz_off + 3 * p)) - 1;
        let ra0 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * p));
        let ra1 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * p + 1));
        let ra2 = idx(packed_read_i32(meta, c.l_rowadr_off + 3 * p + 2));
        let l0 = &l_val[ra0..=ra0 + nob];
        let l1 = &l_val[ra1..=ra1 + nob + 1];
        let l2 = &l_val[ra2..=ra2 + nob + 2];

        let mut s0: Real = 0.0;
        let mut s1: Real = 0.0;
        let mut s2: Real = 0.0;
        let mut j = 0_usize;
        while j < nob {
            let col = idx(packed_read_i32(meta, c.l_colind_off + ra0 + j));
            let (y0, y1, y2) = (res[col], res[col + 1], res[col + 2]);
            s0 += l0[j] * y0 + l0[j + 1] * y1 + l0[j + 2] * y2;
            s1 += l1[j] * y0 + l1[j + 1] * y1 + l1[j + 2] * y2;
            s2 += l2[j] * y0 + l2[j + 1] * y1 + l2[j + 2] * y2;
            j += 3;
        }

        let x0 = (res[3 * p] - s0) / l0[nob];
        let x1 = (res[3 * p + 1] - s1 - l1[nob] * x0) / l1[nob + 1];
        let x2 = (res[3 * p + 2] - s2 - l2[nob] * x0 - l2[nob + 1] * x1) / l2[nob + 2];
        res[3 * p] = x0;
        res[3 * p + 1] = x1;
        res[3 * p + 2] = x2;
    }
}

/// Gather `rhs` onto permuted covered triples, apply [`eff_chol_solve_blocked`], and scatter into `x` (`effCholApply`).
fn eff_chol_apply(
    data: &mut MjData,
    c: &EffCholLayout,
    x: &mut [Real],
    rhs: &[Real],
    bc: &mut Vec<Real>,
    xc: &mut Vec<Real>,
) {
    let nb = c.nb;
    let n = c.n;
    let mark = stack_mark(&mut data.arena);
    stack_account::<Real>(&mut data.arena, n);
    stack_account::<Real>(&mut data.arena, n);

    reuse_zero(bc, n);
    reuse_zero(xc, n);
    {
        let meta = &data.efm_L[..c.val_off];
        let l_val = &data.efm_L[c.val_off..c.val_off + c.n_l];
        let dofid = &data.efm_dofid;
        for k in 0..nb {
            let i = idx(dofid[k]);
            let p = 3 * idx(packed_read_i32(meta, c.perm_off + k));
            bc[p] = rhs[i];
            bc[p + 1] = rhs[i + 1];
            bc[p + 2] = rhs[i + 2];
        }
        eff_chol_solve_blocked(xc, meta, l_val, bc, c);
        for k in 0..nb {
            let i = idx(dofid[k]);
            let p = 3 * idx(packed_read_i32(meta, c.perm_off + k));
            x[i] = xc[p];
            x[i + 1] = xc[p + 1];
            x[i + 2] = xc[p + 2];
        }
    }
    stack_free(&mut data.arena, mark);
}

#[allow(clippy::float_cmp)]
fn eff_chol_ready(
    model: &MjModel,
    data: &mut MjData,
    prec: &mut PrecScratch,
) -> Option<EffCholLayout> {
    eff_chol_ensure(model, data, prec);
    if !eff_chol_reserved(data) || data.efm_L[0] != 1.0 {
        return None;
    }
    let cs = EffCholLayout::unpack(data);
    if data.arena.bytes_available() < c_stack_frame_bytes() + 2 * eff_num_bytes(cs.n) {
        return None;
    }
    Some(cs)
}

fn eff_chol_solve(
    model: &MjModel,
    data: &mut MjData,
    x: &mut [Real],
    b: &[Real],
    flg_chol: bool,
    prec: &mut PrecScratch,
) -> bool {
    if !flg_chol {
        return false;
    }
    let Some(cs) = eff_chol_ready(model, data, prec) else {
        return false;
    };
    eff_chol_apply(data, &cs, x, b, &mut prec.chol_bc, &mut prec.chol_xc);
    true
}

/// Record covered vertex triples (`data.efm_dofid`, `data.nefmdof`) and eagerly reserve `efm_L`
/// when `IPC` is enabled (`effBlocks`).
fn eff_blocks(model: &MjModel, data: &mut MjData, prec: &mut PrecScratch) {
    let nv = mjsize_usize(model.nv);
    let nb = eff_covered_blocks(model, nv, &data.efm_K_rownnz, None);
    data.nefmdof = 0;

    let mut adr = core::mem::take(&mut data.efm_dofid);
    efm_alloc(&mut data.arena, &mut adr, nb.max(1));
    let _ = eff_covered_blocks(model, nv, &data.efm_K_rownnz, Some(&mut adr));

    let ntail = if model_enabled(model, EnableFlags::IPC) {
        eff_chol_reserve(model, data, nb, &adr, 0, &mut prec.chol_res, &mut prec.chol)
            .unwrap_or_else(|| {
                data.efm_L.clear();
                0
            })
    } else {
        data.efm_L.clear();
        0
    };

    data.efm_dofid = adr;
    data.nefmdof = to_i32(nb);
    data.nefmL = to_i32(ntail);
}

// ------------------------------ Folded `CG` preconditioner & `1D` `DER` twist solver ------------------------------

/// Binary search for `dof` in sorted `dofid[*lo..nb)`, advancing `*lo` (`effFindDof`).
#[inline]
fn eff_find_dof(dofid: &[i32], nb: usize, dof: i32, lo: &mut usize) -> Option<usize> {
    let mut l = *lo;
    let mut h = nb;
    while l < h {
        let mid = (l + h) >> 1;
        if dofid[mid] < dof {
            l = mid + 1;
        } else {
            h = mid;
        }
    }
    *lo = l;
    (l < nb && dofid[l] == dof).then_some(l)
}

/// Size in `Real` slots of packed dense Cholesky blocks for uncovered awake trees (`effTreeBlockSize`).
fn eff_tree_block_size(model: &MjModel, data: &MjData, island: i32) -> usize {
    let sleep_filter = island < 0
        && model_enabled(model, EnableFlags::SLEEP)
        && i64::from(data.ntree_awake) < model.ntree;
    let (ntree, itree_adr_opt) = if let Ok(isl) = usize::try_from(island) {
        (
            idx(data.island_ntree[isl]),
            Some(idx(data.island_itreeadr[isl])),
        )
    } else {
        (mjsize_usize(model.ntree), None)
    };

    let nb = idx(data.nefmdof);
    let mut cov_lo = 0_usize;
    let mut used = 0_usize;
    for ti in 0..ntree {
        let t = itree_adr_opt.map_or(ti, |adr| idx(data.map_itree2tree[adr + ti]));
        let bn_raw = model.tree_dofnum[t];
        if bn_raw <= 0 {
            continue;
        }
        let bn = idx(bn_raw);
        if bn > EFF_TREE_BLK_MAX {
            continue;
        }
        if sleep_filter && data.tree_awake[t] == 0 {
            continue;
        }
        let g0 = model.tree_dofadr[t];
        while cov_lo < nb && data.efm_dofid[cov_lo] < g0 {
            cov_lo += 1;
        }
        if cov_lo < nb && data.efm_dofid[cov_lo] < g0 + bn_raw {
            continue;
        }
        let need = 2 + bn * bn;
        if used + need > EFF_TREE_BLK_CAP {
            continue;
        }
        used += need;
    }
    used
}

/// Zero uncovered tree blocks stored in `l_buf[nv + 1..]` before the backbone `solve_ld` sweep (`effTreeBlocksZero`).
fn eff_tree_blocks_zero(x: &mut [Real], l_buf: &[Real], nv: usize) {
    if l_buf.len() <= nv {
        return;
    }
    let nblk = real_to_usize(l_buf[nv]);
    if nblk == 0 {
        return;
    }
    let mut pos = nv + 1;
    for _ in 0..nblk {
        let loc0 = real_to_usize(l_buf[pos]);
        let bn = real_to_usize(l_buf[pos + 1]);
        x[loc0..loc0 + bn].fill(0.0);
        pos += 2 + bn * bn;
    }
}

/// Apply factored dense tree blocks stored in `l_buf[nv + 1..]` (`effTreeBlocksSolve`).
fn eff_tree_blocks_solve(x: &mut [Real], rhs: &[Real], l_buf: &[Real], nv: usize) {
    if l_buf.len() <= nv {
        return;
    }
    let nblk = real_to_usize(l_buf[nv]);
    if nblk == 0 {
        return;
    }
    let mut pos = nv + 1;
    for _ in 0..nblk {
        let loc0 = real_to_usize(l_buf[pos]);
        let bn = real_to_usize(l_buf[pos + 1]);
        chol_solve(
            &mut x[loc0..loc0 + bn],
            &l_buf[pos + 2..pos + 2 + bn * bn],
            &rhs[loc0..loc0 + bn],
            bn,
        );
        pos += 2 + bn * bn;
    }
}

/// Length of the folded `CG` preconditioner buffer (`0` if none; `mj_effFoldDiagSize`).
#[must_use]
pub fn eff_fold_diag_size(model: &MjModel, data: &MjData, island: i32) -> usize {
    if data.efm_active == 0 {
        return 0;
    }
    let nb = idx(data.nefmdof);
    let mut has_cov = false;
    if nb > 0 {
        if let Ok(isl_idx) = usize::try_from(island) {
            if let Some(isl) = eff_island_step(data) {
                let c0 = packed_read_i32(&data.efm_L, isl.cov_adr_off + isl_idx);
                let c1 = packed_read_i32(&data.efm_L, isl.cov_adr_off + isl_idx + 1);
                has_cov = c0 < c1;
            } else {
                let idofadr = idx(data.island_idofadr[isl_idx]);
                let inv = idx(data.island_nv[isl_idx]);
                let idof2dof = &data.map_idof2dof[idofadr..idofadr + inv];
                let mut lo = 0_usize;
                let mut c = 0_usize;
                while c + 2 < inv {
                    let i = idof2dof[c];
                    if data.efm_K_rownnz[idx(i)] > 0
                        && eff_find_dof(&data.efm_dofid, nb, i, &mut lo).is_some()
                    {
                        has_cov = true;
                        break;
                    }
                    c += 1;
                }
            }
        } else {
            has_cov = true;
        }
    }
    if has_cov {
        let ncol = usize::try_from(island)
            .ok()
            .map_or_else(|| mjsize_usize(model.nv), |isl| idx(data.island_nv[isl]));
        return ncol + 1 + eff_tree_block_size(model, data, island);
    }

    let passive = !(model_disabled(model, DisableFlags::SPRING)
        && model_disabled(model, DisableFlags::DAMPER));
    if !passive || !eff_couplings(model) {
        return 0;
    }
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if model.flex_rigid[f] || !rod_has_twist(model, f) {
            continue;
        }
        if let Ok(isl_idx) = usize::try_from(island) {
            if flex_island(model, data, f) == Some(isl_idx) {
                return idx(data.island_nv[isl_idx]) + 1;
            }
        } else if !sleep_filter
            || sleep_state_or_awake(model, data, ObjType::Flex, f) == SleepState::Awake
        {
            return mjsize_usize(model.nv) + 1;
        }
    }
    0
}

/// Contiguous `1D` `DER` rod twist chain edge span `(e_start, e_end)` when every twist `DoF` is a
/// single-`DoF` kinematic tree (`effTwistChain`).
fn eff_twist_chain(model: &MjModel, f: usize) -> Option<(usize, usize)> {
    let nhinge = real_to_usize(model.flex_bending[idx(model.flex_bendingadr[f])]);
    let mut e0: Option<usize> = None;
    let mut e1: Option<usize> = None;

    for e in 0..=nhinge {
        let Some(dof) = rod_chain_twist_dof(model, f, e) else {
            if e0.is_some() && e1.is_none() {
                e1 = Some(e - 1);
            }
            continue;
        };
        if e0.is_some() && e1.is_some() {
            return None;
        }
        if e0.is_none() {
            e0 = Some(e);
        }
        if model.M_rownnz[dof] != 1 || model.tree_dofnum[idx(model.dof_treeid[dof])] != 1 {
            return None;
        }
    }

    let start = e0?;
    let end = e1.unwrap_or(nhinge);
    Some((start, end))
}

/// Exact `O(nedge)` symmetric tridiagonal `LDL^T` solve on `1D` `DER` rod twist chains (`effTwistSolve`).
fn eff_twist_solve(
    model: &MjModel,
    data: &mut MjData,
    x: &mut [Real],
    rhs: &[Real],
    island: Option<usize>,
    tw_diag: Option<&[Real]>,
    tw: &mut TwistScratch,
) {
    let passive = !(model_disabled(model, DisableFlags::SPRING)
        && model_disabled(model, DisableFlags::DAMPER));
    if !passive || !eff_couplings(model) || data.efm_sdiag.is_empty() {
        return;
    }
    let h_dt = model.opt.timestep;
    let s1 = if model_disabled(model, DisableFlags::SPRING) {
        0.0
    } else {
        h_dt * h_dt
    };
    let s2 = if model_disabled(model, DisableFlags::DAMPER) {
        0.0
    } else {
        h_dt
    };
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;
    let idofadr_i32 = island.map_or(0, |isl| data.island_idofadr[isl]);
    let nflex = mjsize_usize(model.nflex);

    for f in 0..nflex {
        if model.flex_rigid[f] || !rod_has_twist(model, f) {
            continue;
        }
        if let Some(isl) = island {
            if flex_island(model, data, f) != Some(isl) {
                continue;
            }
        } else if sleep_filter
            && sleep_state_or_awake(model, data, ObjType::Flex, f) != SleepState::Awake
        {
            continue;
        }

        let scale_f = s1 + s2 * eff_flex_damping(model, f);
        let nhinge = real_to_i32(model.flex_bending[idx(model.flex_bendingadr[f])]);
        if scale_f <= 0.0 || nhinge <= 0 {
            continue;
        }
        let Some((e_start, e_end)) = eff_twist_chain(model, f) else {
            continue;
        };
        let ntw = e_end - e_start + 1;

        let req = c_stack_frame_bytes()
            + c_stack_bytes(size_of::<i32>() * ntw, align_of::<i32>())
            + 2 * c_stack_bytes(size_of::<Real>() * ntw, align_of::<Real>())
            + if ntw > 1 {
                c_stack_bytes(size_of::<Real>() * (ntw - 1), align_of::<Real>())
            } else {
                0
            };
        if data.arena.bytes_available() < req {
            continue;
        }

        let mark = stack_mark(&mut data.arena);
        stack_account::<i32>(&mut data.arena, ntw);
        stack_account::<Real>(&mut data.arena, ntw);
        if ntw > 1 {
            stack_account::<Real>(&mut data.arena, ntw - 1);
        }
        stack_account::<Real>(&mut data.arena, ntw);

        reuse_zero(&mut tw.dofs, ntw);
        reuse_zero(&mut tw.diag, ntw);
        reuse_zero(&mut tw.off, ntw.saturating_sub(1));
        reuse_zero(&mut tw.z, ntw);
        let dofs = &mut tw.dofs;
        let diag = &mut tw.diag;
        let off = &mut tw.off;
        let z = &mut tw.z;
        let mut valid = true;

        for k in 0..ntw {
            let Some(dof) = rod_chain_twist_dof(model, f, e_start + k) else {
                valid = false;
                break;
            };
            let loc = if let Some(isl) = island {
                let lidof = data.map_dof2idof[dof] - idofadr_i32;
                if lidof < 0 || lidof >= data.island_nv[isl] {
                    valid = false;
                    break;
                }
                idx(lidof)
            } else {
                dof
            };
            dofs[k] = loc;
            z[k] = rhs[loc];
            let mdiag = idx(model.M_rowadr[dof]);
            let d_extra = tw_diag.map_or(0.0, |tw| tw[loc]);
            diag[k] = mju_max(MJ_MINVAL, data.M[mdiag] + data.efm_sdiag[dof] + d_extra);
        }

        if valid {
            for k in 0..(ntw - 1) {
                let (h_scale, _, _) = eff_twist_hinge(model, f, e_start + k, s1, s2);
                off[k] = -h_scale;
            }
            for k in 0..(ntw - 1) {
                let lk = off[k] / diag[k];
                off[k] = lk;
                diag[k + 1] = mju_max(MJ_MINVAL, diag[k + 1] - lk * lk * diag[k]);
                z[k + 1] -= lk * z[k];
            }
            z[ntw - 1] /= diag[ntw - 1];
            for k in (0..(ntw - 1)).rev() {
                z[k] = z[k] / diag[k] - off[k] * z[k + 1];
            }
            for k in 0..ntw {
                x[dofs[k]] = z[k];
            }
        }

        stack_free(&mut data.arena, mark);
    }
}

/// Apply the global block metric preconditioner (`effBlockApply`).
fn eff_block_apply(
    model: &MjModel,
    data: &mut MjData,
    l_buf: Option<&[Real]>,
    x: &mut [Real],
    b: &[Real],
    flg_chol: bool,
    prec: &mut PrecScratch,
) {
    let nv = mjsize_usize(model.nv);
    let nb = idx(data.nefmdof);

    if 3 * nb == nv {
        if let Some(l_diag) = l_buf {
            let sleep_dof = model_enabled(model, EnableFlags::SLEEP)
                && i64::from(data.ntree_awake) < model.ntree;
            if sleep_dof {
                for k in 0..nb {
                    let i = idx(data.efm_dofid[k]);
                    if data.tree_awake[idx(model.dof_treeid[i])] == 0 {
                        x[i] = 0.0;
                        x[i + 1] = 0.0;
                        x[i + 2] = 0.0;
                    } else {
                        x[i] = b[i] * l_diag[i];
                        x[i + 1] = b[i + 1] * l_diag[i + 1];
                        x[i + 2] = b[i + 2] * l_diag[i + 2];
                    }
                }
            } else {
                for r in 0..nv {
                    x[r] = b[r] * l_diag[r];
                }
            }
            return;
        }
        if eff_chol_solve(model, data, x, b, flg_chol, prec) {
            return;
        }
    }

    let chol_layout = if l_buf.is_none() && flg_chol {
        eff_chol_ready(model, data, prec)
    } else {
        None
    };
    let use_chol = chol_layout.is_some();
    let use_fold = l_buf.is_some() && nb > 0;

    copy(&mut x[..nv], &b[..nv]);
    if use_chol || use_fold {
        for k in 0..nb {
            let i = idx(data.efm_dofid[k]);
            x[i] = 0.0;
            x[i + 1] = 0.0;
            x[i + 2] = 0.0;
        }
        if let Some(l_diag) = l_buf
            && nb > 0
        {
            eff_tree_blocks_zero(x, l_diag, nv);
        }
    }

    let nv_awake = idx(data.nv_awake);
    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nv_awake < nv;
    if eff_use_qh(data) {
        if sleep_filter {
            solve_ld(
                &mut x[..nv],
                &data.qH,
                &data.qHDiagInv,
                nv_awake,
                1,
                &model.M_rownnz,
                &model.M_rowadr,
                &model.M_colind,
                Some(&data.dof_awake_ind[..nv_awake]),
            );
        } else {
            solve_ld(
                &mut x[..nv],
                &data.qH,
                &data.qHDiagInv,
                nv,
                1,
                &model.M_rownnz,
                &model.M_rowadr,
                &model.M_colind,
                None,
            );
        }
        if !data.efm_sdiag.is_empty() {
            eff_twist_solve(model, data, x, b, None, l_buf, &mut prec.twist);
        }
    } else if sleep_filter {
        solve_ld(
            &mut x[..nv],
            &data.qLD,
            &data.qLDiagInv,
            nv_awake,
            1,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            Some(&data.dof_awake_ind[..nv_awake]),
        );
    } else {
        solve_ld(
            &mut x[..nv],
            &data.qLD,
            &data.qLDiagInv,
            nv,
            1,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            None,
        );
    }

    if let Some(l_diag) = l_buf
        && nb > 0
    {
        let sleep_dof =
            model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;
        for k in 0..nb {
            let i = idx(data.efm_dofid[k]);
            if sleep_dof && data.tree_awake[idx(model.dof_treeid[i])] == 0 {
                x[i] = 0.0;
                x[i + 1] = 0.0;
                x[i + 2] = 0.0;
            } else {
                x[i] = b[i] * l_diag[i];
                x[i + 1] = b[i + 1] * l_diag[i + 1];
                x[i + 2] = b[i + 2] * l_diag[i + 2];
            }
        }
        eff_tree_blocks_solve(x, b, l_diag, nv);
    } else if let Some(ref cs) = chol_layout {
        eff_chol_apply(data, cs, x, b, &mut prec.chol_bc, &mut prec.chol_xc);
    }
}

/// Apply the metric preconditioner `x ~= (M + B)^-1 * b`, or exact `x = M^-1 * b` when inactive (`mj_effPrec`).
pub fn eff_prec(model: &MjModel, data: &mut MjData, x: &mut [Real], b: &[Real]) {
    let nv = mjsize_usize(model.nv);
    if data.efm_active != 0 {
        with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
            eff_block_apply(model, data, None, x, b, true, &mut sc.prec);
        });
        return;
    }
    copy(&mut x[..nv], &b[..nv]);
    solve_ld(
        &mut x[..nv],
        &data.qLD,
        &data.qLDiagInv,
        nv,
        1,
        &model.M_rownnz,
        &model.M_rowadr,
        &model.M_colind,
        None,
    );
}

#[inline]
fn eff_invert_triple_diag(model: &MjModel, data: &MjData, i: usize, li: usize, l_buf: &mut [Real]) {
    let has_sdiag = !data.efm_sdiag.is_empty();
    for r in 0..3 {
        let row = i + r;
        let lr = li + r;
        let m_diag_idx = idx(model.M_rowadr[row] + model.M_rownnz[row] - 1);
        let sdiag = if has_sdiag { data.efm_sdiag[row] } else { 0.0 };
        let mut diag = data.M[m_diag_idx] + sdiag + l_buf[lr];
        let adr = idx(data.efm_K_rowadr[row]);
        let nnz = idx(data.efm_K_rownnz[row]);
        let row_i32 = to_i32(row);
        for j in adr..(adr + nnz) {
            if data.efm_K_colind[j] == row_i32 {
                diag += data.efm_K_val[j];
                break;
            }
        }
        l_buf[lr] = 1.0 / mju_max(MJ_MINVAL, diag);
    }
}

fn eff_accum_row_to_blocks(
    l_buf: &mut [Real],
    dof2blk: &[i32],
    blk_loc0: &[usize],
    blk_bn: &[usize],
    blk_off: &[usize],
    ncol: usize,
    dof2idof: Option<&[i32]>,
    idofadr: i32,
    colind: &[i32],
    val: &[Real],
    nnz: usize,
    scale: Real,
) {
    let mut r_blk = [0_usize; EFF_ROW_STACK_CAP];
    let mut r_loc = [0_usize; EFF_ROW_STACK_CAP];
    let mut r_val = [0.0 as Real; EFF_ROW_STACK_CAP];
    let mut nact = 0_usize;
    let mut overflow = false;

    for a in 0..nnz {
        let la_i32 = dof2idof.map_or(colind[a], |map| map[idx(colind[a])] - idofadr);
        let Ok(la) = usize::try_from(la_i32) else {
            continue;
        };
        if la >= ncol {
            continue;
        }
        let bi_raw = dof2blk[la];
        if bi_raw >= 0 {
            if nact < EFF_ROW_STACK_CAP {
                let bi = idx(bi_raw);
                r_blk[nact] = bi;
                r_loc[nact] = la - blk_loc0[bi];
                r_val[nact] = val[a];
                nact += 1;
            } else {
                overflow = true;
                break;
            }
        }
    }
    if nact == 0 {
        return;
    }

    if !overflow {
        for a in 0..nact {
            let bi = r_blk[a];
            let ra = r_loc[a];
            let bn = blk_bn[bi];
            let b_off = blk_off[bi];
            let sva = scale * r_val[a];
            for b in 0..=a {
                if r_blk[b] != bi {
                    continue;
                }
                let rb = r_loc[b];
                let (i, j) = if ra >= rb { (ra, rb) } else { (rb, ra) };
                l_buf[b_off + i * bn + j] += sva * r_val[b];
            }
        }
        return;
    }

    for a in 0..nnz {
        let la_i32 = dof2idof.map_or(colind[a], |map| map[idx(colind[a])] - idofadr);
        let Ok(la) = usize::try_from(la_i32) else {
            continue;
        };
        if la >= ncol {
            continue;
        }
        let bi_raw = dof2blk[la];
        if bi_raw < 0 {
            continue;
        }
        let bi = idx(bi_raw);
        let ra = la - blk_loc0[bi];
        let bn = blk_bn[bi];
        let b_off = blk_off[bi];
        let sva = scale * val[a];
        for b in 0..=a {
            let lb_i32 = dof2idof.map_or(colind[b], |map| map[idx(colind[b])] - idofadr);
            let Ok(lb) = usize::try_from(lb_i32) else {
                continue;
            };
            if lb >= ncol || dof2blk[lb] != bi_raw {
                continue;
            }
            let rb = lb - blk_loc0[bi];
            let (i, j) = if ra >= rb { (ra, rb) } else { (rb, ra) };
            l_buf[b_off + i * bn + j] += sva * val[b];
        }
    }
}

/// Build and Cholesky-factor dense per-tree blocks `M_t + S_t + J_t^T * D * J_t` into `l_buf[ncol + 1..]`
/// (`effPrecFoldTreeBlocks`).
fn eff_prec_fold_tree_blocks(
    model: &MjModel,
    data: &mut MjData,
    l_buf: &mut [Real],
    island: i32,
    ncol: usize,
    cap: usize,
    ck_opt: Option<&EffConKLayout>,
    nefc: usize,
    efc_d: &[Real],
    is_sparse_j: bool,
    j_mat: &[Real],
    j_rownnz: &[i32],
    j_rowadr: &[i32],
    j_colind: &[i32],
    ft: &mut FoldTreeScratch,
) {
    let isl_opt = usize::try_from(island).ok();
    let ntree = isl_opt.map_or_else(
        || mjsize_usize(model.ntree),
        |isl| idx(data.island_ntree[isl]),
    );
    let max_blk = ntree.min(cap / 3);
    if max_blk == 0 {
        return;
    }
    let need = c_stack_frame_bytes() + eff_int_bytes(ncol) + 4 * eff_int_bytes(max_blk);
    if data.arena.bytes_available() < need {
        return;
    }

    let mark = stack_mark(&mut data.arena);
    stack_account::<i32>(&mut data.arena, ncol.max(1));
    stack_account::<i32>(&mut data.arena, max_blk.max(1));
    stack_account::<i32>(&mut data.arena, max_blk.max(1));
    stack_account::<i32>(&mut data.arena, max_blk.max(1));
    stack_account::<i32>(&mut data.arena, max_blk.max(1));

    reuse_fill(&mut ft.dof2blk, ncol, -1_i32);
    reuse_zero(&mut ft.blk_loc0, max_blk);
    reuse_zero(&mut ft.blk_bn, max_blk);
    reuse_zero(&mut ft.blk_off, max_blk);
    reuse_zero(&mut ft.blk_g0, max_blk);
    let dof2blk = &mut ft.dof2blk;
    let blk_loc0 = &mut ft.blk_loc0;
    let blk_bn = &mut ft.blk_bn;
    let blk_off = &mut ft.blk_off;
    let blk_g0 = &mut ft.blk_g0;

    let idofadr_i32 = isl_opt.map_or(0, |isl| data.island_idofadr[isl]);
    let sleep_filter = isl_opt.is_none()
        && model_enabled(model, EnableFlags::SLEEP)
        && i64::from(data.ntree_awake) < model.ntree;

    if !data.efm_sdiag.is_empty() {
        let nflex = mjsize_usize(model.nflex);
        for f in 0..nflex {
            if model.flex_rigid[f] || !rod_has_twist(model, f) {
                continue;
            }
            if let Some(isl) = isl_opt {
                if flex_island(model, data, f) != Some(isl) {
                    continue;
                }
            } else if sleep_filter
                && sleep_state_or_awake(model, data, ObjType::Flex, f) != SleepState::Awake
            {
                continue;
            }
            let Some((e0, e1)) = eff_twist_chain(model, f) else {
                continue;
            };
            for e in e0..=e1 {
                if let Some(dof) = rod_chain_twist_dof(model, f, e) {
                    let loc_i32 = if isl_opt.is_some() {
                        data.map_dof2idof[dof] - idofadr_i32
                    } else {
                        to_i32(dof)
                    };
                    if let Ok(loc) = usize::try_from(loc_i32)
                        && loc < ncol
                    {
                        dof2blk[loc] = -2;
                    }
                }
            }
        }
    }

    let itree_adr_opt = isl_opt.map(|isl| idx(data.island_itreeadr[isl]));
    let nb = idx(data.nefmdof);
    let mut nblk = 0_usize;
    let mut used = 0_usize;
    let mut cov_lo = 0_usize;

    for ti in 0..ntree {
        let t = itree_adr_opt.map_or(ti, |adr| idx(data.map_itree2tree[adr + ti]));
        let bn_raw = model.tree_dofnum[t];
        if bn_raw <= 0 {
            continue;
        }
        let bn = idx(bn_raw);
        if bn > EFF_TREE_BLK_MAX {
            continue;
        }
        if sleep_filter && data.tree_awake[t] == 0 {
            continue;
        }
        let g0_i32 = model.tree_dofadr[t];
        while cov_lo < nb && data.efm_dofid[cov_lo] < g0_i32 {
            cov_lo += 1;
        }
        if cov_lo < nb && data.efm_dofid[cov_lo] < g0_i32 + bn_raw {
            continue;
        }
        let g0 = idx(g0_i32);
        let loc0_i32 = if isl_opt.is_some() {
            data.map_dof2idof[g0] - idofadr_i32
        } else {
            g0_i32
        };
        let Ok(loc0) = usize::try_from(loc0_i32) else {
            continue;
        };
        if bn == 1 && dof2blk[loc0] == -2 {
            continue;
        }
        let touched = l_buf[loc0..loc0 + bn].iter().any(|&v| v > 0.0);
        if !touched {
            continue;
        }
        let need_slot = 2 + bn * bn;
        if nblk >= max_blk {
            break;
        }
        if used + need_slot > cap {
            continue;
        }
        blk_loc0[nblk] = loc0;
        blk_bn[nblk] = bn;
        blk_off[nblk] = ncol + 1 + used + 2;
        blk_g0[nblk] = g0;
        let nblk_i32 = to_i32(nblk);
        for slot in &mut dof2blk[loc0..loc0 + bn] {
            *slot = nblk_i32;
        }
        used += need_slot;
        nblk += 1;
    }

    if nblk == 0 {
        stack_free(&mut data.arena, mark);
        return;
    }

    let has_fluid = !data.efm_fluid.is_empty();
    let has_diag = !data.efm_diag.is_empty();
    for bi in 0..nblk {
        let g0 = blk_g0[bi];
        let g0_i32 = to_i32(g0);
        let bn = blk_bn[bi];
        let b_slice = &mut l_buf[blk_off[bi]..blk_off[bi] + bn * bn];

        for r in 0..bn {
            let g = g0 + r;
            let start = idx(model.M_rowadr[g]);
            let end = start + idx(model.M_rownnz[g]);
            for a in start..end {
                let c = idx(model.M_colind[a] - g0_i32);
                let f_term = if has_fluid { data.efm_fluid[a] } else { 0.0 };
                b_slice[r * bn + c] += data.M[a] + f_term;
            }
            if has_diag {
                b_slice[r * bn + r] += data.efm_diag[g];
            }
        }

        if data.nefmK > 0 {
            for r in 0..bn {
                let g = g0 + r;
                let g_i32 = to_i32(g);
                let start = idx(data.efm_K_rowadr[g]);
                let end = start + idx(data.efm_K_rownnz[g]);
                for a in start..end {
                    let col = data.efm_K_colind[a];
                    if col > g_i32 {
                        break;
                    }
                    if col >= g0_i32 {
                        b_slice[r * bn + idx(col - g0_i32)] += data.efm_K_val[a];
                    }
                }
            }
        }

        if let Some(ck) = ck_opt {
            let ck_buf = &data.efm_conK;
            let ck_val = &ck_buf[ck.val_off..ck.val_off + ck.nnz];
            for r in 0..bn {
                let g = g0 + r;
                let start = idx(packed_read_i32(ck_buf, ck.rowadr_off + g));
                let end = start + idx(packed_read_i32(ck_buf, ck.rownnz_off + g));
                for a in start..end {
                    let col = packed_read_i32(ck_buf, ck.colind_off + a);
                    if col >= g0_i32 {
                        b_slice[r * bn + idx(col - g0_i32)] += ck_val[a];
                    }
                }
            }
        }
    }

    let dof2idof = isl_opt.map(|_| data.map_dof2idof.as_slice());
    let mut it = EffRank1Iter::default();
    while let Some(e) = eff_rank1_next(model, data, &mut it, ck_opt.is_none()) {
        let ci = e.colind();
        if isl_opt.is_some() && data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island {
            continue;
        }
        eff_accum_row_to_blocks(
            l_buf,
            dof2blk,
            blk_loc0,
            blk_bn,
            blk_off,
            ncol,
            dof2idof,
            idofadr_i32,
            ci,
            e.val(),
            e.nnz,
            e.scale,
        );
    }

    for r in 0..nefc {
        let d_val = efc_d[r];
        if d_val <= 0.0 {
            continue;
        }
        if is_sparse_j {
            let adr = idx(j_rowadr[r]);
            let nnz = idx(j_rownnz[r]);
            eff_accum_row_to_blocks(
                l_buf,
                dof2blk,
                blk_loc0,
                blk_bn,
                blk_off,
                ncol,
                None,
                0,
                &j_colind[adr..adr + nnz],
                &j_mat[adr..adr + nnz],
                nnz,
                d_val,
            );
        } else {
            let jr = &j_mat[r * ncol..(r + 1) * ncol];
            for bi in 0..nblk {
                let loc0 = blk_loc0[bi];
                let bn = blk_bn[bi];
                let jb = &jr[loc0..loc0 + bn];
                let b_slice = &mut l_buf[blk_off[bi]..blk_off[bi] + bn * bn];
                for i in 0..bn {
                    let ji = jb[i];
                    if ji != 0.0 {
                        let dji = d_val * ji;
                        let bi_row = &mut b_slice[i * bn..=i * bn + i];
                        for j in 0..=i {
                            bi_row[j] += dji * jb[j];
                        }
                    }
                }
            }
        }
    }

    let mut nout = 0_usize;
    let mut write_off = ncol + 1;
    for bi in 0..nblk {
        let loc0 = blk_loc0[bi];
        let bn = blk_bn[bi];
        let off = blk_off[bi];
        if chol_factor(&mut l_buf[off..off + bn * bn], bn, MJ_MINVAL) == bn {
            l_buf[write_off] = usize_to_real(loc0);
            l_buf[write_off + 1] = usize_to_real(bn);
            if write_off + 2 != off {
                l_buf.copy_within(off..off + bn * bn, write_off + 2);
            }
            write_off += 2 + bn * bn;
            nout += 1;
        }
    }
    l_buf[ncol] = usize_to_real(nout);
    if nout < nblk && write_off < ncol + 1 + cap {
        l_buf[write_off..ncol + 1 + cap].fill(0.0);
    }

    stack_free(&mut data.arena, mark);
}

/// Fold passive-contact and constraint `J^T * D * J` curvature into solver-owned buffer `l_buf`
/// of length `n_l` (`mj_effPrecFold`).
#[allow(clippy::float_cmp)]
pub fn eff_prec_fold(
    model: &MjModel,
    data: &mut MjData,
    l_buf: &mut [Real],
    n_l: usize,
    island: i32,
    nefc: usize,
    efc_d: &[Real],
    is_sparse: bool,
    j_mat: &[Real],
    j_rownnz: &[i32],
    j_rowadr: &[i32],
    j_colind: &[i32],
) -> bool {
    let mut nfold = eff_fold_diag_size(model, data, island);
    let isl_opt = usize::try_from(island).ok();
    let ncol = isl_opt.map_or_else(|| mjsize_usize(model.nv), |isl| idx(data.island_nv[isl]));
    if nfold == 0 || data.efm_active == 0 || ncol == 0 || n_l < ncol + 1 {
        return false;
    }
    if n_l < nfold {
        nfold = n_l;
    }
    let idofadr_i32 = isl_opt.map_or(0, |isl| data.island_idofadr[isl]);
    let idofadr = idx(idofadr_i32);
    zero(&mut l_buf[..nfold]);

    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        let ck_opt = eff_con_k_ready(data, &mut sc.con_k_btri);
        if let Some(ref ck) = ck_opt {
            let ck_buf = &data.efm_conK;
            let ck_val = &ck_buf[ck.val_off..ck.val_off + ck.nnz];
            for k in 0..ncol {
                let i = if isl_opt.is_some() {
                    idx(data.map_idof2dof[idofadr + k])
                } else {
                    k
                };
                let nnz = idx(packed_read_i32(ck_buf, ck.rownnz_off + i));
                if nnz > 0 {
                    let adr = idx(packed_read_i32(ck_buf, ck.rowadr_off + i));
                    l_buf[k] += ck_val[adr + nnz - 1];
                }
            }
        } else {
            let mut it = EffRank1Iter { cls: 2, i: 0, k: 0 };
            while let Some(e) = eff_rank1_next(model, data, &mut it, true) {
                if it.cls != 2 {
                    break;
                }
                let ci = e.colind();
                let rv = e.val();
                if isl_opt.is_some()
                    && data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island
                {
                    continue;
                }
                for a in 0..e.nnz {
                    let la = if isl_opt.is_some() {
                        idx(data.map_dof2idof[idx(ci[a])] - idofadr_i32)
                    } else {
                        idx(ci[a])
                    };
                    l_buf[la] += e.scale * rv[a] * rv[a];
                }
            }
        }

        for r in 0..nefc {
            let d_val = efc_d[r];
            if d_val == 0.0 {
                continue;
            }
            if is_sparse {
                let adr = idx(j_rowadr[r]);
                let nnz = idx(j_rownnz[r]);
                for a in 0..nnz {
                    let la = idx(j_colind[adr + a]);
                    let jv = j_mat[adr + a];
                    l_buf[la] += d_val * jv * jv;
                }
            } else {
                let jr = &j_mat[r * ncol..(r + 1) * ncol];
                for c in 0..ncol {
                    let jrc = jr[c];
                    if jrc != 0.0 {
                        l_buf[c] += d_val * jrc * jrc;
                    }
                }
            }
        }

        let nb = idx(data.nefmdof);
        if nb > 0 {
            if let Some(isl_idx) = isl_opt {
                if let Some(isl) = eff_island_step(data) {
                    let q_start = idx(packed_read_i32(&data.efm_L, isl.cov_adr_off + isl_idx));
                    let q_end = idx(packed_read_i32(&data.efm_L, isl.cov_adr_off + isl_idx + 1));
                    for q in q_start..q_end {
                        let k = idx(packed_read_i32(&data.efm_L, isl.cov_ind_off + q));
                        let i = idx(data.efm_dofid[k]);
                        let li = idx(data.map_dof2idof[i] - idofadr_i32);
                        eff_invert_triple_diag(model, data, i, li, l_buf);
                    }
                } else {
                    let mut lo = 0_usize;
                    let mut c = 0_usize;
                    while c + 2 < ncol {
                        let i_i32 = data.map_idof2dof[idofadr + c];
                        let i = idx(i_i32);
                        if data.efm_K_rownnz[i] > 0
                            && eff_find_dof(&data.efm_dofid, nb, i_i32, &mut lo).is_some()
                        {
                            eff_invert_triple_diag(model, data, i, c, l_buf);
                            c += 3;
                        } else {
                            c += 1;
                        }
                    }
                }
            } else {
                for k in 0..nb {
                    let i = idx(data.efm_dofid[k]);
                    eff_invert_triple_diag(model, data, i, i, l_buf);
                }
            }

            if nfold > ncol + 1 {
                eff_prec_fold_tree_blocks(
                    model,
                    data,
                    l_buf,
                    island,
                    ncol,
                    nfold - ncol - 1,
                    ck_opt.as_ref(),
                    nefc,
                    efc_d,
                    is_sparse,
                    j_mat,
                    j_rownnz,
                    j_rowadr,
                    j_colind,
                    &mut sc.fold_tree,
                );
            }
        }
    });

    true
}

/// Apply [`eff_prec`] using folded preconditioner buffer `l_buf` from [`eff_prec_fold`] (`mj_effPrecBlocks`).
pub fn eff_prec_blocks(
    model: &MjModel,
    data: &mut MjData,
    x: &mut [Real],
    b: &[Real],
    l_buf: &[Real],
) {
    if data.efm_active != 0 {
        with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
            eff_block_apply(model, data, Some(l_buf), x, b, true, &mut sc.prec);
        });
        return;
    }
    eff_prec(model, data, x, b);
}

// ------------------------------ Split-preconditioned Eisenstat `SGS` solver ------------------------------

/// Forward `3x3`-blocked scalar `SGS` sweep `u = (D + L)^-1 * rhs` on covered triples (`effBlk3Fwd`).
fn eff_blk3_fwd(
    data: &MjData,
    nb: usize,
    dofid: &[i32],
    kdiag: &[usize],
    inv_d: &[Real],
    u: &mut [Real],
    rhs: &[Real],
) {
    let rowadr = &data.efm_K_rowadr;
    let colind = &data.efm_K_colind;
    let val = &data.efm_K_val;
    for k in 0..nb {
        let i = idx(dofid[k]);
        let ra0 = idx(rowadr[i]);
        let ra1 = idx(rowadr[i + 1]);
        let ra2 = idx(rowadr[i + 2]);
        let pos = kdiag[k];
        let ci = &colind[ra0..ra0 + pos];
        let v0 = &val[ra0..ra0 + pos];
        let v1 = &val[ra1..=ra1 + pos];
        let v2 = &val[ra2..=ra2 + pos + 1];
        let mut s0: Real = 0.0;
        let mut s1: Real = 0.0;
        let mut s2: Real = 0.0;
        let mut j = 0_usize;
        while j < pos {
            let col = idx(ci[j]);
            let (u0, u1, u2) = (u[col], u[col + 1], u[col + 2]);
            s0 += v0[j] * u0 + v0[j + 1] * u1 + v0[j + 2] * u2;
            s1 += v1[j] * u0 + v1[j + 1] * u1 + v1[j + 2] * u2;
            s2 += v2[j] * u0 + v2[j + 1] * u1 + v2[j + 2] * u2;
            j += 3;
        }
        let u0 = (rhs[i] - s0) * inv_d[i];
        let u1 = (rhs[i + 1] - s1 - v1[pos] * u0) * inv_d[i + 1];
        let u2 = (rhs[i + 2] - s2 - v2[pos] * u0 - v2[pos + 1] * u1) * inv_d[i + 2];
        u[i] = u0;
        u[i + 1] = u1;
        u[i + 2] = u2;
    }
}

/// True residual `r = (D + L) * rt` on covered triples (`effBlk3Ert`).
fn eff_blk3_ert(
    data: &MjData,
    nb: usize,
    dofid: &[i32],
    kdiag: &[usize],
    d_diag: &[Real],
    r: &mut [Real],
    rt: &[Real],
) {
    let rowadr = &data.efm_K_rowadr;
    let colind = &data.efm_K_colind;
    let val = &data.efm_K_val;
    for k in 0..nb {
        let i = idx(dofid[k]);
        let ra0 = idx(rowadr[i]);
        let ra1 = idx(rowadr[i + 1]);
        let ra2 = idx(rowadr[i + 2]);
        let pos = kdiag[k];
        let ci = &colind[ra0..ra0 + pos];
        let v0 = &val[ra0..ra0 + pos];
        let v1 = &val[ra1..=ra1 + pos];
        let v2 = &val[ra2..=ra2 + pos + 1];
        let mut s0: Real = 0.0;
        let mut s1: Real = 0.0;
        let mut s2: Real = 0.0;
        let mut j = 0_usize;
        while j < pos {
            let col = idx(ci[j]);
            let (r0, r1, r2) = (rt[col], rt[col + 1], rt[col + 2]);
            s0 += v0[j] * r0 + v0[j + 1] * r1 + v0[j + 2] * r2;
            s1 += v1[j] * r0 + v1[j + 1] * r1 + v1[j + 2] * r2;
            s2 += v2[j] * r0 + v2[j + 1] * r1 + v2[j + 2] * r2;
            j += 3;
        }
        let (r0, r1, r2) = (rt[i], rt[i + 1], rt[i + 2]);
        r[i] = s0 + d_diag[i] * r0;
        r[i + 1] = s1 + v1[pos] * r0 + d_diag[i + 1] * r1;
        r[i + 2] = s2 + v2[pos] * r0 + v2[pos + 1] * r1 + d_diag[i + 2] * r2;
    }
}

/// Backward `3x3`-blocked scalar `SGS` sweep `t = (D + L^T)^-1 * p`, `w = p - Dsub * t` (`effBlk3Bwd`).
fn eff_blk3_bwd(
    data: &MjData,
    nb: usize,
    dofid: &[i32],
    kdiag: &[usize],
    inv_d: &[Real],
    d_sub: &[Real],
    t: &mut [Real],
    w: &mut [Real],
    p: &[Real],
) {
    let rowadr = &data.efm_K_rowadr;
    let rownnz = &data.efm_K_rownnz;
    let colind = &data.efm_K_colind;
    let val = &data.efm_K_val;
    for k in (0..nb).rev() {
        let i = idx(dofid[k]);
        let ra0 = idx(rowadr[i]);
        let ra1 = idx(rowadr[i + 1]);
        let ra2 = idx(rowadr[i + 2]);
        let nnz = idx(rownnz[i]);
        let pos = kdiag[k];
        let ci = &colind[ra0..ra0 + nnz];
        let v0 = &val[ra0..ra0 + nnz];
        let v1 = &val[ra1..ra1 + nnz];
        let v2 = &val[ra2..ra2 + nnz];
        let mut s0: Real = 0.0;
        let mut s1: Real = 0.0;
        let mut s2: Real = 0.0;
        let mut j = nnz;
        while j >= pos + 6 {
            j -= 3;
            let col = idx(ci[j]);
            let (t0, t1, t2) = (t[col], t[col + 1], t[col + 2]);
            s0 += v0[j] * t0 + v0[j + 1] * t1 + v0[j + 2] * t2;
            s1 += v1[j] * t0 + v1[j + 1] * t1 + v1[j + 2] * t2;
            s2 += v2[j] * t0 + v2[j + 1] * t1 + v2[j + 2] * t2;
        }
        let (p0, p1, p2) = (p[i], p[i + 1], p[i + 2]);
        let t2 = (p2 - s2) * inv_d[i + 2];
        let t1 = (p1 - s1 - v1[pos + 2] * t2) * inv_d[i + 1];
        let t0 = (p0 - s0 - v0[pos + 1] * t1 - v0[pos + 2] * t2) * inv_d[i];
        t[i] = t0;
        t[i + 1] = t1;
        t[i + 2] = t2;
        w[i] = p0 - d_sub[i] * t0;
        w[i + 1] = p1 - d_sub[i + 1] * t1;
        w[i + 2] = p2 - d_sub[i + 2] * t2;
    }
}

/// Half-solve `dst = L_U^-T * D_U^-1 * src` on uncovered trees `U` (`effUncovFwd`).
fn eff_uncov_fwd(
    model: &MjModel,
    data: &MjData,
    u_dofs: &[usize],
    inv_d: &[Real],
    sleep_filter: bool,
    dst: &mut [Real],
    src: &[Real],
) {
    for &i in u_dofs {
        dst[i] = src[i];
    }
    for &i in u_dofs.iter().rev() {
        if sleep_filter && data.tree_awake[idx(model.dof_treeid[i])] == 0 {
            continue;
        }
        let mstart = idx(model.M_rowadr[i]);
        let mdiag = mstart + idx(model.M_rownnz[i]) - 1;
        let vi = dst[i];
        if mstart < mdiag && vi != 0.0 {
            for a in mstart..mdiag {
                dst[idx(model.M_colind[a])] -= data.qH[a] * vi;
            }
        }
    }
    for &i in u_dofs {
        dst[i] *= inv_d[i];
    }
}

/// Solve `(M + B) * x = r_io` by split-preconditioned Eisenstat `SGS` `CG` (`effSolveSGS`).
#[allow(clippy::float_cmp)]
fn eff_solve_sgs(
    model: &MjModel,
    data: &mut MjData,
    x: &mut [Real],
    r_io: &mut [Real],
    bn: Real,
    tol: Real,
    capped: &mut bool,
    sgs: &mut SgsScratch,
    con_k_btri: &mut Vec<Real>,
) -> bool {
    let nv = mjsize_usize(model.nv);
    let nb = idx(data.nefmdof);
    if nb == 0 || efm_general_csr(data) {
        return false;
    }
    let mut it_ext = EffRank1Iter::default();
    let mf_scratch = eff_mul_add_scratch(model, data);
    let has_rank1 = eff_rank1_next(model, data, &mut it_ext, true).is_some();
    let has_mf = mf_scratch > 0;
    let nu_max = nv - 3 * nb;
    let need = c_stack_frame_bytes()
        + 8 * eff_num_bytes(nv)
        + eff_int_bytes(nb)
        + eff_int_bytes(nu_max)
        + c_stack_bytes(size_of::<u8>() * nv, align_of::<u8>())
        + mf_scratch;
    if data.arena.bytes_available() < need {
        return false;
    }

    let mark = stack_mark(&mut data.arena);
    stack_account::<u8>(&mut data.arena, nv);
    stack_account::<i32>(&mut data.arena, nb.max(1));

    reuse_zero(&mut sgs.in_c, nv);
    reuse_zero(&mut sgs.kdiag, nb);
    let in_c = &mut sgs.in_c;
    let kdiag = &mut sgs.kdiag;

    {
        let dofid = &data.efm_dofid;
        let k_rowadr = &data.efm_K_rowadr;
        let k_rownnz = &data.efm_K_rownnz;
        let k_colind = &data.efm_K_colind;
        let has_fluid = !data.efm_fluid.is_empty();

        for k in 0..nb {
            let i_i32 = dofid[k];
            let i = idx(i_i32);
            if model.tree_dofnum[idx(model.dof_treeid[i])] != 3 {
                stack_free(&mut data.arena, mark);
                return false;
            }
            for r in 0..3 {
                let mstart = idx(model.M_rowadr[i + r]);
                let mdiag = mstart + idx(model.M_rownnz[i + r]) - 1;
                for a in mstart..mdiag {
                    if data.M[a] != 0.0 || (has_fluid && data.efm_fluid[a] != 0.0) {
                        stack_free(&mut data.arena, mark);
                        return false;
                    }
                }
            }
            let nnz = idx(k_rownnz[i]);
            let ci = &k_colind[idx(k_rowadr[i])..idx(k_rowadr[i]) + nnz];
            let mut lo = 0_usize;
            let mut hi = nnz / 3;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if ci[3 * mid] < i_i32 {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let pos = 3 * lo;
            if pos + 2 >= nnz || ci[pos] != i_i32 {
                stack_free(&mut data.arena, mark);
                return false;
            }
            kdiag[k] = pos;
            in_c[i] = true;
            in_c[i + 1] = true;
            in_c[i + 2] = true;
        }
    }

    stack_account::<i32>(&mut data.arena, nu_max.max(1));
    reuse_cap(&mut sgs.u_dofs, nu_max);
    if nu_max > 0 {
        for (i, &cov) in in_c.iter().enumerate() {
            if !cov {
                sgs.u_dofs.push(i);
            }
        }
    }
    let u_dofs = sgs.u_dofs.as_slice();
    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && idx(data.nv_awake) < nv;

    for _ in 0..8 {
        stack_account::<Real>(&mut data.arena, nv);
    }
    reuse_zero(&mut sgs.rt, nv);
    reuse_zero(&mut sgs.p, nv);
    reuse_zero(&mut sgs.t, nv);
    reuse_zero(&mut sgs.w, nv);
    reuse_zero(&mut sgs.q, nv);
    reuse_zero(&mut sgs.d_diag, nv);
    reuse_zero(&mut sgs.inv_d, nv);
    reuse_zero(&mut sgs.d_sub, nv);
    let rt = &mut sgs.rt;
    let p = &mut sgs.p;
    let t = &mut sgs.t;
    let w = &mut sgs.w;
    let q = &mut sgs.q;
    let d_diag = &mut sgs.d_diag;
    let inv_d = &mut sgs.inv_d;
    let d_sub = &mut sgs.d_sub;

    {
        let has_diag = !data.efm_diag.is_empty();
        let has_fluid = !data.efm_fluid.is_empty();
        let has_sdiag = !data.efm_sdiag.is_empty();
        for k in 0..nb {
            let i = idx(data.efm_dofid[k]);
            let pos = kdiag[k];
            for r in 0..3 {
                let row = i + r;
                let mdiag = idx(model.M_rowadr[row] + model.M_rownnz[row] - 1);
                let diag_df = (if has_diag { data.efm_diag[row] } else { 0.0 })
                    + (if has_fluid {
                        data.efm_fluid[mdiag]
                    } else {
                        0.0
                    });
                let d0 =
                    data.M[mdiag] + diag_df + data.efm_K_val[idx(data.efm_K_rowadr[row]) + pos + r];
                let extra = if has_sdiag {
                    mju_max(0.0, data.efm_sdiag[row] - diag_df)
                } else {
                    0.0
                };
                let di = mju_max(MJ_MINVAL, d0 + extra);
                d_diag[row] = di;
                inv_d[row] = 1.0 / di;
                d_sub[row] = 2.0 * di - d0;
            }
        }
    }

    for &i in u_dofs {
        if sleep_filter && data.tree_awake[idx(model.dof_treeid[i])] == 0 {
            d_diag[i] = 1.0;
            inv_d[i] = 1.0;
        } else {
            let inv = mju_max(MJ_MINVAL, data.qHDiagInv[i]);
            inv_d[i] = inv;
            d_diag[i] = 1.0 / inv;
        }
    }

    eff_blk3_fwd(data, nb, &data.efm_dofid, kdiag, inv_d, rt, r_io);
    if !u_dofs.is_empty() {
        eff_uncov_fwd(model, data, u_dofs, inv_d, sleep_filter, rt, r_io);
    }

    let mut rho: Real = 0.0;
    for i in 0..nv {
        p[i] = d_diag[i] * rt[i];
        rho += rt[i] * p[i];
    }
    let mut ratio: Real = if rho > 0.0 { bn / rho } else { 1.0 };
    let mut rho_check = rho;
    let max_iter = usize::try_from(model.opt.iterations.max(0)).unwrap_or(0);

    for it in 0..max_iter {
        eff_blk3_bwd(data, nb, &data.efm_dofid, kdiag, inv_d, d_sub, t, w, p);

        for &i in u_dofs {
            w[i] = 0.0;
            if sleep_filter && data.tree_awake[idx(model.dof_treeid[i])] == 0 {
                t[i] = p[i];
                continue;
            }
            let mut ti = p[i] * inv_d[i];
            let mstart = idx(model.M_rowadr[i]);
            let mdiag = mstart + idx(model.M_rownnz[i]) - 1;
            for a in mstart..mdiag {
                ti -= data.qH[a] * t[idx(model.M_colind[a])];
            }
            t[i] = ti;
        }

        if has_rank1 {
            eff_mul_add_rank1(model, data, w, t, true, con_k_btri);
        }
        if has_mf {
            eff_mul_add_matrix_free(model, data, w, t);
        }
        {
            let has_diag = !data.efm_diag.is_empty();
            let has_fluid = !data.efm_fluid.is_empty();
            for &i in u_dofs {
                let mstart = idx(model.M_rowadr[i]);
                let mdiag = mstart + idx(model.M_rownnz[i]) - 1;
                let ti = t[i];
                let mut acc = (data.M[mdiag]
                    + (if has_diag { data.efm_diag[i] } else { 0.0 })
                    + (if has_fluid {
                        data.efm_fluid[mdiag]
                    } else {
                        0.0
                    }))
                    * ti;
                for a in mstart..mdiag {
                    let c = idx(model.M_colind[a]);
                    let mv = if has_fluid {
                        data.M[a] + data.efm_fluid[a]
                    } else {
                        data.M[a]
                    };
                    acc += mv * t[c];
                    w[c] += mv * ti;
                }
                w[i] += acc;
            }
        }

        eff_blk3_fwd(data, nb, &data.efm_dofid, kdiag, inv_d, q, w);
        if !u_dofs.is_empty() {
            eff_uncov_fwd(model, data, u_dofs, inv_d, sleep_filter, q, w);
        }

        for k in 0..nb {
            let i = idx(data.efm_dofid[k]);
            q[i] += t[i];
            q[i + 1] += t[i + 1];
            q[i + 2] += t[i + 2];
        }
        let pq = dot(p, q);
        if pq <= 0.0 {
            *capped = false;
            break;
        }
        let alpha = rho / pq;
        let mut rho_new: Real = 0.0;
        for i in 0..nv {
            x[i] += alpha * t[i];
            let rti = rt[i] - alpha * q[i];
            rt[i] = rti;
            rho_new += d_diag[i] * rti * rti;
        }
        if rho_new <= 0.0 {
            *capped = false;
            break;
        }

        if ratio * rho_new < 4.0 * tol
            || rho_new < f64_to_real(1e-4) * rho_check
            || it + 1 == max_iter
        {
            eff_blk3_ert(data, nb, &data.efm_dofid, kdiag, d_diag, r_io, rt);
            for &i in u_dofs {
                let ri = d_diag[i] * rt[i];
                r_io[i] = ri;
                if sleep_filter && data.tree_awake[idx(model.dof_treeid[i])] == 0 {
                    continue;
                }
                let mstart = idx(model.M_rowadr[i]);
                let mdiag = mstart + idx(model.M_rownnz[i]) - 1;
                if mstart < mdiag && ri != 0.0 {
                    for a in mstart..mdiag {
                        r_io[idx(model.M_colind[a])] += data.qH[a] * ri;
                    }
                }
            }
            let rr = dot(&r_io[..nv], &r_io[..nv]);
            if rr < tol {
                *capped = false;
                break;
            }
            ratio = rr / rho_new;
            rho_check = rho_new;
        }

        let beta = rho_new / rho;
        for i in 0..nv {
            p[i] = d_diag[i] * rt[i] + beta * p[i];
        }
        rho = rho_new;
    }

    stack_free(&mut data.arena, mark);
    true
}

// ------------------------------ Lower-triangular metric `CSR` assembly & direct/iterative solvers ------------------------------

/// Scratch stack bytes [`eff_lower`] requires for an island of size `nv` with `(nr1, n_r)` from
/// [`eff_lower_cap`] (`mj_effLowerScratch`).
#[inline]
#[must_use]
pub const fn eff_lower_scratch(nv: usize, nr1: usize, n_r: usize) -> usize {
    if nv == 0 || n_r == 0 {
        return 0;
    }
    if nr1 == 0 {
        return c_stack_frame_bytes() + eff_num_bytes(nv);
    }
    let n_int = 2 * nv + (nr1 + 2) + 2 * n_r;
    let n_num = 2 * n_r + nv;
    c_stack_frame_bytes() + eff_int_bytes(n_int) + eff_num_bytes(n_num)
}

/// Upper bound on nonzeros in the lower-triangular + diagonal `CSR` of discrete metric `S`
/// (or `M + S` when `flg_add_m` is true), populating `*nr1_out`, `*n_r_out`, and `*flg_con_k_out`
/// (`mj_effLowerCap`).
///
/// # Panics
/// Panics if a multi-`DoF` rank-1 coupling row spans across distinct constraint islands.
fn eff_lower_cap_inner(
    model: &MjModel,
    data: &mut MjData,
    island: i32,
    flg_add_m: bool,
    nr1_out: &mut usize,
    n_r_out: &mut usize,
    flg_con_k_out: &mut bool,
    low: &mut LowerScratch,
    con_k_btri: &mut Vec<Real>,
) -> usize {
    let isl_opt = usize::try_from(island).ok();
    let nv = isl_opt.map_or_else(|| mjsize_usize(model.nv), |isl| idx(data.island_nv[isl]));
    if nv == 0 {
        *nr1_out = 0;
        *n_r_out = 0;
        *flg_con_k_out = false;
        return 0;
    }
    let idofadr_i32 = isl_opt.map_or(0, |isl| data.island_idofadr[isl]);
    let idofadr = idx(idofadr_i32);

    let ck_opt = eff_con_k_ready(data, con_k_btri);
    let use_con_k = ck_opt.is_some();
    *flg_con_k_out = use_con_k;

    let mut nr1 = 0_usize;
    let mut n_r = 0_usize;
    let mut n1 = 0_usize;
    let mut tlow = 0_usize;
    let mut it = EffRank1Iter::default();
    while let Some(e) = eff_rank1_next(model, data, &mut it, !use_con_k) {
        let ci = e.colind();
        if isl_opt.is_some() && data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island {
            continue;
        }
        if e.nnz == 1 {
            n1 += 1;
            continue;
        }
        nr1 += 1;
        n_r += e.nnz;
        tlow += e.nnz * (e.nnz + 1) / 2;
    }
    *nr1_out = nr1;
    *n_r_out = if nr1 > 0 { n_r } else { n1 };

    let mut kcap = idx(data.nefmK) / 2;
    if isl_opt.is_some() && data.nefmK > 0 {
        let mut ksum = 0_usize;
        for i in 0..nv {
            ksum += idx(data.efm_K_rownnz[idx(data.map_idof2dof[idofadr + i])]);
        }
        kcap = ksum / 2;
    }

    let mut m_offdiag = 0_usize;
    if flg_add_m || !data.efm_fluid.is_empty() {
        if isl_opt.is_some() {
            for i in 0..nv {
                m_offdiag += idx(model.M_rownnz[idx(data.map_idof2dof[idofadr + i])] - 1);
            }
        } else {
            m_offdiag = mjsize_usize(model.nC) - nv;
        }
    }

    let mut con_k_cap = 0_usize;
    if let Some(ref ck) = ck_opt {
        if isl_opt.is_some() {
            for i in 0..nv {
                let gdof = idx(data.map_idof2dof[idofadr + i]);
                con_k_cap += idx(packed_read_i32(&data.efm_conK, ck.rownnz_off + gdof));
            }
        } else {
            con_k_cap = ck.nnz;
        }
    }

    if nr1 == 0 || n_r == 0 {
        return kcap + con_k_cap + nv + m_offdiag;
    }

    let count_ints = 3 * nv + (nr1 + 1) + 2 * n_r;
    if data.arena.bytes_available() < c_stack_frame_bytes() + eff_int_bytes(count_ints) {
        return kcap + con_k_cap + tlow + nv + m_offdiag;
    }

    let mark = stack_mark(&mut data.arena);
    stack_account::<i32>(&mut data.arena, count_ints.max(1));

    reuse_zero(&mut low.r_rowadr, nr1 + 1);
    reuse_zero(&mut low.r_colind, n_r);
    reuse_zero(&mut low.rt_rownnz, nv);
    reuse_zero(&mut low.rt_rowadr, nv);
    reuse_zero(&mut low.rt_rowid, n_r);
    reuse_fill(&mut low.marker, nv, -1_i32);
    let r_rowadr = &mut low.r_rowadr;
    let r_colind = &mut low.r_colind;
    let rt_rownnz = &mut low.rt_rownnz;
    let rt_rowadr = &mut low.rt_rowadr;
    let rt_rowid = &mut low.rt_rowid;
    let marker = &mut low.marker;

    let mut radr = 0_usize;
    let mut rid = 0_usize;
    it = EffRank1Iter::default();
    while let Some(e) = eff_rank1_next(model, data, &mut it, !use_con_k) {
        let ci = e.colind();
        if isl_opt.is_some() && data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island {
            continue;
        }
        if e.nnz == 1 {
            continue;
        }
        r_rowadr[rid] = radr;
        rid += 1;
        for &r_raw in &ci[..e.nnz] {
            let lr_i32 = if isl_opt.is_some() {
                data.map_dof2idof[idx(r_raw)] - idofadr_i32
            } else {
                r_raw
            };
            let lr = usize::try_from(lr_i32).expect("metric rank-1 term spans islands");
            assert!(lr < nv, "metric rank-1 term spans islands");
            r_colind[radr] = lr;
            radr += 1;
            rt_rownnz[lr] += 1;
        }
    }
    r_rowadr[nr1] = radr;

    let mut tadr = 0_usize;
    for i in 0..nv {
        rt_rowadr[i] = tadr;
        tadr += rt_rownnz[i];
        rt_rownnz[i] = 0;
    }
    for r in 0..nr1 {
        for &lr in &r_colind[r_rowadr[r]..r_rowadr[r + 1]] {
            let pos = rt_rowadr[lr] + rt_rownnz[lr];
            rt_rownnz[lr] += 1;
            rt_rowid[pos] = r;
        }
    }

    let mut cap = 0_usize;
    let has_m_or_fluid = flg_add_m || !data.efm_fluid.is_empty();
    for i in 0..nv {
        let i_i32 = to_i32(i);
        let gdof = if isl_opt.is_some() {
            idx(data.map_idof2dof[idofadr + i])
        } else {
            i
        };
        if data.nefmK > 0 {
            let fa = idx(data.efm_K_rowadr[gdof]);
            let fe = fa + idx(data.efm_K_rownnz[gdof]);
            for a in fa..fe {
                let lc_i32 = if isl_opt.is_some() {
                    data.map_dof2idof[idx(data.efm_K_colind[a])] - idofadr_i32
                } else {
                    data.efm_K_colind[a]
                };
                if lc_i32 >= i_i32 {
                    break;
                }
                let lc = idx(lc_i32);
                if marker[lc] != i_i32 {
                    marker[lc] = i_i32;
                    cap += 1;
                }
            }
        }
        if has_m_or_fluid {
            let ga = idx(model.M_rowadr[gdof]);
            let ge = ga + idx(model.M_rownnz[gdof]);
            for a in ga..ge {
                let lc_i32 = if isl_opt.is_some() {
                    data.map_dof2idof[idx(model.M_colind[a])] - idofadr_i32
                } else {
                    model.M_colind[a]
                };
                if lc_i32 >= i_i32 {
                    break;
                }
                let lc = idx(lc_i32);
                if marker[lc] != i_i32 {
                    marker[lc] = i_i32;
                    cap += 1;
                }
            }
        }
        if let Some(ref ck) = ck_opt {
            let ca = idx(packed_read_i32(&data.efm_conK, ck.rowadr_off + gdof));
            let ce = ca + idx(packed_read_i32(&data.efm_conK, ck.rownnz_off + gdof));
            for a in ca..ce {
                let col_raw = packed_read_i32(&data.efm_conK, ck.colind_off + a);
                let lc_i32 = if isl_opt.is_some() {
                    data.map_dof2idof[idx(col_raw)] - idofadr_i32
                } else {
                    col_raw
                };
                if lc_i32 >= i_i32 {
                    break;
                }
                let lc = idx(lc_i32);
                if marker[lc] != i_i32 {
                    marker[lc] = i_i32;
                    cap += 1;
                }
            }
        }
        let te = rt_rowadr[i] + rt_rownnz[i];
        for &r in &rt_rowid[rt_rowadr[i]..te] {
            for &lc in &r_colind[r_rowadr[r]..r_rowadr[r + 1]] {
                if lc < i && marker[lc] != i_i32 {
                    marker[lc] = i_i32;
                    cap += 1;
                }
            }
        }
        cap += 1;
    }

    stack_free(&mut data.arena, mark);
    cap
}

/// Upper bound on nonzeros in the lower-triangular + diagonal `CSR` of discrete metric `S`
/// (or `M + S` when `flg_add_m` is true), populating `*nr1_out`, `*n_r_out`, and `*flg_con_k_out`
/// (`mj_effLowerCap`).
///
/// # Panics
/// Panics if a multi-`DoF` rank-1 coupling row spans across distinct constraint islands.
pub fn eff_lower_cap(
    model: &MjModel,
    data: &mut MjData,
    island: i32,
    flg_add_m: bool,
    nr1_out: &mut usize,
    n_r_out: &mut usize,
    flg_con_k_out: &mut bool,
) -> usize {
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        eff_lower_cap_inner(
            model,
            data,
            island,
            flg_add_m,
            nr1_out,
            n_r_out,
            flg_con_k_out,
            &mut sc.lower,
            &mut sc.con_k_btri,
        )
    })
}

#[allow(clippy::float_cmp)]
fn eff_lower_inner(
    model: &MjModel,
    data: &mut MjData,
    island: i32,
    flg_add_m: bool,
    nr1: usize,
    n_r: usize,
    flg_con_k: bool,
    s_rownnz: &mut [i32],
    s_rowadr: &mut [i32],
    s_colind: &mut [i32],
    s_val: &mut [Real],
    low: &mut LowerScratch,
) -> usize {
    let isl_opt = usize::try_from(island).ok();
    let nv = isl_opt.map_or_else(|| mjsize_usize(model.nv), |isl| idx(data.island_nv[isl]));
    if nv == 0 {
        return 0;
    }
    let idofadr_i32 = isl_opt.map_or(0, |isl| data.island_idofadr[isl]);
    let idofadr = idx(idofadr_i32);

    let ck_opt = if flg_con_k {
        assert!(
            eff_con_k_reserved(data) && data.efm_conK[0] == EFF_CONK_READY,
            "eff_lower flg_con_k set without ready efm_conK"
        );
        Some(EffConKLayout::unpack(&data.efm_conK))
    } else {
        None
    };

    let has_diag = !data.efm_diag.is_empty();
    let has_fluid = !data.efm_fluid.is_empty();
    let has_m_or_fluid = flg_add_m || has_fluid;

    if nr1 == 0 {
        let mut d1_mark: Option<StackMark> = None;
        let has_d1 = n_r > 0;
        if has_d1 {
            let mark = stack_mark(&mut data.arena);
            stack_account::<Real>(&mut data.arena, nv);
            reuse_zero(&mut low.d1_diag, nv);
            d1_mark = Some(mark);

            let mut it = EffRank1Iter::default();
            while let Some(e) = eff_rank1_next(model, data, &mut it, !flg_con_k) {
                let ci = e.colind();
                if isl_opt.is_some()
                    && data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island
                {
                    continue;
                }
                let r0 = ci[0];
                let lr_i32 = if isl_opt.is_some() {
                    data.map_dof2idof[idx(r0)] - idofadr_i32
                } else {
                    r0
                };
                let lr = usize::try_from(lr_i32).expect("metric rank-1 mismatch in eff_lower");
                assert!(e.nnz == 1 && lr < nv, "metric rank-1 mismatch in eff_lower");
                let v = e.val()[0];
                low.d1_diag[lr] += (e.scale * v) * v;
            }
        }

        let mut adr = 0_usize;
        for i in 0..nv {
            let i_i32 = to_i32(i);
            let nv_i32 = to_i32(nv);
            s_rowadr[i] = to_i32(adr);
            let gdof = if isl_opt.is_some() {
                idx(data.map_idof2dof[idofadr + i])
            } else {
                i
            };
            let mut diag = (if has_diag { data.efm_diag[gdof] } else { 0.0 })
                + (if has_d1 { low.d1_diag[i] } else { 0.0 });
            let mut fa = if data.nefmK > 0 {
                idx(data.efm_K_rowadr[gdof])
            } else {
                0
            };
            let fe = fa
                + if data.nefmK > 0 {
                    idx(data.efm_K_rownnz[gdof])
                } else {
                    0
                };
            let mut ga = if has_m_or_fluid {
                idx(model.M_rowadr[gdof])
            } else {
                0
            };
            let ge = ga
                + if has_m_or_fluid {
                    idx(model.M_rownnz[gdof])
                } else {
                    0
                };
            let mut ca = ck_opt.as_ref().map_or(0, |ck| {
                idx(packed_read_i32(&data.efm_conK, ck.rowadr_off + gdof))
            });
            let ce = ca
                + ck_opt.as_ref().map_or(0, |ck| {
                    idx(packed_read_i32(&data.efm_conK, ck.rownnz_off + gdof))
                });

            while fa < fe || ga < ge || ca < ce {
                let cf = if fa < fe {
                    let c_raw = data.efm_K_colind[fa];
                    if isl_opt.is_some() {
                        data.map_dof2idof[idx(c_raw)] - idofadr_i32
                    } else {
                        c_raw
                    }
                } else {
                    nv_i32
                };
                let cg = if ga < ge {
                    let c_raw = model.M_colind[ga];
                    if isl_opt.is_some() {
                        data.map_dof2idof[idx(c_raw)] - idofadr_i32
                    } else {
                        c_raw
                    }
                } else {
                    nv_i32
                };
                let cc = if ca < ce {
                    let ck = ck_opt.as_ref().expect("ca < ce implies ck_opt");
                    let c_raw = packed_read_i32(&data.efm_conK, ck.colind_off + ca);
                    if isl_opt.is_some() {
                        data.map_dof2idof[idx(c_raw)] - idofadr_i32
                    } else {
                        c_raw
                    }
                } else {
                    nv_i32
                };

                let col = cf.min(cg).min(cc);
                let mut val: Real = 0.0;
                if cf == col {
                    val += data.efm_K_val[fa];
                    fa += 1;
                }
                if cg == col {
                    if flg_add_m {
                        val += data.M[ga];
                    }
                    if has_fluid {
                        val += data.efm_fluid[ga];
                    }
                    ga += 1;
                }
                if cc == col {
                    let ck = ck_opt.as_ref().expect("cc == col implies ck_opt");
                    val += data.efm_conK[ck.val_off + ca];
                    ca += 1;
                }

                match col.cmp(&i_i32) {
                    Ordering::Less => {
                        s_colind[adr] = col;
                        s_val[adr] = val;
                        adr += 1;
                    }
                    Ordering::Equal => {
                        diag += val;
                        break;
                    }
                    Ordering::Greater => break,
                }
            }

            if diag != 0.0 || flg_add_m {
                s_colind[adr] = i_i32;
                s_val[adr] = diag;
                adr += 1;
            }
            s_rownnz[i] = to_i32(adr) - s_rowadr[i];
        }

        if let Some(mark) = d1_mark {
            stack_free(&mut data.arena, mark);
        }
        return adr;
    }

    let n_int = 2 * nv + (nr1 + 2) + 2 * n_r;
    let n_num = 2 * n_r + nv;
    let mark = stack_mark(&mut data.arena);
    stack_account::<i32>(&mut data.arena, n_int.max(1));
    stack_account::<Real>(&mut data.arena, n_num);

    reuse_zero(&mut low.rt_rownnz, nv);
    reuse_zero(&mut low.rt_rowadr, nv + 1);
    reuse_zero(&mut low.r_rowadr, nr1 + 1);
    reuse_zero(&mut low.r_colind, n_r);
    reuse_zero(&mut low.rt_rowid, n_r);
    reuse_zero(&mut low.r_val, n_r);
    reuse_zero(&mut low.rt_sval, n_r);
    reuse_zero(&mut low.d1_diag, nv);
    let rt_rownnz = &mut low.rt_rownnz;
    let rt_rowadr = &mut low.rt_rowadr;
    let r_rowadr = &mut low.r_rowadr;
    let r_colind = &mut low.r_colind;
    let rt_rowid = &mut low.rt_rowid;
    let r_val = &mut low.r_val;
    let rt_sval = &mut low.rt_sval;
    let d1_diag = &mut low.d1_diag;
    let mut has_d1 = false;

    let mut radr = 0_usize;
    let mut rid = 0_usize;
    let mut it = EffRank1Iter::default();
    while let Some(e) = eff_rank1_next(model, data, &mut it, !flg_con_k) {
        let ci = e.colind();
        let rv = e.val();
        if isl_opt.is_some() && data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island {
            continue;
        }
        if e.nnz == 1 {
            let r0 = ci[0];
            let lr_i32 = if isl_opt.is_some() {
                data.map_dof2idof[idx(r0)] - idofadr_i32
            } else {
                r0
            };
            let lr = usize::try_from(lr_i32).expect("metric rank-1 term spans islands");
            assert!(lr < nv, "metric rank-1 term spans islands");
            has_d1 = true;
            let v = rv[0];
            d1_diag[lr] += (e.scale * v) * v;
            continue;
        }
        assert!(
            rid < nr1 && radr + e.nnz <= n_r,
            "metric rank-1 count exceeded eff_lower_cap"
        );
        r_rowadr[rid] = radr;
        rid += 1;
        for j in 0..e.nnz {
            let r_raw = ci[j];
            let lr_i32 = if isl_opt.is_some() {
                data.map_dof2idof[idx(r_raw)] - idofadr_i32
            } else {
                r_raw
            };
            let lr = usize::try_from(lr_i32).expect("metric rank-1 term spans islands");
            assert!(lr < nv, "metric rank-1 term spans islands");
            r_colind[radr] = lr;
            r_val[radr] = rv[j];
            radr += 1;
            rt_rownnz[lr] += 1;
        }
    }
    r_rowadr[rid] = radr;

    let mut tadr = 0_usize;
    for i in 0..nv {
        rt_rowadr[i] = tadr;
        tadr += rt_rownnz[i];
        rt_rownnz[i] = 0;
    }
    rt_rowadr[nv] = tadr;

    it = EffRank1Iter::default();
    rid = 0;
    while let Some(e) = eff_rank1_next(model, data, &mut it, !flg_con_k) {
        let ci = e.colind();
        let rv = e.val();
        if isl_opt.is_some() && data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island {
            continue;
        }
        if e.nnz == 1 {
            continue;
        }
        let r = rid;
        rid += 1;
        for j in 0..e.nnz {
            let lr = r_colind[r_rowadr[r] + j];
            let w = rt_rowadr[lr] + rt_rownnz[lr];
            rt_rownnz[lr] += 1;
            rt_rowid[w] = r;
            rt_sval[w] = e.scale * rv[j];
        }
    }

    reuse_fill(&mut low.marker, nv, -1_i32);
    let marker = &mut low.marker;
    let mut adr = 0_usize;
    for i in 0..nv {
        let i_i32 = to_i32(i);
        let start = adr;
        s_rowadr[i] = to_i32(start);
        let gdof = if isl_opt.is_some() {
            idx(data.map_idof2dof[idofadr + i])
        } else {
            i
        };
        let mut diag = (if has_diag { data.efm_diag[gdof] } else { 0.0 })
            + (if has_d1 { d1_diag[i] } else { 0.0 });

        if data.nefmK > 0 {
            let fa = idx(data.efm_K_rowadr[gdof]);
            let fe = fa + idx(data.efm_K_rownnz[gdof]);
            for a in fa..fe {
                let lc_i32 = if isl_opt.is_some() {
                    data.map_dof2idof[idx(data.efm_K_colind[a])] - idofadr_i32
                } else {
                    data.efm_K_colind[a]
                };
                let v = data.efm_K_val[a];
                match lc_i32.cmp(&i_i32) {
                    Ordering::Less => {
                        let slot = adr;
                        adr += 1;
                        marker[idx(lc_i32)] = to_i32(slot);
                        s_colind[slot] = lc_i32;
                        s_val[slot] = v;
                    }
                    Ordering::Equal => {
                        diag += v;
                        break;
                    }
                    Ordering::Greater => break,
                }
            }
        }

        if has_m_or_fluid {
            let ga = idx(model.M_rowadr[gdof]);
            let ge = ga + idx(model.M_rownnz[gdof]);
            for a in ga..ge {
                let lc_i32 = if isl_opt.is_some() {
                    data.map_dof2idof[idx(model.M_colind[a])] - idofadr_i32
                } else {
                    model.M_colind[a]
                };
                let v = (if flg_add_m { data.M[a] } else { 0.0 })
                    + (if has_fluid { data.efm_fluid[a] } else { 0.0 });
                match lc_i32.cmp(&i_i32) {
                    Ordering::Less => {
                        let lc = idx(lc_i32);
                        let slot_raw = marker[lc];
                        if slot_raw < 0 {
                            let slot = adr;
                            adr += 1;
                            marker[lc] = to_i32(slot);
                            s_colind[slot] = lc_i32;
                            s_val[slot] = v;
                        } else {
                            s_val[idx(slot_raw)] += v;
                        }
                    }
                    Ordering::Equal => {
                        diag += v;
                        break;
                    }
                    Ordering::Greater => break,
                }
            }
        }

        if let Some(ref ck) = ck_opt {
            let ca = idx(packed_read_i32(&data.efm_conK, ck.rowadr_off + gdof));
            let ce = ca + idx(packed_read_i32(&data.efm_conK, ck.rownnz_off + gdof));
            for a in ca..ce {
                let col_raw = packed_read_i32(&data.efm_conK, ck.colind_off + a);
                let lc_i32 = if isl_opt.is_some() {
                    data.map_dof2idof[idx(col_raw)] - idofadr_i32
                } else {
                    col_raw
                };
                let v = data.efm_conK[ck.val_off + a];
                match lc_i32.cmp(&i_i32) {
                    Ordering::Less => {
                        let lc = idx(lc_i32);
                        let slot_raw = marker[lc];
                        if slot_raw < 0 {
                            let slot = adr;
                            adr += 1;
                            marker[lc] = to_i32(slot);
                            s_colind[slot] = lc_i32;
                            s_val[slot] = v;
                        } else {
                            s_val[idx(slot_raw)] += v;
                        }
                    }
                    Ordering::Equal => {
                        diag += v;
                        break;
                    }
                    Ordering::Greater => break,
                }
            }
        }

        let te = rt_rowadr[i + 1];
        for k in rt_rowadr[i]..te {
            let r = rt_rowid[k];
            let s_jr = rt_sval[k];
            for a in r_rowadr[r]..r_rowadr[r + 1] {
                let lc = r_colind[a];
                match lc.cmp(&i) {
                    Ordering::Less => {
                        let v = s_jr * r_val[a];
                        let slot_raw = marker[lc];
                        if slot_raw < 0 {
                            let slot = adr;
                            adr += 1;
                            marker[lc] = to_i32(slot);
                            s_colind[slot] = to_i32(lc);
                            s_val[slot] = v;
                        } else {
                            s_val[idx(slot_raw)] += v;
                        }
                    }
                    Ordering::Equal => {
                        diag += s_jr * r_val[a];
                    }
                    Ordering::Greater => {}
                }
            }
        }

        for &c_raw in &s_colind[start..adr] {
            marker[idx(c_raw)] = -1;
        }
        sort_sparse_row(
            adr - start,
            &mut s_colind[start..adr],
            &mut s_val[start..adr],
        );

        if diag != 0.0 || flg_add_m {
            s_colind[adr] = i_i32;
            s_val[adr] = diag;
            adr += 1;
        }
        s_rownnz[i] = to_i32(adr) - s_rowadr[i];
    }

    stack_free(&mut data.arena, mark);
    adr
}

/// Assemble the lower-triangular + diagonal `CSR` of discrete metric `S` (or `M + S` when
/// `flg_add_m` is true), returning total `nnz` (`mj_effLower`).
///
/// # Panics
/// Panics if `flg_con_k` is set without a ready `data.efm_conK` buffer, or if `(nr1, n_r)` do not
/// match the preceding [`eff_lower_cap`] call.
pub fn eff_lower(
    model: &MjModel,
    data: &mut MjData,
    island: i32,
    flg_add_m: bool,
    nr1: usize,
    n_r: usize,
    flg_con_k: bool,
    s_rownnz: &mut [i32],
    s_rowadr: &mut [i32],
    s_colind: &mut [i32],
    s_val: &mut [Real],
) -> usize {
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        eff_lower_inner(
            model,
            data,
            island,
            flg_add_m,
            nr1,
            n_r,
            flg_con_k,
            s_rownnz,
            s_rowadr,
            s_colind,
            s_val,
            &mut sc.lower,
        )
    })
}

/// True when [`eff_mul_add`] applies any matrix-free flex operator not assembled into `efm_K` (`effMatrixFree`).
fn eff_matrix_free(model: &MjModel, data: &MjData) -> bool {
    let gen_csr = efm_general_csr(data);
    if gen_csr
        || (model_disabled(model, DisableFlags::SPRING)
            && model_disabled(model, DisableFlags::DAMPER))
    {
        return false;
    }
    let interp_asm = data.nefmK > 0 && flex_interp_assemblable(model);
    let nflex = mjsize_usize(model.nflex);
    (0..nflex).any(|f| flex_matrix_free(model, data, f, interp_asm, gen_csr))
}

#[inline]
fn eff_chol_has_dof(dofid: &[i32], nb: usize, dof: i32) -> bool {
    let mut lo = 0_usize;
    let mut hi = nb;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        let start = dofid[mid];
        if dof < start {
            hi = mid;
        } else if dof >= start + 3 {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

/// True when `effChol + qH` cover all covered-tree inertia blocks and active rank-1 couplings
/// without omitting off-diagonals (`effCholCoversMetric`).
#[allow(clippy::float_cmp)]
fn eff_chol_covers_metric(model: &MjModel, data: &MjData) -> bool {
    let nb = idx(data.nefmdof);
    let dofid = &data.efm_dofid;

    for k in 0..nb {
        if model.tree_dofnum[idx(model.dof_treeid[idx(dofid[k])])] != 3 {
            return false;
        }
    }

    let nefmcon = idx(data.nefmcon);
    if nefmcon > 0 && 3 * nb < mjsize_usize(model.nv) {
        let mut adr = 0_usize;
        while adr < nefmcon {
            let nnz = idx(data.efm_con_ind[adr]);
            let scale = data.efm_con_val[adr];
            let ci = &data.efm_con_ind[adr + 2..adr + 2 + nnz];
            adr += 2 + nnz;
            if scale <= 0.0 {
                continue;
            }
            for &c in ci {
                if !eff_chol_has_dof(dofid, nb, c) {
                    return false;
                }
            }
        }
    }

    for t in 0..idx(data.nefmT) {
        if data.efm_ts[t] != 0.0 && model.ten_J_rownnz[idx(data.efm_tid[t])] > 1 {
            return false;
        }
    }

    for t in 0..idx(data.nefmA) {
        if data.efm_as[t] == 0.0 {
            continue;
        }
        let id = idx(data.efm_aid[t]);
        let oadr = idx(model.actuator_outadr[id]);
        for k in 0..idx(model.actuator_outnum[id]) {
            if data.moment_rownnz[oadr + k] > 1 {
                return false;
            }
        }
    }

    true
}

/// Solve `(M + S) * x = b` directly by sparse or dense Cholesky (`effSolveNewton`).
fn eff_solve_newton(
    model: &MjModel,
    data: &mut MjData,
    x: &mut [Real],
    b: &[Real],
    nw: &mut NewtonScratch,
    low: &mut LowerScratch,
    con_k_btri: &mut Vec<Real>,
    sym_scratch: &mut Vec<i32>,
) -> bool {
    let nv = mjsize_usize(model.nv);
    let mut nr1 = 0_usize;
    let mut n_r = 0_usize;
    let mut use_con_k = false;
    let n_h_cap = eff_lower_cap_inner(
        model,
        data,
        -1,
        true,
        &mut nr1,
        &mut n_r,
        &mut use_con_k,
        low,
        con_k_btri,
    );
    let lower_scratch = eff_lower_scratch(nv, nr1, n_r);
    let h_int_cnt = 2 * nv + n_h_cap;
    let need =
        c_stack_frame_bytes() + eff_int_bytes(h_int_cnt) + eff_num_bytes(n_h_cap) + lower_scratch;
    if data.arena.bytes_available() < need {
        return false;
    }

    let mark = stack_mark(&mut data.arena);
    stack_account::<i32>(&mut data.arena, h_int_cnt.max(1));
    stack_account::<Real>(&mut data.arena, n_h_cap.max(1));

    reuse_zero(&mut nw.h_rownnz, nv);
    reuse_zero(&mut nw.h_rowadr, nv);
    reuse_zero(&mut nw.h_colind, n_h_cap.max(1));
    reuse_zero(&mut nw.h_val, n_h_cap.max(1));
    let n_h = eff_lower_inner(
        model,
        data,
        -1,
        true,
        nr1,
        n_r,
        use_con_k,
        &mut nw.h_rownnz,
        &mut nw.h_rowadr,
        &mut nw.h_colind,
        &mut nw.h_val,
        low,
    );

    if !is_sparse(model) {
        let dense_nums = nv * nv;
        if data.arena.bytes_available() < eff_num_bytes(dense_nums) {
            stack_free(&mut data.arena, mark);
            return false;
        }
        stack_account::<Real>(&mut data.arena, dense_nums.max(1));
        reuse_zero(&mut nw.l_dense, dense_nums);
        add_to_sym_sparse(
            &mut nw.l_dense,
            &nw.h_val,
            nv,
            &nw.h_rownnz,
            &nw.h_rowadr,
            &nw.h_colind,
            false,
        );
        let _ = chol_factor(&mut nw.l_dense, nv, MJ_MINVAL);
        chol_solve(&mut x[..nv], &nw.l_dense, &b[..nv], nv);
        stack_free(&mut data.arena, mark);
        return true;
    }

    let sym_int_cnt = 6 * nv + n_h;
    let chol_count_bytes = c_stack_frame_bytes() + 2 * eff_int_bytes(nv);
    if data.arena.bytes_available() < eff_int_bytes(sym_int_cnt) + chol_count_bytes {
        stack_free(&mut data.arena, mark);
        return false;
    }
    stack_account::<i32>(&mut data.arena, sym_int_cnt.max(1));
    reuse_zero(&mut nw.ht_rownnz, nv);
    reuse_zero(&mut nw.ht_rowadr, nv);
    reuse_zero(&mut nw.l_rownnz, nv);
    reuse_zero(&mut nw.l_rowadr, nv);
    reuse_zero(&mut nw.lt_rownnz, nv);
    reuse_zero(&mut nw.lt_rowadr, nv);
    reuse_zero(&mut nw.ht_colind, n_h);

    transpose_sparse(
        None,
        &[],
        nv,
        nv,
        Some(&mut nw.ht_rownnz),
        &mut nw.ht_rowadr,
        &mut nw.ht_colind,
        None,
        &nw.h_rownnz,
        &nw.h_rowadr,
        &nw.h_colind,
        None,
    );
    let n_l = chol_factor_symbolic(
        None,
        &mut nw.l_rownnz,
        &mut nw.l_rowadr,
        None,
        &mut nw.lt_rownnz,
        &mut nw.lt_rowadr,
        None,
        None,
        &nw.ht_rownnz,
        &nw.ht_rowadr,
        &nw.ht_colind,
        nv,
        &mut data.arena,
        sym_scratch,
    );

    let nl_int = 3 * n_l + 2 * nv;
    let nl_num = n_l;
    let chol_fill_bytes = c_stack_frame_bytes() + 3 * eff_int_bytes(nv);
    if data.arena.bytes_available()
        < eff_int_bytes(nl_int) + eff_num_bytes(nl_num) + chol_fill_bytes
    {
        stack_free(&mut data.arena, mark);
        return false;
    }
    stack_account::<i32>(&mut data.arena, nl_int.max(1));
    stack_account::<Real>(&mut data.arena, nl_num.max(1));

    reuse_zero(&mut nw.l_colind, n_l);
    reuse_zero(&mut nw.lt_colind, n_l);
    reuse_zero(&mut nw.lt_map, n_l);
    reuse_zero(&mut nw.l_super, nv);
    reuse_zero(&mut nw.chol_scratch, nv);
    reuse_zero(&mut nw.l_val, n_l.max(1));

    let _ = chol_factor_symbolic(
        Some(&mut nw.l_colind),
        &mut nw.l_rownnz,
        &mut nw.l_rowadr,
        Some(&mut nw.lt_colind),
        &mut nw.lt_rownnz,
        &mut nw.lt_rowadr,
        Some(&mut nw.lt_map),
        Some(&mut nw.l_super),
        &nw.ht_rownnz,
        &nw.ht_rowadr,
        &nw.ht_colind,
        nv,
        &mut data.arena,
        sym_scratch,
    );
    let _ = chol_factor_numeric(
        &mut nw.l_val,
        nv,
        MJ_MINVAL,
        &nw.l_rownnz,
        &nw.l_rowadr,
        &nw.l_colind,
        &nw.lt_rownnz,
        &nw.lt_rowadr,
        &nw.lt_colind,
        &nw.lt_map,
        &nw.l_super,
        &nw.h_val,
        &nw.h_rownnz,
        &nw.h_rowadr,
        &nw.h_colind,
        &mut nw.chol_scratch,
    );
    chol_solve_sparse(
        &mut x[..nv],
        &nw.l_val,
        &b[..nv],
        nv,
        &nw.l_rownnz,
        &nw.l_rowadr,
        &nw.l_colind,
    );

    stack_free(&mut data.arena, mark);
    true
}

fn eff_solve_inner(
    model: &MjModel,
    data: &mut MjData,
    x: &mut [Real],
    b: &[Real],
    sc: &mut MetricScratch,
) {
    if data.nefmT == 0 && data.nefmA == 0 && data.nefmcon == 0 && !eff_flex_any(model) {
        eff_block_apply(model, data, None, x, b, false, &mut sc.prec);
        return;
    }

    let nv = mjsize_usize(model.nv);
    let bn = dot(&b[..nv], &b[..nv]);
    if bn <= MJ_MINVAL {
        zero(&mut x[..nv]);
        return;
    }

    let mut chol_ready_opt: Option<bool> = None;
    if model.opt.solver == (SolverType::Newton as i32) && !eff_matrix_free(model, data) {
        let mut chol_covers = model.opt.iterations > 0
            && (eff_chol_reserved(data) || eff_chol_can_reserve(model, data))
            && !efm_general_csr(data)
            && eff_chol_covers_metric(model, data);
        if chol_covers {
            let ready = eff_chol_ready(model, data, &mut sc.prec).is_some();
            chol_ready_opt = Some(ready);
            chol_covers = ready;
        }
        if !chol_covers
            && eff_solve_newton(
                model,
                data,
                x,
                b,
                &mut sc.newton,
                &mut sc.lower,
                &mut sc.con_k_btri,
                &mut sc.sym_scratch,
            )
        {
            return;
        }
    }
    let chol_ready =
        chol_ready_opt.unwrap_or_else(|| eff_chol_ready(model, data, &mut sc.prec).is_some());

    let mark = stack_mark(&mut data.arena);
    stack_account::<Real>(&mut data.arena, nv);
    reuse_zero(&mut sc.solve.r, nv);
    copy(&mut sc.solve.r, &b[..nv]);
    zero(&mut x[..nv]);

    #[cfg(feature = "single-precision")]
    let tol_floor: Real = 1e-5;
    #[cfg(not(feature = "single-precision"))]
    let tol_floor: Real = 1e-15;

    let tolerance = mju_max(model.opt.tolerance, tol_floor);
    let tol = tolerance * tolerance * bn;
    let mut capped = true;
    let use_sgs = data.nefmK > 0 && !chol_ready;
    if !use_sgs
        || !eff_solve_sgs(
            model,
            data,
            x,
            &mut sc.solve.r,
            bn,
            tol,
            &mut capped,
            &mut sc.sgs,
            &mut sc.con_k_btri,
        )
    {
        stack_account::<Real>(&mut data.arena, nv);
        stack_account::<Real>(&mut data.arena, nv);
        stack_account::<Real>(&mut data.arena, nv);
        reuse_zero(&mut sc.solve.z, nv);
        reuse_zero(&mut sc.solve.p, nv);
        reuse_zero(&mut sc.solve.ap, nv);
        let r = &mut sc.solve.r;
        let z = &mut sc.solve.z;
        let p = &mut sc.solve.p;
        let ap = &mut sc.solve.ap;

        eff_block_apply(model, data, None, z, r, chol_ready, &mut sc.prec);
        copy(p, z);
        let mut rz = dot(r, z);
        let max_iter = usize::try_from(model.opt.iterations.max(0)).unwrap_or(0);
        for _ in 0..max_iter {
            mul_sym_vec_sparse(
                ap,
                &data.M,
                p,
                nv,
                &model.M_rownnz,
                &model.M_rowadr,
                &model.M_colind,
            );
            eff_mul_add_inner(model, data, ap, p, true, &mut sc.con_k_btri);
            let p_ap = dot(p, ap);
            if p_ap <= 0.0 {
                capped = false;
                break;
            }
            let alpha = rz / p_ap;
            add_to_scl(&mut x[..nv], p, alpha);
            add_to_scl(r, ap, -alpha);
            if dot(r, r) < tol {
                capped = false;
                break;
            }
            eff_block_apply(model, data, None, z, r, chol_ready, &mut sc.prec);
            let rz_new = dot(r, z);
            if rz_new <= 0.0 {
                capped = false;
                break;
            }
            let beta = rz_new / rz;
            for (pi, &zi) in p.iter_mut().zip(z.iter()) {
                *pi = zi + *pi * beta;
            }
            rz = rz_new;
        }
    }

    if capped && dot(&sc.solve.r, &sc.solve.r) >= tol {
        let r = &sc.solve.r;
        let mut worst = 0_usize;
        for i in 1..nv {
            if r[i].abs() > r[worst].abs() {
                worst = i;
            }
        }
        warning(data, WarningType::Inertia, to_i32(worst));
    }

    stack_free(&mut data.arena, mark);
}

/// Solve `(M + B) * x = b` directly by Cholesky under `SolverType::Newton` or by split-`SGS` / `PCG`
/// to `model.opt.tolerance` (`mj_effSolve`).
///
/// Records `WarningType::Inertia` if the iterative `PCG` budget (`model.opt.iterations`) is
/// exhausted before reaching the relative residual tolerance.
pub fn eff_solve(model: &MjModel, data: &mut MjData, x: &mut [Real], b: &[Real]) {
    if data.efm_active == 0 {
        eff_prec(model, data, x, b);
        return;
    }
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        eff_solve_inner(model, data, x, b, sc);
    });
}

// ------------------------------ Monolithic `CG`, `qacc_smooth` skip, and scratch bounds ------------------------------

/// True when a constraint solve with `solver` runs monolithically without per-island gather/scatter
/// (`mj_effCGMonolithic`).
#[inline]
#[must_use]
pub fn eff_cg_monolithic(model: &MjModel, data: &MjData, solver: i32) -> bool {
    solver == (SolverType::Cg as i32)
        && data.efm_active != 0
        && !model_enabled(model, EnableFlags::SLEEP)
        && (eff_chol_reserved(data) || eff_chol_can_reserve(model, data))
}

fn eff_has_coupling(model: &MjModel) -> bool {
    if eff_flex_any(model) {
        return true;
    }
    if eff_couplings(model) {
        let ntendon = mjsize_usize(model.ntendon);
        if (0..ntendon).any(|i| eff_tendon_possible(model, i)) {
            return true;
        }
        let nactuator = mjsize_usize(model.nactuator);
        if (0..nactuator).any(|i| eff_actuator_possible(model, i)) {
            return true;
        }
    }
    false
}

fn eff_skip_unconstrained_ok(model: &MjModel, data: &MjData) -> bool {
    let nv = mjsize_usize(model.nv);
    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && idx(data.nv_awake) < nv;

    if data.nefmK > 0 {
        let nisland = idx(data.nisland);
        for i in 0..nisland {
            if data.island_nefc[i] > 0 {
                continue;
            }
            let inv = idx(data.island_nv[i]);
            let idofadr = idx(data.island_idofadr[i]);
            for &dof_raw in &data.map_idof2dof[idofadr..idofadr + inv] {
                if data.efm_K_rownnz[idx(dof_raw)] > 0 {
                    return false;
                }
            }
        }
        for i in idx(data.nidof)..nv {
            let dof = idx(data.map_idof2dof[i]);
            if data.efm_K_rownnz[dof] > 0
                && (!sleep_filter || data.tree_awake[idx(model.dof_treeid[dof])] != 0)
            {
                return false;
            }
        }
    }

    let nflex = mjsize_usize(model.nflex);
    if !efm_general_csr(data) && nflex > 0 && !eff_no_matrix_free(data) {
        let interp_asm = data.nefmK > 0 && flex_interp_assemblable(model);
        for f in 0..nflex {
            if !flex_matrix_free(model, data, f, interp_asm, false) {
                continue;
            }
            if let Some(fi) = flex_island(model, data, f) {
                if data.island_nefc[fi] == 0 {
                    return false;
                }
            } else if !sleep_filter
                || sleep_state_or_awake(model, data, ObjType::Flex, f) == SleepState::Awake
            {
                return false;
            }
        }
    }

    let mut it = EffRank1Iter::default();
    while let Some(e) = eff_rank1_next(model, data, &mut it, true) {
        if it.cls != 2 && e.nnz <= 1 {
            continue;
        }
        let ci = e.colind();
        for &dof_raw in &ci[..e.nnz] {
            let dof = idx(dof_raw);
            let isl = data.dof_island[dof];
            let touches_uncon = if let Ok(isl_u) = usize::try_from(isl) {
                data.island_nefc[isl_u] == 0
            } else {
                !sleep_filter || data.tree_awake[idx(model.dof_treeid[dof])] != 0
            };
            if touches_uncon {
                return false;
            }
        }
    }

    true
}

/// Smooth-acceleration (`qacc_smooth`) skip mode (`0`, `1`, or `2`) for constrained discrete
/// primal solvers (`mj_effSkipQaccSmooth`).
#[must_use]
pub fn eff_skip_qacc_smooth(model: &MjModel, data: &MjData) -> i32 {
    let solver = model.opt.solver;
    if data.efm_active == 0
        || (solver != (SolverType::Newton as i32) && solver != (SolverType::Cg as i32))
        || model_disabled(model, DisableFlags::WARMSTART)
        || model_enabled(model, EnableFlags::IPC)
        || model.opt.iterations <= 0
        || data.nefc == 0
        || (model.opt.noslip_iterations > 0 && !model_enabled(model, EnableFlags::PRIMALNOSLIP))
        || !eff_has_coupling(model)
    {
        return 0;
    }

    let nflex = mjsize_usize(model.nflex);
    if solver == (SolverType::Cg as i32) {
        for f in 0..nflex {
            if model.flex_dim[f] == 1 && model.flex_bendingadr[f] >= 0 && !model.flex_rigid[f] {
                return 0;
            }
        }
    }

    let nv = mjsize_usize(model.nv);
    if !model_disabled(model, DisableFlags::ISLAND)
        && data.nisland > 0
        && !eff_cg_monolithic(model, data, solver)
    {
        let nv_expected = if model_enabled(model, EnableFlags::SLEEP) {
            idx(data.nv_awake)
        } else {
            nv
        };
        let nisland = idx(data.nisland);
        let all_constrained =
            idx(data.nidof) == nv_expected && (0..nisland).all(|i| data.island_nefc[i] != 0);
        if all_constrained {
            1
        } else if eff_skip_unconstrained_ok(model, data) {
            2
        } else {
            0
        }
    } else {
        i32::from(!(model_enabled(model, EnableFlags::SLEEP) && idx(data.nv_awake) < nv))
    }
}

/// Zero `x` on constrained islands (`island_nefc > 0`) and solve awake unconstrained `DoFs` via the
/// pre-factored `qH` / `qLD` backbone (`mj_effSolveUnconstrained`).
pub fn eff_solve_unconstrained(model: &MjModel, data: &mut MjData, x: &mut [Real]) {
    let nv = mjsize_usize(model.nv);
    let use_qh = eff_use_qh(data);
    let has_ca = !data.efm_ca.is_empty();
    let nisland = idx(data.nisland);

    for i in 0..nisland {
        let inv = idx(data.island_nv[i]);
        let idofadr = idx(data.island_idofadr[i]);
        if data.island_nefc[i] > 0 {
            for k in 0..inv {
                x[idx(data.map_idof2dof[idofadr + k])] = 0.0;
            }
        } else if inv > 0 {
            for k in 0..inv {
                let g = idx(data.map_idof2dof[idofadr + k]);
                let v = data.qfrc_smooth[g] + data.efm_c[g];
                x[g] = if has_ca { v + data.efm_ca[g] } else { v };
            }
            let (q_ld, q_ldiag_inv) = if use_qh {
                (data.qH.as_slice(), data.qHDiagInv.as_slice())
            } else {
                (data.qLD.as_slice(), data.qLDiagInv.as_slice())
            };
            solve_ld(
                &mut x[..nv],
                q_ld,
                q_ldiag_inv,
                inv,
                1,
                &model.M_rownnz,
                &model.M_rowadr,
                &model.M_colind,
                Some(&data.map_idof2dof[idofadr..idofadr + inv]),
            );
        }
    }

    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && idx(data.nv_awake) < nv;
    let last_tree = if nisland > 0 {
        idx(data.island_itreeadr[nisland - 1] + data.island_ntree[nisland - 1])
    } else {
        0
    };
    let ntree = mjsize_usize(model.ntree);
    for ti in last_tree..ntree {
        let t = idx(data.map_itree2tree[ti]);
        let tnv_raw = model.tree_dofnum[t];
        if tnv_raw <= 0 || (sleep_filter && data.tree_awake[t] == 0) {
            continue;
        }
        let tnv = idx(tnv_raw);
        let g0 = idx(model.tree_dofadr[t]);
        for r in 0..tnv {
            let g = g0 + r;
            let v = data.qfrc_smooth[g] + data.efm_c[g];
            x[g] = if has_ca { v + data.efm_ca[g] } else { v };
        }
        let map_start = idx(data.map_dof2idof[g0]);
        let (q_ld, q_ldiag_inv) = if use_qh {
            (data.qH.as_slice(), data.qHDiagInv.as_slice())
        } else {
            (data.qLD.as_slice(), data.qLDiagInv.as_slice())
        };
        solve_ld(
            &mut x[..nv],
            q_ld,
            q_ldiag_inv,
            tnv,
            1,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            Some(&data.map_idof2dof[map_start..map_start + tnv]),
        );
    }
}

/// Upper bound on scratch stack bytes [`eff_mul_add`] and [`eff_mul_add_island`] take (`mj_effMulAddScratch`).
#[must_use]
pub fn eff_mul_add_scratch(model: &MjModel, data: &MjData) -> usize {
    if efm_general_csr(data) {
        return 0;
    }
    let frame = c_stack_frame_bytes();
    let mut bytes = 0_usize;
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if model.flex_interp[f] > 0 || model.flex_rigid[f] {
            continue;
        }
        if model.flex_interp[f] == 0 && model.flex_dim[f] == 1 && model.flex_bendingadr[f] < 0 {
            continue;
        }
        if data.nefmK == 0 || !flex_simple(model, f) {
            let b = if model.flex_interp[f] < 0 {
                let nn = idx(model.flex_nodenum[f]);
                let nce = flex_cage_elem_num(model, f);
                let ne = flex_cage_edge_num(model, f);
                let topo_scratch =
                    frame + c_stack_bytes(size_of::<i32>() * 17 * nn, align_of::<i32>());
                let b_stretch_topo =
                    2 * c_stack_bytes(size_of::<i32>() * 3 * nce, align_of::<i32>())
                        + c_stack_bytes(size_of::<i32>() * 2 * ne, align_of::<i32>());
                let b_stretch_work = c_stack_bytes(size_of::<Real>() * ne, align_of::<Real>())
                    + 3 * c_stack_bytes(size_of::<Real>() * 3 * nn, align_of::<Real>())
                    + c_stack_bytes(size_of::<Real>() * 6 * nn, align_of::<Real>())
                    + c_stack_bytes(size_of::<Real>() * 9 * ne, align_of::<Real>());
                let b_stretch = frame + b_stretch_topo + topo_scratch.max(b_stretch_work);

                let b_bend_topo = c_stack_bytes(size_of::<i32>() * 3 * nce, align_of::<i32>())
                    + 2 * c_stack_bytes(size_of::<i32>() * 2 * ne, align_of::<i32>());
                let b_bend_work = 3 * c_stack_bytes(size_of::<Real>() * 3 * nn, align_of::<Real>())
                    + 2 * c_stack_bytes(size_of::<Real>() * ne, align_of::<Real>());
                let b_bend = frame + b_bend_topo + topo_scratch.max(b_bend_work);
                b_stretch.max(b_bend)
            } else {
                let vnum = idx(model.flex_vertnum[f]);
                let edgenum = idx(model.flex_edgenum[f]);
                let mut base =
                    frame + 2 * c_stack_bytes(size_of::<Real>() * 3 * vnum, align_of::<Real>());
                let mut extra = 0_usize;
                if model.flex_dim[f] == 2 && model.flex_bendingadr[f] >= 0 {
                    extra = extra
                        .max(2 * c_stack_bytes(size_of::<Real>() * edgenum, align_of::<Real>()));
                }
                if model.flex_dim[f] >= 2 && model.flex_stiffnessadr[f] >= 0 && edgenum > 0 {
                    extra = extra.max(
                        frame + c_stack_bytes(size_of::<Real>() * edgenum, align_of::<Real>()),
                    );
                }
                base += extra;
                base
            };
            bytes = bytes.max(b);
        }
    }
    if data.nefmK == 0 || !flex_interp_assemblable(model) {
        bytes = bytes.max(flex_interp_mul_bytes(model));
    }
    if bytes > 0
        && !model_disabled(model, DisableFlags::ISLAND)
        && !model_enabled(model, EnableFlags::IPC)
    {
        let nv = mjsize_usize(model.nv);
        bytes += frame + 2 * c_stack_bytes(size_of::<Real>() * nv, align_of::<Real>());
    }
    bytes
}

fn eff_chol_apply_scratch(model: &MjModel, data: &MjData) -> usize {
    let nv = mjsize_usize(model.nv);
    if eff_chol_reserved(data) {
        let c = EffCholLayout::unpack(data);
        return (c_stack_frame_bytes() + 2 * eff_num_bytes(c.n)).max(eff_fill_bytes(c.nb, nv));
    }
    if eff_chol_can_reserve(model, data) {
        let nb = idx(data.nefmdof);
        let n = 3 * nb;
        return (c_stack_frame_bytes() + 2 * eff_num_bytes(n)).max(eff_fill_bytes(nb, nv));
    }
    0
}

/// Upper bound on scratch stack bytes [`eff_prec`] and [`eff_prec_island`] take (`mj_effPrecScratch`).
#[must_use]
pub fn eff_prec_scratch(model: &MjModel, data: &MjData) -> usize {
    let mut twist_apply = 0_usize;
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if !model.flex_rigid[f] && rod_has_twist(model, f) {
            let ntw_i = real_to_i32(model.flex_bending[idx(model.flex_bendingadr[f])]) + 1;
            if let Ok(ntw) = usize::try_from(ntw_i)
                && ntw >= 1
            {
                let req = c_stack_frame_bytes()
                    + eff_int_bytes(ntw)
                    + 2 * eff_num_bytes(ntw)
                    + if ntw > 1 { eff_num_bytes(ntw - 1) } else { 0 };
                twist_apply = twist_apply.max(req);
            }
        }
    }
    let nv = mjsize_usize(model.nv);
    c_stack_frame_bytes()
        + c_stack_bytes(size_of::<Real>() * nv, align_of::<Real>())
        + eff_chol_apply_scratch(model, data).max(twist_apply)
}

// ------------------------------ Diagonal stiffness/damping, velocity shift & actuation refresh ------------------------------

#[inline]
fn dof_damp_possible(model: &MjModel, i: usize) -> bool {
    if model_disabled(model, DisableFlags::DAMPER) {
        return false;
    }
    model.dof_damping[i] > 0.0
        || !is_zero(&model.dof_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)])
        || model.jnt_actuatorid[idx(model.dof_jntid[i])] != -1
}

/// Fill `data.efm_ck` with `h * d(spring_force)/d(displacement)` per joint `DoF`, clamped `PSD`-safe
/// (`effDiagStiff`).
#[allow(clippy::float_cmp)]
fn eff_diag_stiff(model: &MjModel, data: &mut MjData) -> bool {
    let nv = mjsize_usize(model.nv);
    let njnt = mjsize_usize(model.njnt);
    let h = model.opt.timestep;
    zero(&mut data.efm_ck[..nv]);
    if model_disabled(model, DisableFlags::SPRING) {
        return false;
    }

    let mut any = false;
    for j in 0..njnt {
        let stiffness = model.jnt_stiffness[j];
        let spoly = &model.jnt_stiffnesspoly[MJ_NPOLY * j..MJ_NPOLY * (j + 1)];
        if stiffness == 0.0 && is_zero(spoly) {
            continue;
        }

        let mut padr = idx(model.jnt_qposadr[j]);
        let mut dadr = idx(model.jnt_dofadr[j]);
        let (qspring, mut qspring_off): (&[Real], usize) =
            if let Ok(pl_adr) = usize::try_from(model.jnt_plasticadr[j]) {
                (&data.plastic, pl_adr)
            } else {
                (&model.qpos_spring, padr)
            };

        let Ok(jtype) = JointType::try_from(model.jnt_type[j]) else {
            continue;
        };
        match jtype {
            JointType::Free => {
                let dif = sub3(&slice3(&data.qpos, padr), &slice3(qspring, qspring_off));
                let k = mju_max(0.0, x_poly_force(stiffness, spoly, norm3(&dif), false));
                let hk = h * k;
                data.efm_ck[dadr] = hk;
                data.efm_ck[dadr + 1] = hk;
                data.efm_ck[dadr + 2] = hk;
                any = any || k > 0.0;

                dadr += 3;
                padr += 3;
                qspring_off += 3;

                let mut quat = slice4(&data.qpos, padr);
                let _ = normalize4(&mut quat);
                let qref = slice4(qspring, qspring_off);
                let rdif = sub_quat(&quat, &qref);
                let rk = mju_max(0.0, x_poly_force(stiffness, spoly, norm3(&rdif), false));
                let rhk = h * rk;
                data.efm_ck[dadr] = rhk;
                data.efm_ck[dadr + 1] = rhk;
                data.efm_ck[dadr + 2] = rhk;
                any = any || rk > 0.0;
            }
            JointType::Ball => {
                let mut quat = slice4(&data.qpos, padr);
                let _ = normalize4(&mut quat);
                let qref = slice4(qspring, qspring_off);
                let dif = sub_quat(&quat, &qref);
                let k = mju_max(0.0, x_poly_force(stiffness, spoly, norm3(&dif), false));
                let hk = h * k;
                data.efm_ck[dadr] = hk;
                data.efm_ck[dadr + 1] = hk;
                data.efm_ck[dadr + 2] = hk;
                any = any || k > 0.0;
            }
            JointType::Slide | JointType::Hinge => {
                let x = data.qpos[padr] - qspring[qspring_off];
                let k = mju_max(0.0, x_poly_force(stiffness, spoly, x, false));
                data.efm_ck[dadr] = h * k;
                any = any || k > 0.0;
            }
        }
    }

    any
}

/// Finalize `data.efm_diag = h * D + h^2 * K` at the velocity stage (`effDiagDamp`).
fn eff_diag_damp(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let h = model.opt.timestep;
    let damper = !model_disabled(model, DisableFlags::DAMPER);

    for i in 0..nv {
        let damp_deriv = if damper {
            let mut poly = [0.0 as Real; MJ_NPOLY];
            poly.copy_from_slice(&model.dof_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)]);
            let damping = model.dof_damping[i]
                + actuator_damping(model, ObjType::Joint, idx(model.dof_jntid[i]), &mut poly);
            mju_max(0.0, x_poly_force(damping, &poly, data.qvel[i], true))
        } else {
            0.0
        };
        data.efm_diag[i] = h * damp_deriv + h * data.efm_ck[i];
    }
}

#[inline]
fn eff_add_row_triple_mul(
    res: &mut [Real],
    i: usize,
    sc: Real,
    rowadr: &[i32],
    rownnz: &[i32],
    colind: &[i32],
    val: &[Real],
    vec: &[Real],
) {
    let ra0 = idx(rowadr[i]);
    let ra1 = idx(rowadr[i + 1]);
    let ra2 = idx(rowadr[i + 2]);
    let nnz = idx(rownnz[i]);
    let v0 = &val[ra0..ra0 + nnz];
    let v1 = &val[ra1..ra1 + nnz];
    let v2 = &val[ra2..ra2 + nnz];
    let ci = &colind[ra0..ra0 + nnz];
    let mut r0: Real = 0.0;
    let mut r1: Real = 0.0;
    let mut r2: Real = 0.0;
    let mut j = 0_usize;
    while j < nnz {
        let c = idx(ci[j]);
        let (x0, x1, x2) = (vec[c], vec[c + 1], vec[c + 2]);
        r0 += v0[j] * x0 + v0[j + 1] * x1 + v0[j + 2] * x2;
        r1 += v1[j] * x0 + v1[j + 1] * x1 + v1[j + 2] * x2;
        r2 += v2[j] * x0 + v2[j + 1] * x1 + v2[j + 2] * x2;
        j += 3;
    }
    res[i] += sc * r0;
    res[i + 1] += sc * r1;
    res[i + 2] += sc * r2;
}

/// Compute `efm_c += -h * K_flex * qvel` directly from `data.efm_K` when applicable (`effShiftFlexCSR`).
#[allow(clippy::float_cmp)]
fn eff_shift_flex_csr(
    model: &MjModel,
    data: &mut MjData,
    h: Real,
    dof_damp_buf: &mut Vec<Real>,
) -> bool {
    if data.nefmK == 0 || data.nefmdof == 0 || efm_general_csr(data) || h <= 0.0 {
        return false;
    }
    let s1 = h * h;
    let s2 = if model_disabled(model, DisableFlags::DAMPER) {
        0.0
    } else {
        h
    };
    let interp_asm = flex_interp_assemblable(model);
    let nflex = mjsize_usize(model.nflex);

    let mut any_asm = false;
    let mut uniform = true;
    let mut damp0: Real = -1.0;
    for f in 0..nflex {
        let is_interp = interp_asm && flex_interp_processed(model, f);
        let is_std = model.flex_interp[f] <= 0 && flex_stiff_active(model, f, true, true);
        if !is_interp && !is_std {
            continue;
        }
        if is_std && model.flex_interp[f] == 0 && model.flex_dim[f] == 1 {
            return false;
        }
        let df = eff_flex_damping(model, f);
        if !any_asm {
            damp0 = df;
            any_asm = true;
        } else if df != damp0 {
            uniform = false;
        }
    }
    if !any_asm {
        return false;
    }

    let nb = idx(data.nefmdof);
    let nv = mjsize_usize(model.nv);

    if uniform {
        let sc = -h / (s1 + s2 * damp0);
        for k in 0..nb {
            let i = idx(data.efm_dofid[k]);
            eff_add_row_triple_mul(
                &mut data.efm_c,
                i,
                sc,
                &data.efm_K_rowadr,
                &data.efm_K_rownnz,
                &data.efm_K_colind,
                &data.efm_K_val,
                &data.qvel,
            );
        }
    } else {
        let mark = stack_mark(&mut data.arena);
        stack_account::<Real>(&mut data.arena, nv);
        reuse_fill(dof_damp_buf, nv, -1.0 as Real);
        let dof_damp = dof_damp_buf.as_mut_slice();
        let mut conflict = false;

        for f in 0..nflex {
            if conflict {
                break;
            }
            let is_interp = interp_asm && flex_interp_processed(model, f);
            let is_std = model.flex_interp[f] <= 0 && flex_stiff_active(model, f, true, true);
            if !is_interp && !is_std {
                continue;
            }
            let df = eff_flex_damping(model, f);
            let use_nodes = is_interp || model.flex_interp[f] < 0;
            let (count, bid_slice): (usize, &[i32]) = if use_nodes {
                let adr = idx(model.flex_nodeadr[f]);
                let cnt = idx(model.flex_nodenum[f]);
                (cnt, &model.flex_nodebodyid[adr..adr + cnt])
            } else {
                let adr = idx(model.flex_vertadr[f]);
                let cnt = idx(model.flex_vertnum[f]);
                (cnt, &model.flex_vertbodyid[adr..adr + cnt])
            };
            for &b_raw in &bid_slice[..count] {
                if b_raw < 0 {
                    continue;
                }
                let bw = idx(model.body_weldid[idx(b_raw)]);
                if model.body_dofnum[bw] != 3 {
                    continue;
                }
                let da = idx(model.body_dofadr[bw]);
                if dof_damp[da] >= 0.0 && dof_damp[da] != df {
                    conflict = true;
                    break;
                }
                dof_damp[da] = df;
            }
        }
        if conflict {
            stack_free(&mut data.arena, mark);
            return false;
        }
        for k in 0..nb {
            let i = idx(data.efm_dofid[k]);
            let df = dof_damp[i];
            if df < 0.0 {
                continue;
            }
            eff_add_row_triple_mul(
                &mut data.efm_c,
                i,
                -h / (s1 + s2 * df),
                &data.efm_K_rowadr,
                &data.efm_K_rownnz,
                &data.efm_K_colind,
                &data.efm_K_val,
                &data.qvel,
            );
        }
        stack_free(&mut data.arena, mark);
    }

    if !eff_no_matrix_free(data) {
        let mut efm_c = core::mem::take(&mut data.efm_c);
        let qvel = core::mem::take(&mut data.qvel);
        let krot = core::mem::take(&mut data.flexelem_krot);
        let krot_opt = (!krot.is_empty()).then_some(krot.as_slice());

        for f in 0..nflex {
            if model.flex_rigid[f] {
                continue;
            }
            if model.flex_interp[f] > 0 {
                if !interp_asm && flex_interp_processed(model, f) {
                    flex_interp_mul_range(
                        model,
                        data,
                        &mut efm_c,
                        &qvel,
                        h,
                        0.0,
                        krot_opt,
                        f,
                        f + 1,
                    );
                }
            } else if !flex_stiff_active(model, f, true, true) {
                flex_bend_mul_range(model, data, &mut efm_c, &qvel, -h, 0.0, f, f + 1);
                flex_stretch_mul_range(model, data, &mut efm_c, &qvel, -h, 0.0, f, f + 1);
            }
        }

        data.flexelem_krot = krot;
        data.qvel = qvel;
        data.efm_c = efm_c;
    }

    true
}

/// Refresh velocity-stage smooth-force shift `data.efm_c = -h * K * qvel`, diagonal damping
/// `data.efm_diag`, tendon scales, and fluid drag blocks (`mj_effShift`).
#[allow(clippy::float_cmp)]
pub fn eff_shift(model: &MjModel, data: &mut MjData) {
    if data.efm_active == 0 {
        return;
    }
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        let nv = mjsize_usize(model.nv);
        let h = model.opt.timestep;
        zero(&mut data.efm_c[..nv]);

        if !model_disabled(model, DisableFlags::SPRING) {
            if !eff_shift_flex_csr(model, data, h, &mut sc.shift.dof_damp) {
                let mut efm_c = core::mem::take(&mut data.efm_c);
                let qvel = core::mem::take(&mut data.qvel);
                let krot = core::mem::take(&mut data.flexelem_krot);
                let krot_opt = (!krot.is_empty()).then_some(krot.as_slice());

                flex_interp_mul(model, data, &mut efm_c, &qvel, h, 0.0, krot_opt);
                flex_bend_mul(model, data, &mut efm_c, &qvel, -h, 0.0);
                flex_stretch_mul(model, data, &mut efm_c, &qvel, -h, 0.0);

                data.flexelem_krot = krot;
                data.qvel = qvel;
                data.efm_c = efm_c;
            }

            if eff_couplings(model) {
                let sleep_filter = model_enabled(model, EnableFlags::SLEEP)
                    && i64::from(data.ntree_awake) < model.ntree;
                let nflex = mjsize_usize(model.nflex);
                for f in 0..nflex {
                    if model.flex_rigid[f]
                        || !rod_has_twist(model, f)
                        || (sleep_filter
                            && sleep_state_or_awake(model, data, ObjType::Flex, f)
                                != SleepState::Awake)
                    {
                        continue;
                    }
                    let nhinge = real_to_usize(model.flex_bending[idx(model.flex_bendingadr[f])]);
                    for hi in 0..nhinge {
                        let (hk, dof0_opt, dof1_opt) = eff_twist_hinge(model, f, hi, h, 0.0);
                        if hk == 0.0 {
                            continue;
                        }
                        let w0 = dof0_opt.map_or(0.0, |d0| data.qvel[d0]);
                        let w1 = dof1_opt.map_or(0.0, |d1| data.qvel[d1]);
                        let ckv = hk * (w1 - w0);
                        if let Some(d1) = dof1_opt {
                            data.efm_c[d1] -= ckv;
                        }
                        if let Some(d0) = dof0_opt {
                            data.efm_c[d0] += ckv;
                        }
                    }
                }
            }
        }

        let nefmcon = idx(data.nefmcon);
        let mut adr = 0_usize;
        while adr < nefmcon {
            let nnz = idx(data.efm_con_ind[adr]);
            if data.efm_con_ind[adr + 1] >= 0 {
                let colind = &data.efm_con_ind[adr + 2..adr + 2 + nnz];
                let val = &data.efm_con_val[adr + 2..adr + 2 + nnz];
                let mut dot_val: Real = 0.0;
                for a in 0..nnz {
                    dot_val += val[a] * data.qvel[idx(colind[a])];
                }
                dot_val *= -data.efm_con_val[adr] / h;
                for a in 0..nnz {
                    data.efm_c[idx(colind[a])] += dot_val * val[a];
                }
            }
            adr += 2 + nnz;
        }

        if !data.efm_diag.is_empty() {
            eff_diag_damp(model, data);
            for i in 0..nv {
                data.efm_c[i] -= data.efm_ck[i] * data.qvel[i];
            }
        }

        for t in 0..idx(data.nefmT) {
            let i = idx(data.efm_tid[t]);
            let mut k_stiff: Real = 0.0;
            let mut b_damp: Real = 0.0;
            let mut dtdx: Real = 0.0;
            let mut dtdv: Real = 0.0;
            if tendon_cable(
                model,
                data,
                i,
                None,
                None,
                None,
                Some(&mut dtdx),
                Some(&mut dtdv),
            ) {
                k_stiff = mju_max(0.0, dtdx);
                b_damp = mju_max(0.0, dtdv);
            } else {
                if !model_disabled(model, DisableFlags::SPRING) {
                    let length = data.ten_length[i];
                    let [lower, upper] =
                        if let Ok(pl_adr) = usize::try_from(model.tendon_plasticadr[i]) {
                            [data.plastic[pl_adr], data.plastic[pl_adr + 1]]
                        } else {
                            [
                                model.tendon_lengthspring[2 * i],
                                model.tendon_lengthspring[2 * i + 1],
                            ]
                        };
                    let x = if length > upper {
                        length - upper
                    } else if length < lower {
                        length - lower
                    } else {
                        0.0
                    };
                    if x != 0.0 {
                        let spoly = &model.tendon_stiffnesspoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)];
                        k_stiff = mju_max(
                            0.0,
                            x_poly_force(model.tendon_stiffness[i], spoly, x, false),
                        );
                    }
                }
                if !model_disabled(model, DisableFlags::DAMPER) {
                    let mut dpoly = [0.0 as Real; MJ_NPOLY];
                    dpoly.copy_from_slice(
                        &model.tendon_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)],
                    );
                    let damping = model.tendon_damping[i]
                        + actuator_damping(model, ObjType::Tendon, i, &mut dpoly);
                    b_damp = mju_max(
                        0.0,
                        x_poly_force(damping, &dpoly, data.ten_velocity[i], true),
                    );
                }
            }

            data.efm_ts[t] = h * h * k_stiff + h * b_damp;
            data.efm_tk[t] = h * k_stiff;

            if k_stiff != 0.0 {
                let ckv = data.efm_tk[t] * data.ten_velocity[i];
                let start = idx(model.ten_J_rowadr[i]);
                let end = start + idx(model.ten_J_rownnz[i]);
                for j in start..end {
                    data.efm_c[idx(model.ten_J_colind[j])] -= ckv * data.ten_J[j];
                }
            }
        }

        if !data.efm_fluid.is_empty() {
            let n_d = mjsize_usize(model.nD);
            let n_c = mjsize_usize(model.nC);
            let mark = stack_mark(&mut data.arena);
            stack_account::<Real>(&mut data.arena, n_d);
            reuse_zero(&mut sc.shift.fluid_buf, n_d);
            let scratch = sc.shift.fluid_buf.as_mut_slice();

            let sleep_filter = model_enabled(model, EnableFlags::SLEEP)
                && i64::from(data.ntree_awake) < model.ntree;
            let nbody = if sleep_filter {
                idx(data.nbody_awake)
            } else {
                mjsize_usize(model.nbody)
            };
            for b in 0..nbody {
                let i = if sleep_filter {
                    idx(data.body_awake_ind[b])
                } else {
                    b
                };
                if model.body_mass[i] < MJ_MINVAL {
                    continue;
                }
                let gadr = usize::try_from(model.body_geomadr[i]).unwrap_or(0);
                let gnum = idx(model.body_geomnum[i]);
                let use_ellipsoid =
                    (0..gnum).any(|j| model.geom_fluid[MJ_NFLUID * (gadr + j)] > 0.0);
                if use_ellipsoid {
                    ellipsoid_fluid(model, data, scratch, i, true);
                } else {
                    inertia_box_fluid(model, data, scratch, i);
                }
            }

            for k in 0..n_c {
                data.efm_fluid[k] = scratch[idx(model.mapD2M[k])] * (-model.opt.timestep);
            }
            stack_free(&mut data.arena, mark);
        }

        if (!data.efm_diag.is_empty() || !data.efm_fluid.is_empty())
            && eff_chol_reserved(data)
            && data.efm_L[0] == 1.0
        {
            data.efm_L[0] = EFF_CHOL_PENDING;
        }
    });
}

/// Actuation-stage refresh of the effective metric: actuator gains, shift `data.efm_ca`, and
/// `qH` backbone assembly/factorization (`mj_effActuation`).
#[allow(clippy::float_cmp)]
pub fn eff_actuation(model: &MjModel, data: &mut MjData, flg_factor: bool) {
    if data.efm_active == 0 {
        return;
    }
    let nv = mjsize_usize(model.nv);
    let h = model.opt.timestep;

    data.nefmA = 0;
    if !data.efm_aid.is_empty() {
        zero(&mut data.efm_ca[..nv]);
        let sleep_filter =
            model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;
        let nactuator = mjsize_usize(model.nactuator);
        for i in 0..nactuator {
            if !eff_actuator_possible(model, i) || actuator_deriv_skip(model, data, i, sleep_filter)
            {
                continue;
            }
            let gv = mju_max(0.0, -actuator_vel_deriv(model, data, i));
            let gp = mju_max(0.0, -actuator_len_deriv(model, data, i));
            if gv == 0.0 && gp == 0.0 {
                continue;
            }
            let t = idx(data.nefmA);
            data.nefmA += 1;
            data.efm_aid[t] = to_i32(i);
            data.efm_as[t] = h * h * gp + h * gv;
            data.efm_ak[t] = h * gp;

            if gp != 0.0 {
                let oadr = idx(model.actuator_outadr[i]);
                let outnum = idx(model.actuator_outnum[i]);
                for k in 0..outnum {
                    let r = oadr + k;
                    let ckv = data.efm_ak[t] * data.actuator_velocity[r];
                    let start = idx(data.moment_rowadr[r]);
                    let end = start + idx(data.moment_rownnz[r]);
                    for j in start..end {
                        data.efm_ca[idx(data.moment_colind[j])] -= ckv * data.actuator_moment[j];
                    }
                }
            }
        }
    }

    if eff_use_qh(data) {
        let n_c = mjsize_usize(model.nC);
        copy(&mut data.qH[..n_c], &data.M[..n_c]);
        if !data.efm_diag.is_empty() {
            for i in 0..nv {
                let diag = idx(model.M_rowadr[i] + model.M_rownnz[i] - 1);
                data.qH[diag] += data.efm_diag[i];
            }
            for t in 0..idx(data.nefmT) {
                let s = data.efm_ts[t];
                if s == 0.0 {
                    continue;
                }
                let id = idx(data.efm_tid[t]);
                let start = idx(model.ten_J_rowadr[id]);
                let end = start + idx(model.ten_J_rownnz[id]);
                for j in start..end {
                    let c = idx(model.ten_J_colind[j]);
                    let diag = idx(model.M_rowadr[c] + model.M_rownnz[c] - 1);
                    let tj = data.ten_J[j];
                    data.qH[diag] += s * tj * tj;
                }
            }
            for t in 0..idx(data.nefmA) {
                let s = data.efm_as[t];
                let id = idx(data.efm_aid[t]);
                let oadr = idx(model.actuator_outadr[id]);
                let outnum = idx(model.actuator_outnum[id]);
                for k in 0..outnum {
                    let r = oadr + k;
                    let start = idx(data.moment_rowadr[r]);
                    let end = start + idx(data.moment_rownnz[r]);
                    for j in start..end {
                        let c = idx(data.moment_colind[j]);
                        let diag = idx(model.M_rowadr[c] + model.M_rownnz[c] - 1);
                        let mj = data.actuator_moment[j];
                        data.qH[diag] += s * mj * mj;
                    }
                }
            }

            let mut it_tw = EffRank1Iter { cls: 3, i: 0, k: 0 };
            while let Some(e_tw) = eff_rank1_next(model, data, &mut it_tw, false) {
                let ci: [i32; 2] = match e_tw.nnz {
                    1 => [e_tw.colind()[0], 0],
                    _ => [e_tw.colind()[0], e_tw.colind()[1]],
                };
                let rv: [Real; 2] = match e_tw.nnz {
                    1 => [e_tw.val()[0], 0.0],
                    _ => [e_tw.val()[0], e_tw.val()[1]],
                };
                let nnz = e_tw.nnz;
                let scale = e_tw.scale;
                for j in 0..nnz {
                    let c = idx(ci[j]);
                    let diag = idx(model.M_rowadr[c] + model.M_rownnz[c] - 1);
                    data.qH[diag] += scale * rv[j] * rv[j];
                }
            }

            if !data.efm_fluid.is_empty() {
                add_to(&mut data.qH[..n_c], &data.efm_fluid[..n_c]);
            }

            for i in 0..nv {
                let diag = idx(model.M_rowadr[i] + model.M_rownnz[i] - 1);
                data.efm_sdiag[i] = data.qH[diag] - data.M[diag];
            }
        }

        if data.nefmK > 0 {
            let mut i = 0_usize;
            while i < nv {
                if eff_simple_triple(model, i) && model.tree_dofnum[idx(model.dof_treeid[i])] == 3 {
                    for r in 0..3 {
                        let row = i + r;
                        let adr = idx(data.efm_K_rowadr[row]);
                        let nnz = idx(data.efm_K_rownnz[row]);
                        let row_i32 = to_i32(row);
                        for j in adr..(adr + nnz) {
                            if data.efm_K_colind[j] == row_i32 {
                                let diag = idx(model.M_rowadr[row] + model.M_rownnz[row] - 1);
                                data.qH[diag] += data.efm_K_val[j];
                                break;
                            }
                        }
                    }
                    i += 3;
                } else {
                    i += 1;
                }
            }
        }

        if flg_factor {
            let nv_awake = idx(data.nv_awake);
            let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nv_awake < nv;
            if sleep_filter {
                let _ = factor_i(
                    &mut data.qH,
                    Some(&mut data.qHDiagInv),
                    nv_awake,
                    &model.M_rownnz,
                    &model.M_rowadr,
                    &model.M_colind,
                    Some(&data.dof_awake_ind[..nv_awake]),
                );
            } else {
                let _ = factor_i(
                    &mut data.qH,
                    Some(&mut data.qHDiagInv),
                    nv,
                    &model.M_rownnz,
                    &model.M_rowadr,
                    &model.M_colind,
                    None,
                );
            }
        }
    }

    if data.nefmA > 0 && eff_chol_reserved(data) && data.efm_L[0] == 1.0 {
        data.efm_L[0] = EFF_CHOL_PENDING;
    }
}

// ------------------------------ Island lists & island-local metric operators ------------------------------

/// Island index of flex `f`, or `None` if none of its bodies belong to an island (`flexIsland`).
fn flex_island(model: &MjModel, data: &MjData, f: usize) -> Option<usize> {
    let (num, adr, bodyid): (usize, usize, &[i32]) = if model.flex_interp[f] != 0 {
        (
            idx(model.flex_nodenum[f]),
            idx(model.flex_nodeadr[f]),
            &model.flex_nodebodyid,
        )
    } else {
        (
            idx(model.flex_vertnum[f]),
            idx(model.flex_vertadr[f]),
            &model.flex_vertbodyid,
        )
    };
    for j in 0..num {
        let tree = model.body_treeid[idx(bodyid[adr + j])];
        if let Ok(tu) = usize::try_from(tree)
            && let Ok(isl) = usize::try_from(data.tree_island[tu])
        {
            return Some(isl);
        }
    }
    if rod_has_twist(model, f) {
        let nedge = real_to_usize(model.flex_bending[idx(model.flex_bendingadr[f])]) + 1;
        for e in 0..nedge {
            if let Some(jnt) = rod_chain_twist_jnt(model, f, e) {
                let tree = model.body_treeid[idx(model.jnt_bodyid[jnt])];
                if let Ok(tu) = usize::try_from(tree)
                    && let Ok(isl) = usize::try_from(data.tree_island[tu])
                {
                    return Some(isl);
                }
            }
        }
    }
    None
}

#[inline]
fn flex_matrix_free(
    model: &MjModel,
    data: &MjData,
    f: usize,
    interp_asm: bool,
    gen_csr: bool,
) -> bool {
    if gen_csr {
        return false;
    }
    if model.flex_interp[f] > 0 {
        return !interp_asm && flex_interp_processed(model, f);
    }
    flex_stiff_active_gen(model, f, true, true, true) && (data.nefmK == 0 || !flex_simple(model, f))
}

/// Build `CSR`-style per-island lists of covered triples and matrix-free flexes in `data.efm_L`
/// (`effIslandBuild`).
fn eff_island_build(model: &MjModel, data: &mut MjData, ib: &mut IslandBuildScratch) {
    let nisland = idx(data.nisland);
    let nb = idx(data.nefmdof);
    let nflex = mjsize_usize(model.nflex);
    let ntail = eff_island_tail(model, data, nb);
    if data
        .arena
        .alloc_arena(size_of::<Real>() * ntail, align_of::<Real>())
        .is_err()
    {
        return;
    }

    let mut buf = core::mem::take(&mut data.efm_L);
    reuse_zero(&mut buf, ntail);
    buf[0] = EFF_ISLAND_TAG;
    packed_write_i32(&mut buf, 0, to_i32(nisland));
    packed_write_i32(&mut buf, 1, to_i32(nb));
    let mut word2 = to_i32(nflex);

    let isl = EffIslandLayout::from_counts(nisland, nb);
    reuse_zero(&mut ib.cov_adr, nisland + 1);
    reuse_zero(&mut ib.cov_ind, nb);
    let cov_adr = &mut ib.cov_adr;
    let cov_ind = &mut ib.cov_ind;
    for k in 0..nb {
        let island_raw = data.dof_island[idx(data.efm_dofid[k])];
        if let Ok(island_u) = usize::try_from(island_raw)
            && island_u < nisland
        {
            cov_adr[island_u + 1] += 1;
        }
    }
    for c in 0..nisland {
        cov_adr[c + 1] += cov_adr[c];
    }
    for k in 0..nb {
        let island_raw = data.dof_island[idx(data.efm_dofid[k])];
        if let Ok(island_u) = usize::try_from(island_raw)
            && island_u < nisland
        {
            let pos = idx(cov_adr[island_u]);
            cov_adr[island_u] += 1;
            cov_ind[pos] = to_i32(k);
        }
    }
    for c in (1..=nisland).rev() {
        cov_adr[c] = cov_adr[c - 1];
    }
    cov_adr[0] = 0;

    reuse_zero(&mut ib.flex_adr, nisland + 1);
    reuse_zero(&mut ib.flex_ind, nflex);
    let flex_adr = &mut ib.flex_adr;
    let flex_ind = &mut ib.flex_ind;
    let gen_csr = efm_general_csr(data);
    let interp_asm = data.nefmK > 0 && (gen_csr || flex_interp_assemblable(model));
    let mut any_mf = false;
    for f in 0..nflex {
        if !flex_matrix_free(model, data, f, interp_asm, gen_csr) {
            continue;
        }
        any_mf = true;
        if let Some(island_u) = flex_island(model, data, f)
            && island_u < nisland
        {
            flex_adr[island_u + 1] += 1;
        }
    }
    if any_mf {
        word2 |= EFF_CHOL_MF_BIT;
        for c in 0..nisland {
            flex_adr[c + 1] += flex_adr[c];
        }
        for f in 0..nflex {
            if !flex_matrix_free(model, data, f, interp_asm, gen_csr) {
                continue;
            }
            if let Some(island_u) = flex_island(model, data, f)
                && island_u < nisland
            {
                let pos = idx(flex_adr[island_u]);
                flex_adr[island_u] += 1;
                flex_ind[pos] = to_i32(f);
            }
        }
        for c in (1..=nisland).rev() {
            flex_adr[c] = flex_adr[c - 1];
        }
        flex_adr[0] = 0;
    }

    packed_write_i32(&mut buf, 2, word2);
    packed_write_slice(&mut buf, isl.cov_adr_off, cov_adr);
    packed_write_slice(&mut buf, isl.cov_ind_off, cov_ind);
    packed_write_slice(&mut buf, isl.flex_adr_off, flex_adr);
    packed_write_slice(&mut buf, isl.flex_ind_off, flex_ind);

    data.efm_L = buf;
    data.nefmL = to_i32(ntail);
}

#[inline]
fn eff_mul_add_row3_island(
    r: &mut [Real],
    x: &[Real],
    dof2idof: &[i32],
    idofadr: i32,
    nv: usize,
    li: usize,
    v0: &[Real],
    v1: &[Real],
    v2: &[Real],
    ci: &[i32],
    nnz: usize,
) -> bool {
    let mut r0: Real = 0.0;
    let mut r1: Real = 0.0;
    let mut r2: Real = 0.0;
    let mut j = 0_usize;
    while j < nnz {
        let lc_i32 = dof2idof[idx(ci[j])] - idofadr;
        let Ok(lc) = usize::try_from(lc_i32) else {
            return true;
        };
        if lc + 3 > nv {
            return true;
        }
        let (x0, x1, x2) = (x[lc], x[lc + 1], x[lc + 2]);
        r0 += v0[j] * x0 + v0[j + 1] * x1 + v0[j + 2] * x2;
        r1 += v1[j] * x0 + v1[j + 1] * x1 + v1[j + 2] * x2;
        r2 += v2[j] * x0 + v2[j + 1] * x1 + v2[j + 2] * x2;
        j += 3;
    }
    r[li] += r0;
    r[li + 1] += r1;
    r[li + 2] += r2;
    false
}

#[inline]
fn eff_mul_add_row_island(
    r: &mut [Real],
    x: &[Real],
    dof2idof: &[i32],
    idofadr: i32,
    nv: usize,
    li: usize,
    v: &[Real],
    ci: &[i32],
    nnz: usize,
) -> bool {
    let mut acc: Real = 0.0;
    for j in 0..nnz {
        let lc_i32 = dof2idof[idx(ci[j])] - idofadr;
        let Ok(lc) = usize::try_from(lc_i32) else {
            return true;
        };
        if lc >= nv {
            return true;
        }
        acc += v[j] * x[lc];
    }
    r[li] += acc;
    false
}

/// Island-local effective-metric product `res += S_island * vec` in island-local `DoF` coordinates
/// (`mj_effMulAddIsland`).
///
/// # Panics
/// Panics if `data.efm_K` contains a column index outside `island`.
#[allow(clippy::float_cmp)]
pub fn eff_mul_add_island(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    island: usize,
) {
    if data.nisland == 1
        && i64::from(data.nidof) == model.nv
        && (efm_general_csr(data) || eff_no_matrix_free(data))
    {
        eff_mul_add(model, data, res, vec, true);
        return;
    }

    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        eff_mul_add_island_inner(
            model,
            data,
            res,
            vec,
            island,
            &mut sc.con_k_btri,
            &mut sc.island_mul,
        );
    });
}

#[allow(clippy::float_cmp)]
fn eff_mul_add_island_inner(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    island: usize,
    con_k_btri: &mut Vec<Real>,
    im: &mut IslandMulScratch,
) {
    let nv = idx(data.island_nv[island]);
    let idofadr_i32 = data.island_idofadr[island];
    let idofadr = idx(idofadr_i32);
    let island_i32 = to_i32(island);

    if !data.efm_diag.is_empty() {
        let diag = &data.efm_diag;
        let idof2dof = &data.map_idof2dof[idofadr..idofadr + nv];
        for k in 0..nv {
            res[k] += diag[idx(idof2dof[k])] * vec[k];
        }
    }

    if !data.efm_fluid.is_empty() {
        let fluid = &data.efm_fluid;
        let idof2dof = &data.map_idof2dof[idofadr..idofadr + nv];
        let dof2idof = &data.map_dof2idof;
        for k in 0..nv {
            let i = idx(idof2dof[k]);
            let start = idx(model.M_rowadr[i]);
            let diag = start + idx(model.M_rownnz[i]) - 1;
            let xk = vec[k];
            let mut acc = fluid[diag] * xk;
            for a in start..diag {
                let kc = idx(dof2idof[idx(model.M_colind[a])] - idofadr_i32);
                let f_val = fluid[a];
                acc += f_val * vec[kc];
                res[kc] += f_val * xk;
            }
            res[k] += acc;
        }
    }

    {
        let mut it = EffRank1Iter::default();
        while let Some(e) = eff_rank1_next(model, data, &mut it, false) {
            let ci = e.colind();
            if data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island_i32 {
                continue;
            }
            let rv = e.val();
            let dof2idof = &data.map_dof2idof;
            let mut dot_val: Real = 0.0;
            for j in 0..e.nnz {
                let kc = idx(dof2idof[idx(ci[j])] - idofadr_i32);
                dot_val += rv[j] * vec[kc];
            }
            dot_val *= e.scale;
            for j in 0..e.nnz {
                let kc = idx(dof2idof[idx(ci[j])] - idofadr_i32);
                res[kc] += dot_val * rv[j];
            }
        }
    }

    if data.nefmcon > 0 && !eff_con_k_mul_add(data, res, vec, Some(island), con_k_btri) {
        let nefmcon = idx(data.nefmcon);
        let ind = &data.efm_con_ind;
        let val = &data.efm_con_val;
        let dof2idof = &data.map_dof2idof;
        let mut adr = 0_usize;
        while adr < nefmcon {
            let nnz = idx(ind[adr]);
            let s = val[adr];
            let ci = &ind[adr + 2..adr + 2 + nnz];
            let rv = &val[adr + 2..adr + 2 + nnz];
            adr += 2 + nnz;
            if s == 0.0
                || nnz == 0
                || data.tree_island[idx(model.dof_treeid[idx(ci[0])])] != island_i32
            {
                continue;
            }
            let mut dot_val: Real = 0.0;
            for j in 0..nnz {
                let kc = idx(dof2idof[idx(ci[j])] - idofadr_i32);
                dot_val += rv[j] * vec[kc];
            }
            dot_val *= s;
            for j in 0..nnz {
                let kc = idx(dof2idof[idx(ci[j])] - idofadr_i32);
                res[kc] += dot_val * rv[j];
            }
        }
    }

    let isl_opt = eff_island_step(data);
    let gen_csr = efm_general_csr(data);

    if data.nefmK > 0 {
        let rowadr = &data.efm_K_rowadr;
        let rownnz = &data.efm_K_rownnz;
        let colind = &data.efm_K_colind;
        let val = &data.efm_K_val;
        let dof2idof = &data.map_dof2idof;
        let idof2dof = &data.map_idof2dof[idofadr..idofadr + nv];
        let mut col_err = false;

        if data.nefmdof > 0
            && !gen_csr
            && let Some(ref isl) = isl_opt
        {
            let dofid = &data.efm_dofid;
            let p_start = idx(packed_read_i32(&data.efm_L, isl.cov_adr_off + island));
            let p_end = idx(packed_read_i32(&data.efm_L, isl.cov_adr_off + island + 1));
            for p in p_start..p_end {
                let cov_k = idx(packed_read_i32(&data.efm_L, isl.cov_ind_off + p));
                let i = idx(dofid[cov_k]);
                let ra0 = idx(rowadr[i]);
                let ra1 = idx(rowadr[i + 1]);
                let ra2 = idx(rowadr[i + 2]);
                let nnz = idx(rownnz[i]);
                let li = idx(dof2idof[i] - idofadr_i32);
                col_err = eff_mul_add_row3_island(
                    res,
                    vec,
                    dof2idof,
                    idofadr_i32,
                    nv,
                    li,
                    &val[ra0..ra0 + nnz],
                    &val[ra1..ra1 + nnz],
                    &val[ra2..ra2 + nnz],
                    &colind[ra0..ra0 + nnz],
                    nnz,
                );
                if col_err {
                    break;
                }
            }
        } else if data.nefmdof > 0 && !gen_csr {
            let mut k = 0_usize;
            while k < nv {
                let i_i32 = idof2dof[k];
                let i = idx(i_i32);
                let nnz_i32 = rownnz[i];
                if nnz_i32 == 0 {
                    k += 1;
                    continue;
                }
                let nnz = idx(nnz_i32);
                let ra0 = idx(rowadr[i]);
                if k + 2 < nv
                    && idof2dof[k + 1] == i_i32 + 1
                    && idof2dof[k + 2] == i_i32 + 2
                    && rownnz[i + 1] == nnz_i32
                    && rownnz[i + 2] == nnz_i32
                    && nnz.is_multiple_of(3)
                {
                    let ra1 = idx(rowadr[i + 1]);
                    let ra2 = idx(rowadr[i + 2]);
                    col_err = eff_mul_add_row3_island(
                        res,
                        vec,
                        dof2idof,
                        idofadr_i32,
                        nv,
                        k,
                        &val[ra0..ra0 + nnz],
                        &val[ra1..ra1 + nnz],
                        &val[ra2..ra2 + nnz],
                        &colind[ra0..ra0 + nnz],
                        nnz,
                    );
                    k += 3;
                } else {
                    col_err = eff_mul_add_row_island(
                        res,
                        vec,
                        dof2idof,
                        idofadr_i32,
                        nv,
                        k,
                        &val[ra0..ra0 + nnz],
                        &colind[ra0..ra0 + nnz],
                        nnz,
                    );
                    k += 1;
                }
                if col_err {
                    break;
                }
            }
        } else {
            for k in 0..nv {
                let i = idx(idof2dof[k]);
                let nnz = idx(rownnz[i]);
                if nnz == 0 {
                    continue;
                }
                let ra0 = idx(rowadr[i]);
                col_err = eff_mul_add_row_island(
                    res,
                    vec,
                    dof2idof,
                    idofadr_i32,
                    nv,
                    k,
                    &val[ra0..ra0 + nnz],
                    &colind[ra0..ra0 + nnz],
                    nnz,
                );
                if col_err {
                    break;
                }
            }
        }
        assert!(!col_err, "flex stiffness column outside island {island}");
    }

    let nflex = mjsize_usize(model.nflex);
    let interp_asm = data.nefmK > 0 && (gen_csr || flex_interp_assemblable(model));
    let mut has_mf = if !gen_csr && let Some(ref isl) = isl_opt {
        packed_read_i32(&data.efm_L, isl.flex_adr_off + island)
            < packed_read_i32(&data.efm_L, isl.flex_adr_off + island + 1)
    } else {
        false
    };
    if !gen_csr && isl_opt.is_none() && !eff_chol_no_mf(data) {
        for f in 0..nflex {
            if flex_matrix_free(model, data, f, interp_asm, gen_csr)
                && flex_island(model, data, f) == Some(island)
            {
                has_mf = true;
                break;
            }
        }
    }

    if has_mf {
        let total_nv = mjsize_usize(model.nv);
        let h = model.opt.timestep;
        let s1 = if model_disabled(model, DisableFlags::SPRING) {
            0.0
        } else {
            h * h
        };
        let s2 = if model_disabled(model, DisableFlags::DAMPER) {
            0.0
        } else {
            h
        };
        let mark = stack_mark(&mut data.arena);
        stack_account::<Real>(&mut data.arena, total_nv);
        stack_account::<Real>(&mut data.arena, total_nv);

        reuse_zero(&mut im.gvec, total_nv);
        reuse_zero(&mut im.gres, total_nv);
        let gvec = &mut im.gvec;
        let gres = &mut im.gres;
        for k in 0..nv {
            gvec[idx(data.map_idof2dof[idofadr + k])] = vec[k];
        }

        im.flex_list.clear();
        if let Some(ref isl) = isl_opt {
            let f0 = idx(packed_read_i32(&data.efm_L, isl.flex_adr_off + island));
            let f1 = idx(packed_read_i32(&data.efm_L, isl.flex_adr_off + island + 1));
            for p in f0..f1 {
                im.flex_list
                    .push(idx(packed_read_i32(&data.efm_L, isl.flex_ind_off + p)));
            }
        } else {
            for f in 0..nflex {
                if flex_matrix_free(model, data, f, interp_asm, gen_csr)
                    && flex_island(model, data, f) == Some(island)
                {
                    im.flex_list.push(f);
                }
            }
        }

        let krot = core::mem::take(&mut data.flexelem_krot);
        let krot_opt = (!krot.is_empty()).then_some(krot.as_slice());
        for &f in &im.flex_list {
            if model.flex_interp[f] > 0 {
                flex_interp_mul_range(model, data, gres, gvec, -s1, -s2, krot_opt, f, f + 1);
            } else {
                flex_bend_mul_range(model, data, gres, gvec, s1, s2, f, f + 1);
                flex_stretch_mul_range(model, data, gres, gvec, s1, s2, f, f + 1);
            }
        }
        data.flexelem_krot = krot;

        for k in 0..nv {
            res[k] += gres[idx(data.map_idof2dof[idofadr + k])];
        }
        stack_free(&mut data.arena, mark);
    }
}

/// Apply the step's `3x3`-blocked sparse Cholesky factor on covered triples of `island` (`effCholApplyIsland`).
fn eff_chol_apply_island(
    data: &mut MjData,
    cs: &EffCholLayout,
    island: usize,
    x: &mut [Real],
    rhs: &[Real],
    bc: &mut Vec<Real>,
    xc: &mut Vec<Real>,
) {
    let nb = idx(data.nefmdof);
    let island_i32 = to_i32(island);
    let idofadr_i32 = data.island_idofadr[island];

    let mark = stack_mark(&mut data.arena);
    stack_account::<Real>(&mut data.arena, cs.n);
    stack_account::<Real>(&mut data.arena, cs.n);

    reuse_zero(bc, cs.n);
    reuse_zero(xc, cs.n);
    {
        let meta = &data.efm_L[..cs.val_off];
        let l_val = &data.efm_L[cs.val_off..cs.val_off + cs.n_l];
        let dofid = &data.efm_dofid;
        for k in 0..nb {
            let i = idx(dofid[k]);
            let p = 3 * idx(packed_read_i32(meta, cs.perm_off + k));
            if data.dof_island[i] == island_i32 {
                let loc = idx(data.map_dof2idof[i] - idofadr_i32);
                bc[p] = rhs[loc];
                bc[p + 1] = rhs[loc + 1];
                bc[p + 2] = rhs[loc + 2];
            } else {
                bc[p] = 0.0;
                bc[p + 1] = 0.0;
                bc[p + 2] = 0.0;
            }
        }
        eff_chol_solve_blocked(xc, meta, l_val, bc, cs);
        for k in 0..nb {
            let i = idx(dofid[k]);
            if data.dof_island[i] == island_i32 {
                let p = 3 * idx(packed_read_i32(meta, cs.perm_off + k));
                let loc = idx(data.map_dof2idof[i] - idofadr_i32);
                x[loc] = xc[p];
                x[loc + 1] = xc[p + 1];
                x[loc + 2] = xc[p + 2];
            }
        }
    }
    stack_free(&mut data.arena, mark);
}

/// Island-local metric preconditioner `x ~= (M + B)_island^-1 * b` in island-local `DoF`
/// coordinates (`mj_effPrecIsland`).
pub fn eff_prec_island(
    model: &MjModel,
    data: &mut MjData,
    x: &mut [Real],
    b: &[Real],
    island: usize,
    l_buf: Option<&[Real]>,
    q_ld: &[Real],
    q_ldiag_inv: &[Real],
    m_rownnz: &[i32],
    m_rowadr: &[i32],
    m_colind: &[i32],
) {
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        eff_prec_island_inner(
            model,
            data,
            x,
            b,
            island,
            l_buf,
            q_ld,
            q_ldiag_inv,
            m_rownnz,
            m_rowadr,
            m_colind,
            &mut sc.prec,
        );
    });
}

fn eff_prec_island_inner(
    model: &MjModel,
    data: &mut MjData,
    x: &mut [Real],
    b: &[Real],
    island: usize,
    l_buf: Option<&[Real]>,
    q_ld: &[Real],
    q_ldiag_inv: &[Real],
    m_rownnz: &[i32],
    m_rowadr: &[i32],
    m_colind: &[i32],
    prec: &mut PrecScratch,
) {
    let nv = idx(data.island_nv[island]);
    let idofadr_i32 = data.island_idofadr[island];
    let idofadr = idx(idofadr_i32);

    let mut isl_opt = eff_island_step(data);
    let mut has_cov = isl_opt.as_ref().is_some_and(|isl| {
        packed_read_i32(&data.efm_L, isl.cov_adr_off + island)
            < packed_read_i32(&data.efm_L, isl.cov_adr_off + island + 1)
    });
    let nb = idx(data.nefmdof);
    if isl_opt.is_none()
        && nb > 0
        && (l_buf.is_some() || eff_chol_reserved(data) || eff_chol_can_reserve(model, data))
    {
        let mut lo = 0_usize;
        let mut c = 0_usize;
        while c + 2 < nv {
            let i_i32 = data.map_idof2dof[idofadr + c];
            if data.efm_K_rownnz[idx(i_i32)] > 0
                && eff_find_dof(&data.efm_dofid, nb, i_i32, &mut lo).is_some()
            {
                has_cov = true;
                break;
            }
            c += 1;
        }
    }

    let chol_layout = if l_buf.is_none() && has_cov {
        eff_chol_ready(model, data, prec)
    } else {
        None
    };
    let use_chol = chol_layout.is_some();
    if use_chol {
        isl_opt = eff_island_step(data);
    }
    let use_fold = l_buf.is_some() && has_cov;

    let mut has_twist = false;
    if !data.efm_sdiag.is_empty() {
        let nflex = mjsize_usize(model.nflex);
        for f in 0..nflex {
            if !model.flex_rigid[f]
                && rod_has_twist(model, f)
                && flex_island(model, data, f) == Some(island)
            {
                has_twist = true;
                break;
            }
        }
    }

    if !use_chol && !use_fold && !has_twist {
        copy(&mut x[..nv], &b[..nv]);
        solve_ld(
            &mut x[..nv],
            q_ld,
            q_ldiag_inv,
            nv,
            1,
            m_rownnz,
            m_rowadr,
            m_colind,
            None,
        );
        return;
    }

    let mark = stack_mark(&mut data.arena);
    stack_account::<Real>(&mut data.arena, nv);
    copy(&mut x[..nv], &b[..nv]);

    if use_chol || use_fold {
        if let Some(ref isl) = isl_opt {
            let q_start = idx(packed_read_i32(&data.efm_L, isl.cov_adr_off + island));
            let q_end = idx(packed_read_i32(&data.efm_L, isl.cov_adr_off + island + 1));
            for q in q_start..q_end {
                let cov_k = idx(packed_read_i32(&data.efm_L, isl.cov_ind_off + q));
                let i = idx(data.efm_dofid[cov_k]);
                let c = idx(data.map_dof2idof[i] - idofadr_i32);
                x[c] = 0.0;
                x[c + 1] = 0.0;
                x[c + 2] = 0.0;
            }
        } else {
            let mut lo = 0_usize;
            let mut c = 0_usize;
            while c + 2 < nv {
                let i_i32 = data.map_idof2dof[idofadr + c];
                if data.efm_K_rownnz[idx(i_i32)] > 0
                    && eff_find_dof(&data.efm_dofid, nb, i_i32, &mut lo).is_some()
                {
                    x[c] = 0.0;
                    x[c + 1] = 0.0;
                    x[c + 2] = 0.0;
                    c += 3;
                } else {
                    c += 1;
                }
            }
        }
        if let Some(l_diag) = l_buf
            && has_cov
        {
            eff_tree_blocks_zero(x, l_diag, nv);
        }
    }

    solve_ld(
        &mut x[..nv],
        q_ld,
        q_ldiag_inv,
        nv,
        1,
        m_rownnz,
        m_rowadr,
        m_colind,
        None,
    );
    if has_twist {
        eff_twist_solve(model, data, x, b, Some(island), l_buf, &mut prec.twist);
    }

    if let Some(l_diag) = l_buf
        && has_cov
    {
        if let Some(ref isl) = isl_opt {
            let q_start = idx(packed_read_i32(&data.efm_L, isl.cov_adr_off + island));
            let q_end = idx(packed_read_i32(&data.efm_L, isl.cov_adr_off + island + 1));
            for q in q_start..q_end {
                let cov_k = idx(packed_read_i32(&data.efm_L, isl.cov_ind_off + q));
                let i = idx(data.efm_dofid[cov_k]);
                let c = idx(data.map_dof2idof[i] - idofadr_i32);
                x[c] = b[c] * l_diag[c];
                x[c + 1] = b[c + 1] * l_diag[c + 1];
                x[c + 2] = b[c + 2] * l_diag[c + 2];
            }
        } else {
            let mut lo = 0_usize;
            let mut c = 0_usize;
            while c + 2 < nv {
                let i_i32 = data.map_idof2dof[idofadr + c];
                if data.efm_K_rownnz[idx(i_i32)] > 0
                    && eff_find_dof(&data.efm_dofid, nb, i_i32, &mut lo).is_some()
                {
                    x[c] = b[c] * l_diag[c];
                    x[c + 1] = b[c + 1] * l_diag[c + 1];
                    x[c + 2] = b[c + 2] * l_diag[c + 2];
                    c += 3;
                } else {
                    c += 1;
                }
            }
        }
        eff_tree_blocks_solve(x, b, l_diag, nv);
    } else if let Some(ref cs) = chol_layout {
        eff_chol_apply_island(data, cs, island, x, b, &mut prec.chol_bc, &mut prec.chol_xc);
    }

    stack_free(&mut data.arena, mark);
}

// ------------------------------ Passive flex-contact rows & `eff_build` ------------------------------

#[inline]
fn contact_no_dofs(model: &MjModel, body: &[i32]) -> bool {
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

#[inline]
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

#[inline]
fn body_last_dof(model: &MjModel, body: usize) -> i32 {
    let b = idx(model.body_weldid[body]);
    if model.body_dofnum[b] > 0 {
        model.body_dofadr[b] + model.body_dofnum[b] - 1
    } else {
        -1
    }
}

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

#[inline]
fn contact_pair_nnz(model: &MjModel, b1: usize, b2: usize) -> usize {
    if model.body_treeid[b1] != model.body_treeid[b2] {
        return contact_side_nnz(model, b1) + contact_side_nnz(model, b2);
    }
    let mut da1 = body_last_dof(model, b1);
    let mut da2 = body_last_dof(model, b2);
    let mut nv_cnt = 0_usize;
    while da1 != da2 {
        if da2 > da1 {
            da2 = model.dof_parentid[idx(da2)];
        } else {
            da1 = model.dof_parentid[idx(da1)];
        }
        nv_cnt += 1;
    }
    nv_cnt
}

/// Translational contact Jacobian (or `DoF` count when `jacdifp` is `None`) for `dim <= 3`
/// (`mj_contactJacobian` with `jacdifr == NULL`).
fn contact_jacobian_local(
    model: &MjModel,
    data: &mut MjData,
    con: &MjContact,
    dim: usize,
    jacdifp: Option<&mut [Real]>,
    jac1p: Option<&mut [Real]>,
    jac2p: Option<&mut [Real]>,
    chain: &mut [i32],
) -> usize {
    if let Some([b0, b1]) = contact_single_body(model, con) {
        let pair = [to_i32(b0), to_i32(b1)];
        if contact_no_dofs(model, &pair) {
            return 0;
        }
        let Some(jdp) = jacdifp else {
            return if is_sparse(model) {
                contact_pair_nnz(model, b0, b1)
            } else {
                mjsize_usize(model.nv)
            };
        };
        return jac_dif_pair(
            model,
            data,
            Some(chain),
            b0,
            b1,
            &con.pos,
            &con.pos,
            jac1p,
            jac2p,
            Some(jdp),
            None,
            None,
            None,
            is_sparse(model),
            true,
        );
    }

    let mut bid = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
    let mut bweight = [0.0 as Real; 2 * MJ_MAX_FLEX_INTERP_W];
    let want_w = jacdifp.is_some();
    let nb0 = contact_body_weight(
        model,
        data,
        con,
        0,
        &mut bid,
        if want_w { Some(&mut bweight) } else { None },
    );
    if want_w {
        scl_in_place(&mut bweight[..nb0], -1.0);
    }
    let nb1 = contact_body_weight(
        model,
        data,
        con,
        1,
        &mut bid[nb0..],
        if want_w {
            Some(&mut bweight[nb0..])
        } else {
            None
        },
    );
    let nb = nb0 + nb1;
    let bw_slice: &[Real] = if want_w { &bweight[..nb] } else { &[] };
    contact_jacobian_bodies(
        model,
        data,
        con,
        dim,
        nb,
        &bid[..nb],
        bw_slice,
        jacdifp,
        None,
        Some(chain),
    )
}

/// Append one packed passive-contact row at `adr` (`effContactRow`).
#[allow(clippy::float_cmp)]
fn eff_contact_row(
    data: &mut MjData,
    adr: usize,
    row: &[Real],
    chain: &[i32],
    nv_con: usize,
    is_sparse_j: bool,
    scale: Real,
    force: Real,
    conid: i32,
) -> usize {
    let mut nnz = 0_usize;
    for a in 0..nv_con {
        if !is_sparse_j && row[a] == 0.0 {
            continue;
        }
        data.efm_con_ind[adr + 2 + nnz] = if is_sparse_j { chain[a] } else { to_i32(a) };
        data.efm_con_val[adr + 2 + nnz] = row[a];
        nnz += 1;
    }
    if nnz == 0 {
        return adr;
    }
    data.efm_con_ind[adr] = to_i32(nnz);
    data.efm_con_ind[adr + 1] = conid;
    data.efm_con_val[adr] = scale;
    data.efm_con_val[adr + 1] = force;
    adr + 2 + nnz
}

/// Publish passive flex contacts into `data.efm_con_ind` / `data.efm_con_val` (`effContactBuild`).
fn eff_contact_build(model: &MjModel, data: &mut MjData, h: Real, cb: &mut ContactBuildScratch) {
    data.nefmcon = 0;
    let ncon = idx(data.ncon);
    if ncon == 0 || !flex_passive_contact_any(model) {
        return;
    }
    let scale = h * h;
    let nv = mjsize_usize(model.nv);
    let is_sparse_j = is_sparse(model);
    let nflex = mjsize_usize(model.nflex);

    let mark = stack_mark(&mut data.arena);
    for _ in 0..4 {
        stack_account::<Real>(&mut data.arena, 3 * nv);
    }
    stack_account::<i32>(&mut data.arena, nv);
    if nflex > 0 {
        stack_account::<Real>(&mut data.arena, nflex);
    }

    reuse_zero(&mut cb.jacdif, 3 * nv);
    reuse_zero(&mut cb.jac1, 3 * nv);
    reuse_zero(&mut cb.jac2, 3 * nv);
    reuse_zero(&mut cb.jacn, 3 * nv);
    reuse_zero(&mut cb.chain, nv);
    reuse_zero(&mut cb.flex_scale, nflex);
    let jacdif = &mut cb.jacdif;
    let jac1 = &mut cb.jac1;
    let jac2 = &mut cb.jac2;
    let jacn = &mut cb.jacn;
    let chain = &mut cb.chain;
    let flex_scale = &mut cb.flex_scale;
    let mut max_side = 0_usize;
    for f in 0..nflex {
        let o = model.flex_interp[f];
        flex_scale[f] = flex_contact_scale(model, data, f);
        if o != 0 {
            let sn = if (0..2).contains(&o) {
                8
            } else {
                MJ_MAX_FLEX_INTERP_W
            };
            max_side = max_side.max(sn);
        }
    }
    let flex_scale_opt = (nflex > 0).then_some(flex_scale.as_slice());

    stack_account::<Real>(&mut data.arena, ncon);
    reuse_zero(&mut cb.kcon, ncon);
    let kcon = &mut cb.kcon;

    let mut cache_mark: Option<StackMark> = None;
    let cache_adr = &mut cb.cache_adr;
    let cache_nb = &mut cb.cache_nb;
    let cache_bid = &mut cb.cache_bid;
    let cache_bw = &mut cb.cache_bw;
    let mut cache_cap = 0_usize;
    let mut cache_used = 0_usize;

    if max_side > 0 {
        let avail = data.arena.bytes_available();
        let pass1_scratch = if is_sparse_j {
            c_stack_frame_bytes() + 2 * eff_int_bytes(nv)
        } else {
            0
        };
        let fixed = c_stack_frame_bytes()
            + 2 * eff_int_bytes(ncon)
            + pass1_scratch
            + (eff_int_bytes(1) - size_of::<i32>())
            + (eff_num_bytes(1) - size_of::<Real>());
        let entry_bytes = size_of::<i32>() + size_of::<Real>();
        if avail > fixed + entry_bytes {
            let cap_mem = ((avail - fixed) / 4) / entry_bytes;
            let cap_max = ncon * (2 * max_side);
            cache_cap = cap_mem.min(cap_max).min(i32::MAX as usize);
            let cache_bytes = c_stack_frame_bytes()
                + 2 * eff_int_bytes(ncon)
                + eff_int_bytes(cache_cap)
                + eff_num_bytes(cache_cap);
            if cache_cap > 0 && cache_bytes + pass1_scratch <= avail {
                let cmark = stack_mark(&mut data.arena);
                stack_account::<i32>(&mut data.arena, ncon);
                stack_account::<i32>(&mut data.arena, ncon);
                stack_account::<i32>(&mut data.arena, cache_cap);
                stack_account::<Real>(&mut data.arena, cache_cap);
                reuse_zero(cache_adr, ncon);
                reuse_zero(cache_nb, ncon);
                reuse_zero(cache_bid, cache_cap);
                reuse_zero(cache_bw, cache_cap);
                cache_mark = Some(cmark);
            }
        }
    }

    let mut bid = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
    let mut bw = [0.0 as Real; 2 * MJ_MAX_FLEX_INTERP_W];
    for i in 0..ncon {
        if cache_mark.is_some() {
            cache_nb[i] = 0;
        }
        let con = data.contact[i];
        if con.exclude != 4 {
            kcon[i] = 0.0;
            continue;
        }
        let f0 = con.flex[0];
        let f1 = con.flex[1];
        let interp0 = f0 >= 0 && model.flex_interp[idx(f0)] != 0;
        let interp1 = f1 >= 0 && model.flex_interp[idx(f1)] != 0;
        let dim = idx(con.dim.min(3));

        let nv_con = if interp0 || interp1 {
            let nb0 = contact_body_weight(model, data, &con, 0, &mut bid, Some(&mut bw));
            let nb1 =
                contact_body_weight(model, data, &con, 1, &mut bid[nb0..], Some(&mut bw[nb0..]));
            let nb = nb0 + nb1;
            let side_nb = [to_i32(nb0), to_i32(nb1)];
            let side_bid: [&[i32]; 2] = [&bid[..nb0], &bid[nb0..nb]];
            let side_bw: [&[Real]; 2] = [&bw[..nb0], &bw[nb0..nb]];
            kcon[i] = flex_contact_stiffness(
                model,
                data,
                &con,
                flex_scale_opt,
                Some(&side_nb),
                Some(side_bid),
                Some(side_bw),
            );
            if kcon[i] <= 0.0 {
                continue;
            }
            let cnt = contact_jacobian_bodies(
                model,
                data,
                &con,
                dim,
                nb,
                &bid[..nb],
                &[],
                None,
                None,
                Some(chain.as_mut_slice()),
            );
            if cnt > 0 && cache_mark.is_some() && nb > 0 && cache_used + nb <= cache_cap {
                scl_in_place(&mut bw[..nb0], -1.0);
                cache_adr[i] = cache_used;
                cache_nb[i] = nb;
                cache_bid[cache_used..cache_used + nb].copy_from_slice(&bid[..nb]);
                cache_bw[cache_used..cache_used + nb].copy_from_slice(&bw[..nb]);
                cache_used += nb;
            }
            cnt
        } else {
            kcon[i] = flex_contact_stiffness(model, data, &con, flex_scale_opt, None, None, None);
            if kcon[i] <= 0.0 {
                continue;
            }
            contact_jacobian_local(model, data, &con, dim, None, None, None, chain)
        };

        if nv_con > 0 {
            data.nefmcon += to_i32(2 + nv_con);
            if con.dim >= 3 && con.friction[0] > 0.0 {
                data.nefmcon += to_i32(2 * (2 + nv_con));
            }
        } else {
            data.contact[i].exclude = 3;
        }
    }

    if data.nefmcon == 0 {
        if let Some(cmark) = cache_mark {
            stack_free(&mut data.arena, cmark);
        }
        stack_free(&mut data.arena, mark);
        return;
    }

    let nefmcon_cap = idx(data.nefmcon);
    if let Some(cmark) = cache_mark {
        let pass2_scratch = c_stack_frame_bytes()
            + if is_sparse_j {
                3 * eff_num_bytes(3 * nv) + 2 * eff_int_bytes(nv)
            } else {
                eff_num_bytes(3 * nv)
            };
        let efm_need = eff_int_bytes(nefmcon_cap) + eff_num_bytes(nefmcon_cap) + pass2_scratch;
        if efm_need > data.arena.bytes_available() {
            stack_free(&mut data.arena, cmark);
            cache_mark = None;
        }
    }

    efm_alloc(&mut data.arena, &mut data.efm_con_ind, nefmcon_cap);
    efm_alloc(&mut data.arena, &mut data.efm_con_val, nefmcon_cap);

    let mut adr = 0_usize;
    for i in 0..ncon {
        let con = data.contact[i];
        let k = kcon[i];
        if con.exclude != 4 || k <= 0.0 {
            continue;
        }
        let dim = idx(con.dim.min(3));
        let nv_con = if cache_mark.is_some() && cache_nb[i] > 0 {
            let adr_c = cache_adr[i];
            let nb = cache_nb[i];
            contact_jacobian_bodies(
                model,
                data,
                &con,
                dim,
                nb,
                &cache_bid[adr_c..adr_c + nb],
                &cache_bw[adr_c..adr_c + nb],
                Some(jacdif.as_mut_slice()),
                None,
                Some(chain.as_mut_slice()),
            )
        } else {
            contact_jacobian_local(
                model,
                data,
                &con,
                dim,
                Some(jacdif.as_mut_slice()),
                Some(jac1.as_mut_slice()),
                Some(jac2.as_mut_slice()),
                chain,
            )
        };
        if nv_con == 0 {
            continue;
        }

        let nr_con = if con.dim > 1 { 3 } else { 1 };
        mul_mat_mat(
            &mut jacn[..nr_con * nv_con],
            &con.frame[..3 * nr_con],
            &jacdif[..3 * nv_con],
            nr_con,
            3,
            nv_con,
        );
        let s = flex_contact_slack(k, con.dist, 0.0);
        let fn_val = -k * flex_contact_residual(k, con.dist, s, 0.0);
        let conid = to_i32(i);
        adr = eff_contact_row(
            data,
            adr,
            &jacn[..nv_con],
            chain,
            nv_con,
            is_sparse_j,
            scale * k,
            fn_val,
            conid,
        );

        if con.dim >= 3 && con.friction[0] > 0.0 && fn_val > 0.0 {
            for r in 0..2 {
                adr = eff_contact_row(
                    data,
                    adr,
                    &jacn[(r + 1) * nv_con..(r + 2) * nv_con],
                    chain,
                    nv_con,
                    is_sparse_j,
                    0.0,
                    0.0,
                    !conid,
                );
            }
        }
    }

    data.nefmcon = to_i32(adr);
    if let Some(cmark) = cache_mark {
        stack_free(&mut data.arena, cmark);
    }
    stack_free(&mut data.arena, mark);
}

/// Refresh velocity-dependent tangent friction rows of passive flex contacts and accumulate normal
/// forces into `data.qfrc_spring` and friction forces into `data.qfrc_damper`
/// (`mj_effContactPassive`).
#[allow(clippy::float_cmp)]
pub fn eff_contact_passive(model: &MjModel, data: &mut MjData) {
    let nefmcon = idx(data.nefmcon);
    if nefmcon == 0 {
        return;
    }
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        let h = model.opt.timestep;
        let nflex = mjsize_usize(model.nflex);
        let mut has_flex_scale = false;
        let mut scale_mark: Option<StackMark> = None;
        let mut updated_tangent = false;

        let mut adr = 0_usize;
        while adr < nefmcon {
            let tag = data.efm_con_ind[adr + 1];
            let con_idx: i32;
            let hk: Real;
            let fn_val: Real;
            let mut vel0: Real = 0.0;

            if tag >= 0 {
                con_idx = tag;
                let nnz = idx(data.efm_con_ind[adr]);
                hk = data.efm_con_val[adr] / h;
                fn_val = data.efm_con_val[adr + 1];
                for a in 0..nnz {
                    let col = idx(data.efm_con_ind[adr + 2 + a]);
                    let rval = data.efm_con_val[adr + 2 + a];
                    data.qfrc_spring[col] += fn_val * rval;
                }
                let next = adr + 2 + nnz;
                if next >= nefmcon || data.efm_con_ind[next + 1] != !con_idx {
                    adr = next;
                    continue;
                }
                for a in 0..nnz {
                    let col = idx(data.efm_con_ind[adr + 2 + a]);
                    vel0 += data.efm_con_val[adr + 2 + a] * data.qvel[col];
                }
                adr = next;
            } else {
                con_idx = !tag;
                if !has_flex_scale && nflex > 0 {
                    let mark = stack_mark(&mut data.arena);
                    stack_account::<Real>(&mut data.arena, nflex);
                    reuse_zero(&mut sc.contact_passive_scale, nflex);
                    for (f, slot) in sc.contact_passive_scale.iter_mut().enumerate() {
                        *slot = flex_contact_scale(model, data, f);
                    }
                    has_flex_scale = true;
                    scale_mark = Some(mark);
                }
                let con = &data.contact[idx(con_idx)];
                let flex_scale_opt = has_flex_scale.then_some(sc.contact_passive_scale.as_slice());
                let k = flex_contact_stiffness(model, data, con, flex_scale_opt, None, None, None);
                let s = flex_contact_slack(k, con.dist, 0.0);
                hk = h * k;
                fn_val = -k * flex_contact_residual(k, con.dist, s, 0.0);
            }

            let mut tadr = [0_usize; 2];
            let mut nt = 0_usize;
            let mut vt = [0.0 as Real; 2];
            while adr < nefmcon && data.efm_con_ind[adr + 1] == !con_idx && nt < 2 {
                let tnnz = idx(data.efm_con_ind[adr]);
                let mut vtr: Real = 0.0;
                for a in 0..tnnz {
                    let col = idx(data.efm_con_ind[adr + 2 + a]);
                    vtr += data.efm_con_val[adr + 2 + a] * data.qvel[col];
                }
                tadr[nt] = adr;
                vt[nt] = vtr;
                nt += 1;
                adr += 2 + tnnz;
            }

            let con = &data.contact[idx(con_idx)];
            let c = if con.dist - h * vel0 <= 0.0 {
                flex_contact_friction(
                    con.friction[0],
                    fn_val,
                    (vt[0] * vt[0] + vt[1] * vt[1]).sqrt(),
                    hk,
                )
            } else {
                0.0
            };
            for r in 0..nt {
                updated_tangent = true;
                let tr = tadr[r];
                let tnnz = idx(data.efm_con_ind[tr]);
                let ft = -c * vt[r];
                data.efm_con_val[tr] = h * c;
                data.efm_con_val[tr + 1] = ft;
                if ft != 0.0 {
                    for a in 0..tnnz {
                        let col = idx(data.efm_con_ind[tr + 2 + a]);
                        data.qfrc_damper[col] += ft * data.efm_con_val[tr + 2 + a];
                    }
                }
            }
        }

        if updated_tangent && eff_chol_reserved(data) && data.efm_L[0] == 1.0 {
            data.efm_L[0] = EFF_CHOL_PENDING;
        }
        if updated_tangent && eff_con_k_reserved(data) && data.efm_conK[0] == EFF_CONK_READY {
            data.efm_conK[0] = EFF_CONK_PENDING;
        }

        if let Some(mark) = scale_mark {
            stack_free(&mut data.arena, mark);
        }
    });
}

/// Build (or deactivate when `!active`) the per-step implicit effective metric on `data.arena`
/// (`mj_effBuild`).
///
/// # Panics
/// Panics if `data.arena` overflows during persistent metric allocation.
pub fn eff_build(model: &MjModel, data: &mut MjData, active: bool, flg_factor: bool) {
    let nv = mjsize_usize(model.nv);
    data.efm_active = 0;
    data.nefmK = 0;
    data.nefmcon = 0;
    data.nefmconK = 0;
    data.nefmT = 0;
    data.nefmdof = 0;
    data.nefmL = 0;
    data.nefmA = 0;
    data.efm_diag.clear();
    data.efm_ck.clear();
    data.efm_sdiag.clear();
    data.efm_fluid.clear();
    data.efm_tid.clear();
    data.efm_ts.clear();
    data.efm_tk.clear();
    data.efm_aid.clear();
    data.efm_as.clear();
    data.efm_ak.clear();
    data.efm_ca.clear();
    data.efm_K_colind.clear();
    data.efm_K_val.clear();
    data.efm_dofid.clear();
    data.efm_con_ind.clear();
    data.efm_con_val.clear();
    data.efm_conK.clear();
    data.efm_L.clear();
    if !active {
        return;
    }
    with_slot::<MetricScratch, _>(data, SLOT_METRIC, |data, sc| {
        let h = model.opt.timestep;

        {
            let mut krot = core::mem::take(&mut data.flexelem_krot);
            flex_interp_cache_krot(model, data, &mut krot);
            data.flexelem_krot = krot;
        }

        efm_alloc(&mut data.arena, &mut data.efm_c, nv);
        efm_alloc(&mut data.arena, &mut data.efm_ck, nv);
        let mut any_diag = eff_diag_stiff(model, data);
        if !any_diag {
            any_diag = (0..nv).any(|i| dof_damp_possible(model, i));
        }

        let sleep_filter =
            model_enabled(model, EnableFlags::SLEEP) && i64::from(data.ntree_awake) < model.ntree;
        let ntendon = mjsize_usize(model.ntendon);
        if ntendon > 0 && eff_couplings(model) {
            efm_alloc(&mut data.arena, &mut data.efm_tid, ntendon);
            efm_alloc(&mut data.arena, &mut data.efm_ts, ntendon);
            efm_alloc(&mut data.arena, &mut data.efm_tk, ntendon);
            for i in 0..ntendon {
                if !eff_tendon_possible(model, i) {
                    continue;
                }
                if sleep_filter
                    && sleep_state_or_awake(model, data, ObjType::Tendon, i) != SleepState::Awake
                {
                    continue;
                }
                let slot = idx(data.nefmT);
                data.efm_ts[slot] = 0.0;
                data.efm_tid[slot] = to_i32(i);
                data.nefmT += 1;
            }
        }

        let nactuator = mjsize_usize(model.nactuator);
        let any_act =
            eff_couplings(model) && (0..nactuator).any(|i| eff_actuator_possible(model, i));
        if any_act {
            efm_alloc(&mut data.arena, &mut data.efm_aid, nactuator);
            efm_alloc(&mut data.arena, &mut data.efm_as, nactuator);
            efm_alloc(&mut data.arena, &mut data.efm_ak, nactuator);
            efm_alloc(&mut data.arena, &mut data.efm_ca, nv);
        }

        let passive = !(model_disabled(model, DisableFlags::SPRING)
            && model_disabled(model, DisableFlags::DAMPER));
        let any_fluid = passive && (model.opt.viscosity > 0.0 || model.opt.density > 0.0);
        let nflex = mjsize_usize(model.nflex);
        let any_twist = passive
            && eff_couplings(model)
            && (0..nflex).any(|f| !model.flex_rigid[f] && rod_has_twist(model, f));

        if any_diag || data.nefmT > 0 || any_act || any_fluid || any_twist {
            efm_alloc(&mut data.arena, &mut data.efm_diag, nv);
            efm_alloc(&mut data.arena, &mut data.efm_sdiag, nv);
        }
        if any_fluid {
            let n_c = mjsize_usize(model.nC);
            efm_alloc(&mut data.arena, &mut data.efm_fluid, n_c);
        }

        let s1 = if model_disabled(model, DisableFlags::SPRING) {
            0.0
        } else {
            h * h
        };
        let s2 = if model_disabled(model, DisableFlags::DAMPER) {
            0.0
        } else {
            h
        };

        let gen_csr = model.opt.solver == (SolverType::Newton as i32) && !efm_all_simple(model);
        data.efm_active = if gen_csr {
            EFM_ACTIVE_GENERAL
        } else {
            EFM_ACTIVE
        };
        let want_krot = gen_csr || flex_interp_assemblable(model);
        efm_alloc(&mut data.arena, &mut data.efm_K_rownnz, nv);
        efm_alloc(&mut data.arena, &mut data.efm_K_rowadr, nv);

        let mut assemble_any = flex_stiff_any(model, want_krot) || flex_passive_contact_any(model);
        if gen_csr && !assemble_any {
            assemble_any = (0..nflex).any(|f| {
                flex_stiff_active_gen(model, f, true, true, true) || flex_interp_processed(model, f)
            });
        }
        if assemble_any {
            let mut k_rownnz = core::mem::take(&mut data.efm_K_rownnz);
            let mut k_rowadr = core::mem::take(&mut data.efm_K_rowadr);
            let mut k_colind = core::mem::take(&mut data.efm_K_colind);
            let mut k_val = core::mem::take(&mut data.efm_K_val);
            let krot_vec = if want_krot {
                core::mem::take(&mut data.flexelem_krot)
            } else {
                Vec::new()
            };
            let n_k = flex_stiff_assemble_gen_arena(
                model,
                data,
                &mut k_rownnz,
                &mut k_rowadr,
                &mut k_colind,
                &mut k_val,
                s1,
                s2,
                true,
                true,
                want_krot.then_some(krot_vec.as_slice()),
                gen_csr,
            )
            .expect("arena overflow in implicit effective metric");
            if want_krot {
                data.flexelem_krot = krot_vec;
            }
            data.efm_K_rownnz = k_rownnz;
            data.efm_K_rowadr = k_rowadr;
            data.efm_K_colind = k_colind;
            data.efm_K_val = k_val;
            data.nefmK = to_i32(n_k);
        }

        if passive {
            eff_contact_build(model, data, h, &mut sc.contact_build);
        }
        if data.nefmK > 0 {
            if flg_factor {
                eff_blocks(model, data, &mut sc.prec);
            }
        } else {
            data.efm_K_rownnz[..nv].fill(0);
            data.efm_K_rowadr[..nv].fill(0);
        }

        if data.nisland > 0
            && data.nefc > 0
            && nflex > 0
            && !model_enabled(model, EnableFlags::IPC)
            && !eff_chol_reserved(data)
            && !eff_cg_monolithic(model, data, model.opt.solver)
        {
            eff_island_build(model, data, &mut sc.island_build);
        }

        if flg_factor
            && !gen_csr
            && data.nefmL == 0
            && data.nefmK > 0
            && !model_enabled(model, EnableFlags::IPC)
            && !eff_matrix_free(model, data)
            && data
                .arena
                .alloc_arena(size_of::<Real>() * EFF_HDR, align_of::<Real>())
                .is_ok()
        {
            data.efm_L.clear();
            data.efm_L.push(EFF_NOMF_TAG);
            data.nefmL = to_i32(EFF_HDR);
        }

        let chol_covers_all = data.nefc == 0
            && data.nefmT == 0
            && data.nefmA == 0
            && (eff_chol_reserved(data) || eff_chol_can_reserve(model, data))
            && eff_chol_covers_metric(model, data);
        if flg_factor
            && data.nefmcon > 0
            && !model_enabled(model, EnableFlags::IPC)
            && !chol_covers_all
        {
            eff_con_k_reserve(model, data, &mut sc.con_k_res);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::factor_m;
    use mujoco_types::{Integrator, MjModelSizes};

    fn real_tol() -> Real {
        #[cfg(feature = "single-precision")]
        {
            1e-4
        }
        #[cfg(not(feature = "single-precision"))]
        {
            1e-11
        }
    }

    #[test]
    #[allow(clippy::cast_possible_wrap)]
    fn packed_i32_roundtrip_exact_slot_counts_and_nan_patterns() {
        #[cfg(not(feature = "single-precision"))]
        {
            assert_eq!(packed_num_slots(1), 1);
            assert_eq!(packed_num_slots(2), 1);
            assert_eq!(packed_num_slots(3), 2);
            assert_eq!(packed_num_slots(6), 3);
        }
        #[cfg(feature = "single-precision")]
        {
            assert_eq!(packed_num_slots(1), 1);
            assert_eq!(packed_num_slots(2), 2);
            assert_eq!(packed_num_slots(3), 3);
            assert_eq!(packed_num_slots(6), 6);
        }

        let patterns: [i32; 9] = [
            0,
            1,
            -1,
            i32::MIN,
            i32::MAX,
            EFF_CHOL_MF_BIT,
            EFF_ISLAND_NOCHOL_BIT,
            0x7FF8_0001_u32 as i32,
            0xFFF0_1234_u32 as i32,
        ];
        let mut buf = vec![0.0 as Real; EFF_HDR + packed_num_slots(patterns.len())];
        buf[0] = EFF_CONK_PENDING;
        packed_write_slice(&mut buf, 0, &patterns);

        assert_eq!(buf[0].to_bits(), EFF_CONK_PENDING.to_bits());
        for (i, &expected) in patterns.iter().enumerate() {
            assert_eq!(packed_read_i32(&buf, i), expected, "mismatch at index {i}");
        }

        // Overwrite odd and even positions individually to exercise partial word updates in f64.
        packed_write_i32(&mut buf, 1, -42);
        packed_write_i32(&mut buf, 2, 123_456_789);
        assert_eq!(packed_read_i32(&buf, 0), patterns[0]);
        assert_eq!(packed_read_i32(&buf, 1), -42);
        assert_eq!(packed_read_i32(&buf, 2), 123_456_789);
        assert_eq!(packed_read_i32(&buf, 3), patterns[3]);
    }

    #[test]
    fn private_min_degree_and_reverse_cholesky_kernels() {
        // 4-vertex path graph: 0 - 1 - 2 - 3.
        let nb = 4_usize;
        let mut adj = vec![0_u64; nb];
        let edges = [(0_usize, 1_usize), (1, 2), (2, 3)];
        for &(u, v) in &edges {
            adj[u] |= 1_u64 << v;
            adj[v] |= 1_u64 << u;
        }
        let mut perm = [0_i32; 4];
        let mut scratch = vec![0_i32; 5 * nb + 1];
        let mut nz_bits = [0_u64; 1];
        min_degree(&mut perm, &mut adj, nb, &mut scratch, &mut nz_bits);

        let mut seen = [false; 4];
        for &p in &perm {
            let pu = usize::try_from(p).expect("non-negative permutation entry");
            assert!(pu < nb);
            assert!(!seen[pu]);
            seen[pu] = true;
        }

        // Tridiagonal SPD 4x4 matrix H: diag = 4, off-diag = -1.
        // Lower-triangular H (for numeric) and upper-triangular HT (for symbolic).
        let h_rownnz = [1_i32, 2, 2, 2];
        let h_rowadr = [0_i32, 1, 3, 5];
        let h_colind = [0_i32, 0, 1, 1, 2, 2, 3];
        let h_val: [Real; 7] = [4.0, -1.0, 4.0, -1.0, 4.0, -1.0, 4.0];

        let mut ht_rownnz = [0_i32; 4];
        let mut ht_rowadr = [0_i32; 4];
        let mut ht_colind = [0_i32; 7];
        transpose_sparse(
            None,
            &[],
            4,
            4,
            Some(&mut ht_rownnz),
            &mut ht_rowadr,
            &mut ht_colind,
            None,
            &h_rownnz,
            &h_rowadr,
            &h_colind,
            None,
        );

        let mut arena = Arena::new(1 << 16);
        let mut sym_scratch = Vec::new();
        let mut l_rownnz = [0_i32; 4];
        let mut l_rowadr = [0_i32; 4];
        let mut lt_rownnz = [0_i32; 4];
        let mut lt_rowadr = [0_i32; 4];
        let n_l = chol_factor_symbolic(
            None,
            &mut l_rownnz,
            &mut l_rowadr,
            None,
            &mut lt_rownnz,
            &mut lt_rowadr,
            None,
            None,
            &ht_rownnz,
            &ht_rowadr,
            &ht_colind,
            4,
            &mut arena,
            &mut sym_scratch,
        );
        assert_eq!(n_l, 7);

        let mut l_colind = vec![0_i32; n_l];
        let mut lt_colind = vec![0_i32; n_l];
        let mut lt_map = vec![0_i32; n_l];
        let mut l_super = [0_i32; 4];
        let _ = chol_factor_symbolic(
            Some(&mut l_colind),
            &mut l_rownnz,
            &mut l_rowadr,
            Some(&mut lt_colind),
            &mut lt_rownnz,
            &mut lt_rowadr,
            Some(&mut lt_map),
            Some(&mut l_super),
            &ht_rownnz,
            &ht_rowadr,
            &ht_colind,
            4,
            &mut arena,
            &mut sym_scratch,
        );

        let mut l_val = vec![0.0 as Real; n_l];
        let mut num_scratch = [0_i32; 4];
        let rank = chol_factor_numeric(
            &mut l_val,
            4,
            MJ_MINVAL,
            &l_rownnz,
            &l_rowadr,
            &l_colind,
            &lt_rownnz,
            &lt_rowadr,
            &lt_colind,
            &lt_map,
            &l_super,
            &h_val,
            &h_rownnz,
            &h_rowadr,
            &h_colind,
            &mut num_scratch,
        );
        assert_eq!(rank, 4);

        let rhs: [Real; 4] = [3.0, 2.0, 2.0, 3.0];
        let mut sol = [0.0 as Real; 4];
        chol_solve_sparse(&mut sol, &l_val, &rhs, 4, &l_rownnz, &l_rowadr, &l_colind);
        for &s in &sol {
            assert!((s - 1.0).abs() < real_tol(), "expected 1.0, got {s}");
        }
    }

    fn make_two_slider_model() -> (MjModel, MjData) {
        let sizes = MjModelSizes {
            nq: 2,
            nv: 2,
            nbody: 3,
            njnt: 2,
            ntree: 2,
            nM: 2,
            nC: 2,
            nD: 2,
            nB: 4,
            narena: 1 << 18,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("valid 2-slider model");
        model.opt.timestep = f64_to_real(0.02);
        model.opt.integrator = Integrator::Discrete as i32;
        model.opt.solver = SolverType::Newton as i32;
        model.opt.iterations = 50;

        model.body_weldid = vec![0, 1, 2];
        model.body_parentid = vec![0, 0, 0];
        model.body_rootid = vec![0, 1, 2];
        model.body_treeid = vec![-1, 0, 1];
        model.body_jntadr = vec![-1, 0, 1];
        model.body_jntnum = vec![0, 1, 1];
        model.body_dofadr = vec![-1, 0, 1];
        model.body_dofnum = vec![0, 1, 1];
        model.body_simple = vec![2, 2, 2];
        model.body_mass = vec![0.0, 2.0, 5.0];

        model.tree_bodyadr = vec![1, 2];
        model.tree_bodynum = vec![1, 1];
        model.tree_dofadr = vec![0, 1];
        model.tree_dofnum = vec![1, 1];

        model.jnt_type = vec![JointType::Slide as i32, JointType::Slide as i32];
        model.jnt_qposadr = vec![0, 1];
        model.jnt_dofadr = vec![0, 1];
        model.jnt_bodyid = vec![1, 2];
        model.jnt_actuatorid = vec![-1, -1];
        model.jnt_plasticadr = vec![-1, -1];
        model.jnt_stiffness = vec![100.0, 250.0];

        model.dof_bodyid = vec![1, 2];
        model.dof_jntid = vec![0, 1];
        model.dof_parentid = vec![-1, -1];
        model.dof_treeid = vec![0, 1];
        model.dof_Madr = vec![0, 1];
        model.dof_damping = vec![4.0, 10.0];
        model.dof_M0 = vec![2.0, 5.0];

        model.M_rownnz = vec![1, 1];
        model.M_rowadr = vec![0, 1];
        model.M_colind = vec![0, 1];
        model.mapD2M = vec![0, 1];

        let mut data = MjData::try_new(&model).expect("valid MjData");
        data.M = vec![2.0, 5.0];
        data.nv_awake = 2;
        data.ntree_awake = 2;
        data.tree_awake = vec![1, 1];
        data.dof_awake_ind = vec![0, 1];
        factor_m(&model, &mut data);
        (model, data)
    }

    #[test]
    fn inactive_and_diagonal_joint_spring_damper_metric_lifecycle() {
        let (model, mut data) = make_two_slider_model();
        let rhs: [Real; 2] = [6.0, 15.0];
        let mut x = [0.0 as Real; 2];

        // Inactive metric solves M * x = b directly.
        eff_build(&model, &mut data, false, true);
        assert_eq!(data.efm_active, 0);
        eff_solve(&model, &mut data, &mut x, &rhs);
        assert!((x[0] - 3.0).abs() < real_tol());
        assert!((x[1] - 3.0).abs() < real_tol());

        // Active discrete metric with spring + damper diagonals.
        data.qpos = vec![0.1, -0.2];
        data.qvel = vec![1.5, -0.5];
        eff_build(&model, &mut data, true, true);
        eff_shift(&model, &mut data);
        eff_actuation(&model, &mut data, true);

        let h = model.opt.timestep;
        let exp_diag0 = h * 4.0 + h * h * 100.0;
        let exp_diag1 = h * 10.0 + h * h * 250.0;
        assert!((data.efm_diag[0] - exp_diag0).abs() < real_tol());
        assert!((data.efm_diag[1] - exp_diag1).abs() < real_tol());
        assert!((data.efm_c[0] - (-h * 100.0 * 1.5)).abs() < real_tol());
        assert!((data.efm_c[1] - (-h * 250.0 * -0.5)).abs() < real_tol());

        let mut prod = [0.0 as Real; 2];
        let v: [Real; 2] = [2.0, -3.0];
        eff_mul_add(&model, &mut data, &mut prod, &v, true);
        assert!((prod[0] - exp_diag0 * v[0]).abs() < real_tol());
        assert!((prod[1] - exp_diag1 * v[1]).abs() < real_tol());

        eff_solve(&model, &mut data, &mut x, &rhs);
        assert!((x[0] - rhs[0] / (2.0 + exp_diag0)).abs() < real_tol());
        assert!((x[1] - rhs[1] / (5.0 + exp_diag1)).abs() < real_tol());

        let mut nr1 = 99_usize;
        let mut n_r = 99_usize;
        let mut flg_con_k = true;
        let cap = eff_lower_cap(
            &model,
            &mut data,
            -1,
            true,
            &mut nr1,
            &mut n_r,
            &mut flg_con_k,
        );
        assert_eq!(cap, 2);
        assert_eq!(nr1, 0);
        assert_eq!(n_r, 0);
        assert!(!flg_con_k);

        let mut s_rownnz = [0_i32; 2];
        let mut s_rowadr = [0_i32; 2];
        let mut s_colind = [0_i32; 2];
        let mut s_val = [0.0 as Real; 2];
        let nnz = eff_lower(
            &model,
            &mut data,
            -1,
            true,
            nr1,
            n_r,
            flg_con_k,
            &mut s_rownnz,
            &mut s_rowadr,
            &mut s_colind,
            &mut s_val,
        );
        assert_eq!(nnz, 2);
        assert!((s_val[0] - (2.0 + exp_diag0)).abs() < real_tol());
        assert!((s_val[1] - (5.0 + exp_diag1)).abs() < real_tol());
    }

    #[test]
    fn aggregated_passive_contact_csr_and_stack_reservation() {
        let sizes = MjModelSizes {
            nq: 3,
            nv: 3,
            nbody: 4,
            njnt: 3,
            ntree: 3,
            nM: 3,
            nC: 3,
            nD: 3,
            nB: 6,
            narena: 1 << 18,
            ..MjModelSizes::default()
        };
        let model = MjModel::make_from_sizes(&sizes).expect("valid 3-DoF model");
        let mut data = MjData::try_new(&model).expect("valid MjData");
        data.nefc = 1;

        // Two bundles sharing support [0, 2] plus one bundle on [1, 2] so ck.nnz (5) < nR_con (6).
        // Row layout: [nnz, conid, colind...] / [scale, force, val...].
        let ind = vec![
            2, 0, 0, 2, // bundle 0 normal (con 0)
            2, !0, 0, 2, // bundle 0 tangent (con ~0)
            2, 1, 0, 2, // bundle 1 normal (con 1, same support [0, 2])
            2, 2, 1, 2, // bundle 2 normal (con 2, support [1, 2])
        ];
        let val: Vec<Real> = vec![
            2.0, 1.0, 1.0, -1.0, // scale = 2.0, r = [1, -1]
            0.5, -0.2, 0.5, 0.5, // scale = 0.5, r = [0.5, 0.5]
            3.0, 1.5, -1.0, 2.0, // scale = 3.0, r = [-1, 2]
            4.0, 2.0, 1.0, -0.5, // scale = 4.0, r = [1, -0.5]
        ];
        data.nefmcon = to_i32(ind.len());
        data.efm_con_ind = ind;
        data.efm_con_val = val;

        // Stack-backed reservation must leave `parena` untouched while accounting on `pstack`.
        let mark = stack_mark(&mut data.arena);
        let parena_before = data.arena.parena();
        let pstack_before = data.arena.pstack();
        eff_con_k_reserve_stack(&model, &mut data);
        assert_eq!(data.arena.parena(), parena_before);
        assert!(data.arena.pstack() > pstack_before);
        assert!(eff_con_k_reserved(&data));

        eff_ensure_con_k(&mut data);
        let v: [Real; 3] = [1.2, -0.7, 0.4];
        let mut res_csr = [0.0 as Real; 3];
        let mut b_tri = Vec::new();
        assert!(eff_con_k_mul_add(
            &mut data,
            &mut res_csr,
            &v,
            None,
            &mut b_tri
        ));

        // Compare against raw rank-1 outer-product sum.
        let mut expected = [0.0 as Real; 3];
        let mut adr = 0_usize;
        let nefmcon = idx(data.nefmcon);
        while adr < nefmcon {
            let nnz = idx(data.efm_con_ind[adr]);
            let s = data.efm_con_val[adr];
            let ci = &data.efm_con_ind[adr + 2..adr + 2 + nnz];
            let rv = &data.efm_con_val[adr + 2..adr + 2 + nnz];
            let mut d = 0.0;
            for j in 0..nnz {
                d += rv[j] * v[idx(ci[j])];
            }
            d *= s;
            for j in 0..nnz {
                expected[idx(ci[j])] += d * rv[j];
            }
            adr += 2 + nnz;
        }
        for i in 0..3 {
            assert!(
                (res_csr[i] - expected[i]).abs() < real_tol(),
                "DoF {i}: got {}, expected {}",
                res_csr[i],
                expected[i]
            );
        }
        stack_free(&mut data.arena, mark);
    }

    #[test]
    fn blocked_3x3_sparse_cholesky_and_folded_preconditioner() {
        // Two 3-slider flex vertices (`nb = 2`, `nv = 6`) connected by one flex edge.
        let sizes = MjModelSizes {
            nq: 6,
            nv: 6,
            nbody: 3,
            njnt: 6,
            ntree: 2,
            nM: 6,
            nC: 6,
            nD: 6,
            nB: 12,
            nflex: 1,
            nflexvert: 2,
            nflexedge: 1,
            nefmCvert: 2,
            narena: 1 << 19,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("valid 2-vertex flex model");
        model.opt.timestep = f64_to_real(0.01);
        model.opt.integrator = Integrator::Discrete as i32;
        model.opt.solver = SolverType::Cg as i32;
        model.opt.iterations = 50;
        model.opt.tolerance = f64_to_real(1e-10);

        model.body_weldid = vec![0, 1, 2];
        model.body_parentid = vec![0, 0, 0];
        model.body_rootid = vec![0, 1, 2];
        model.body_treeid = vec![-1, 0, 1];
        model.body_jntadr = vec![-1, 0, 3];
        model.body_jntnum = vec![0, 3, 3];
        model.body_dofadr = vec![-1, 0, 3];
        model.body_dofnum = vec![0, 3, 3];
        model.body_simple = vec![2, 2, 2];
        model.body_mass = vec![0.0, 1.5, 2.5];

        model.tree_bodyadr = vec![1, 2];
        model.tree_bodynum = vec![1, 1];
        model.tree_dofadr = vec![0, 3];
        model.tree_dofnum = vec![3, 3];

        for j in 0..6 {
            model.jnt_type[j] = JointType::Slide as i32;
            model.jnt_qposadr[j] = to_i32(j);
            model.jnt_dofadr[j] = to_i32(j);
            model.jnt_bodyid[j] = if j < 3 { 1 } else { 2 };
            model.jnt_actuatorid[j] = -1;
            model.jnt_plasticadr[j] = -1;
            model.jnt_axis[3 * j + (j % 3)] = 1.0;

            model.dof_bodyid[j] = if j < 3 { 1 } else { 2 };
            model.dof_jntid[j] = to_i32(j);
            model.dof_parentid[j] = -1;
            model.dof_treeid[j] = i32::from(j >= 3);
            model.dof_Madr[j] = to_i32(j);
            model.dof_M0[j] = if j < 3 { 1.5 } else { 2.5 };
            model.M_rownnz[j] = 1;
            model.M_rowadr[j] = to_i32(j);
            model.M_colind[j] = to_i32(j);
            model.mapD2M[j] = to_i32(j);
        }

        model.flex_dim = vec![2];
        model.flex_interp = vec![0];
        model.flex_vertadr = vec![0];
        model.flex_vertnum = vec![2];
        model.flex_edgeadr = vec![0];
        model.flex_edgenum = vec![1];
        model.flex_stiffnessadr = vec![-1];
        model.flex_bendingadr = vec![-1];
        model.flex_plasticadr = vec![-1];
        model.flex_passive = vec![1];
        model.flex_vertbodyid = vec![1, 2];
        model.flex_edge = vec![0, 1];
        model.flex_edgeflap = vec![-1, -1];
        model.efmC_perm = vec![0, 3];

        let mut data = MjData::try_new(&model).expect("valid MjData");
        data.M = vec![1.5, 1.5, 1.5, 2.5, 2.5, 2.5];
        data.nv_awake = 6;
        data.ntree_awake = 2;
        data.tree_awake = vec![1, 1];
        data.dof_awake_ind = vec![0, 1, 2, 3, 4, 5];
        factor_m(&model, &mut data);

        // Populate 3x3-blocked symmetric spring stiffness K = [2I, -I; -I, 2I] * 10.0.
        data.efm_active = EFM_ACTIVE;
        data.efm_K_rownnz = vec![6; 6];
        data.efm_K_rowadr = vec![0, 6, 12, 18, 24, 30];
        data.efm_K_colind = (0..6).flat_map(|_| [0_i32, 1, 2, 3, 4, 5]).collect();
        data.efm_K_val = vec![
            20.0, 0.0, 0.0, -10.0, 0.0, 0.0, // row 0
            0.0, 20.0, 0.0, 0.0, -10.0, 0.0, // row 1
            0.0, 0.0, 20.0, 0.0, 0.0, -10.0, // row 2
            -10.0, 0.0, 0.0, 20.0, 0.0, 0.0, // row 3
            0.0, -10.0, 0.0, 0.0, 20.0, 0.0, // row 4
            0.0, 0.0, -10.0, 0.0, 0.0, 20.0, // row 5
        ];
        data.nefmK = 36;
        let mut prec_sc = PrecScratch::default();
        eff_blocks(&model, &mut data, &mut prec_sc);
        eff_actuation(&model, &mut data, true);
        assert_eq!(data.nefmdof, 2);
        assert!(eff_cg_monolithic(&model, &data, SolverType::Cg as i32));

        let b: [Real; 6] = [4.0, -2.0, 6.0, 1.0, 5.0, -3.0];
        let mut x = [0.0 as Real; 6];
        eff_prec(&model, &mut data, &mut x, &b);
        assert!(eff_chol_reserved(&data));
        assert_eq!(data.efm_L[0].to_bits(), (1.0 as Real).to_bits());

        // Verify (M + K) * x == b (the 3x3 sparse Cholesky factor is exact on this 2-vertex system).
        let mut ax = [0.0 as Real; 6];
        mul_sym_vec_sparse(
            &mut ax,
            &data.M,
            &x,
            6,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
        );
        eff_mul_add(&model, &mut data, &mut ax, &x, true);
        for i in 0..6 {
            assert!(
                (ax[i] - b[i]).abs() < real_tol(),
                "Cholesky residual at {i}: got {}, expected {}",
                ax[i],
                b[i]
            );
        }

        // Verify folded CG preconditioner (`eff_fold_diag_size`, `eff_prec_fold`, `eff_prec_blocks`).
        let nfold = eff_fold_diag_size(&model, &data, -1);
        assert_eq!(nfold, 7);
        let mut l_fold = vec![0.0 as Real; nfold];
        let efc_d = [5.0 as Real];
        let j_val = [1.0 as Real, -1.0];
        let j_rownnz = [2_i32];
        let j_rowadr = [0_i32];
        let j_colind = [0_i32, 3];
        assert!(eff_prec_fold(
            &model,
            &mut data,
            &mut l_fold,
            nfold,
            -1,
            1,
            &efc_d,
            true,
            &j_val,
            &j_rownnz,
            &j_rowadr,
            &j_colind,
        ));
        let mut x_fold = [0.0 as Real; 6];
        eff_prec_blocks(&model, &mut data, &mut x_fold, &b, &l_fold);
        // DoF 0 total diagonal = M(1.5) + K_diag(20.0) + J'DJ(5.0) = 26.5.
        assert!((x_fold[0] - b[0] / 26.5).abs() < real_tol());
        // DoF 1 total diagonal = M(1.5) + K_diag(20.0) = 21.5.
        assert!((x_fold[1] - b[1] / 21.5).abs() < real_tol());
    }
}

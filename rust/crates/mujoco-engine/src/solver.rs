// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Constraint solvers: dual Projected Gauss-Seidel (`PGS`), dual post-solve `NoSlip`, primal
//! nonlinear Conjugate Gradient (`CG` with Hager-Zhang direction updates), and primal `Newton`
//! (exact dense / reverse-Cholesky sparse `Hessian` with rank-1 `Cholesky` active-set updates,
//! elliptic cone folding, supernode minimum-degree `DoF` reordering, discrete effective-metric
//! `Mtilde` integration, and proximal `NoSlip` outer iterations).
//!
//! Full safe-Rust port of `src/engine/engine_solver.h` and `src/engine/engine_solver.c` for
//! MuJoCo `4.1.1`, preserving C's IEEE-754 arithmetic evaluation order and 4-lane `SIMD`
//! reductions (`(s0 + s2) + (s1 + s3)` and sequential `(((acc + l0) + l1) + l2) + l3`) without
//! fused multiply-add contraction.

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

use core::cell::RefCell;
use core::cmp::Ordering;
use core::mem::{align_of, size_of};

use mujoco_types::{
    Arena, ConeType, ConstraintState, ConstraintType, EnableFlags, MJ_MINVAL, MJ_NISLAND,
    MJ_NSOLVER, MjContact, MjData, MjModel, MjSolverStat, Real, WarningType, i32_to_real,
    usize_to_real,
};

use crate::core_util::{eff_use_qh, is_sparse, model_enabled, mul_jac_t_vec, warning};
use crate::math::{
    add, add_to, add_to_scl, copy, dot, dot3, mju_clip, mju_max, mju_min, mul_mat_t_vec,
    mul_mat_vec, mul_mat_vec3, mul_vec_mat_vec, norm, norm3, scl, scl_in_place, sqr_mat_td_impl,
    sub, sub_from, zero,
};
use crate::scratch::{SLOT_SOLVER, reuse_fill, reuse_slice, reuse_zero, with_slot};
use crate::solve::{
    chol_factor, chol_solve, chol_solve_sparse, chol_solve_sparse_in_place, chol_update,
    chol_update_sparse, qcqp, qcqp2, qcqp3, solve_ld,
};
use crate::sparse::{
    add_to_mat_sparse, add_to_sym_sparse, dot_sparse, dot_sparse_x3, mul_mat_vec_sparse,
    mul_sym_vec_sparse, sort_sparse_row, transpose_sparse,
};

// ------------------------------ Basic index & scalar conversions ------------------------------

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
fn mjsize_usize(n: i64) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

/// Exact IEEE-754 equivalent to `!(val >= min)` (`true` when `val < min` or either operand is `NaN`).
#[inline]
fn below_or_nan(val: Real, min: Real) -> bool {
    !matches!(
        val.partial_cmp(&min),
        Some(Ordering::Greater | Ordering::Equal)
    )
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
fn v4_store3(dst: &mut [Real], v: V4) {
    dst[0] = v[0];
    dst[1] = v[1];
    dst[2] = v[2];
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

/// Pairwise reduction `(v[0] + v[2]) + (v[1] + v[3])` matching `v4_sum` in `engine_simd.h`.
#[inline]
fn v4_sum(v: V4) -> Real {
    (v[0] + v[2]) + (v[1] + v[3])
}

/// Sequential reduction `(((acc + v[0]) + v[1]) + v[2]) + v[3]` matching `v4_addseq` in `engine_simd.h`.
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

#[inline]
const fn v4_xor(a: Mask4, b: Mask4) -> Mask4 {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
}

#[inline]
const fn v4_not(a: Mask4) -> Mask4 {
    [!a[0], !a[1], !a[2], !a[3]]
}

/// Mask operation `(!a) & b` matching `v4_andnot(a, b)` in `engine_simd.h`.
#[inline]
const fn v4_andnot(a: Mask4, b: Mask4) -> Mask4 {
    [!a[0] && b[0], !a[1] && b[1], !a[2] && b[2], !a[3] && b[3]]
}

#[inline]
const fn v4_any(m: Mask4) -> bool {
    m[0] || m[1] || m[2] || m[3]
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

// ------------------------------ Stack byte accounting helpers ------------------------------

/// Worst-case downward stack bytes for an allocation of `bytes` with `alignment` (`mj_stackBytes`).
#[inline]
const fn stack_bytes(bytes: usize, alignment: usize) -> usize {
    if bytes == 0 { 0 } else { bytes + alignment - 1 }
}

/// Worst-case stack frame header bytes (`mj_stackFrameBytes`).
#[inline]
const fn stack_frame_bytes() -> usize {
    stack_bytes(2 * size_of::<usize>(), align_of::<usize>())
}

/// Reserve `count * size_of::<T>()` bytes on an `Arena`'s downward stack when `count > 0`,
/// updating `pstack`, `maxuse_stack`, and `maxuse_arena` identically to `mjSTACKALLOC`.
#[inline]
fn record_stack_alloc_arena<T>(arena: &mut Arena, count: usize) {
    if count > 0
        && let Some(bytes) = count.checked_mul(size_of::<T>())
    {
        let _ = arena.alloc_stack(bytes, align_of::<T>());
    }
}

/// Reserve `count * size_of::<T>()` bytes on `data.arena`'s downward stack when `count > 0`,
/// updating `pstack`, `maxuse_stack`, and `maxuse_arena` identically to `mjSTACKALLOC`.
#[inline]
fn record_stack_alloc<T>(data: &mut MjData, count: usize) {
    record_stack_alloc_arena::<T>(&mut data.arena, count);
}

// ------------------------------ Private BLAS, sparse & Cholesky helpers ------------------------------

/// 3-row dense dot product (`mju_dotX3`) matching `engine_util_blas.h` reduction order.
#[inline]
fn dot_x3(vec10: &[Real], vec11: &[Real], vec12: &[Real], vec2: &[Real], n: usize) -> [Real; 3] {
    let mut i = 0_usize;
    let mut r0: Real = 0.0;
    let mut r1: Real = 0.0;
    let mut r2: Real = 0.0;

    if n >= 4 {
        let mut v = v4_load(vec2);
        let mut s0 = v4_mul(v4_load(vec10), v);
        let mut s1 = v4_mul(v4_load(vec11), v);
        let mut s2 = v4_mul(v4_load(vec12), v);
        i = 4;
        while i + 4 <= n {
            v = v4_load(&vec2[i..]);
            s0 = v4_add(s0, v4_mul(v4_load(&vec10[i..]), v));
            s1 = v4_add(s1, v4_mul(v4_load(&vec11[i..]), v));
            s2 = v4_add(s2, v4_mul(v4_load(&vec12[i..]), v));
            i += 4;
        }
        r0 = v4_sum(s0);
        r1 = v4_sum(s1);
        r2 = v4_sum(s2);
    }

    match n - i {
        3 => {
            let (v0, v1, v2) = (vec2[i], vec2[i + 1], vec2[i + 2]);
            r0 += (vec10[i] * v0 + vec10[i + 1] * v1) + vec10[i + 2] * v2;
            r1 += (vec11[i] * v0 + vec11[i + 1] * v1) + vec11[i + 2] * v2;
            r2 += (vec12[i] * v0 + vec12[i + 1] * v1) + vec12[i + 2] * v2;
        }
        2 => {
            let (v0, v1) = (vec2[i], vec2[i + 1]);
            r0 += vec10[i] * v0 + vec10[i + 1] * v1;
            r1 += vec11[i] * v0 + vec11[i + 1] * v1;
            r2 += vec12[i] * v0 + vec12[i + 1] * v1;
        }
        1 => {
            let v0 = vec2[i];
            r0 += vec10[i] * v0;
            r1 += vec11[i] * v0;
            r2 += vec12[i] * v0;
        }
        _ => {}
    }

    [r0, r1, r2]
}

/// Gather `n` `Real` entries from `vec` via `ind` (or copy sequentially when `ind` is `None`; `mju_gather`).
#[inline]
fn gather_real(res: &mut [Real], vec: &[Real], ind: Option<&[i32]>, n: usize) {
    if let Some(ind) = ind {
        for c in 0..n {
            res[c] = vec[idx(ind[c])];
        }
    } else if n > 0 {
        res[..n].copy_from_slice(&vec[..n]);
    }
}

/// Extract an `nr x nc_res` submatrix of row-major `mat` (`nc_mat` columns) using row/column maps (`mju_block`).
fn extract_dense_subblock(
    res: &mut [Real],
    mat: &[Real],
    nc_mat: usize,
    nc_res: usize,
    nr: usize,
    perm_r: &[i32],
    perm_c: &[i32],
) {
    for r in 0..nr {
        let res_r = &mut res[r * nc_res..(r + 1) * nc_res];
        let src_row = idx(perm_r[r]) * nc_mat;
        let mat_r = &mat[src_row..src_row + nc_mat];
        gather_real(res_r, mat_r, Some(perm_c), nc_res);
    }
}

/// Permute a lower-triangular + diagonal CSR matrix into sorted lower-triangular + diagonal CSR (`mju_permuteLowerCSR`).
fn permute_lower_csr(
    nv: usize,
    perm: &[i32],
    dst_rownnz: &mut [i32],
    dst_rowadr: &mut [i32],
    dst_colind: &mut [i32],
    dst_val: &mut [Real],
    src_rownnz: &[i32],
    src_rowadr: &[i32],
    src_colind: &[i32],
    src_val: &[Real],
) {
    dst_rownnz[..nv].fill(0);
    for r in 0..nv {
        let pr = idx(perm[r]);
        let start = idx(src_rowadr[r]);
        let end = start + idx(src_rownnz[r]);
        for j in start..end {
            let pc = idx(perm[idx(src_colind[j])]);
            let row = pr.max(pc);
            dst_rownnz[row] += 1;
        }
    }
    let mut adr = 0_i32;
    for r in 0..nv {
        dst_rowadr[r] = adr;
        adr += dst_rownnz[r];
        dst_rownnz[r] = 0;
    }
    for r in 0..nv {
        let pr = idx(perm[r]);
        let start = idx(src_rowadr[r]);
        let end = start + idx(src_rownnz[r]);
        for j in start..end {
            let pc = idx(perm[idx(src_colind[j])]);
            let (row, col) = if pr >= pc { (pr, pc) } else { (pc, pr) };
            let w = idx(dst_rowadr[row] + dst_rownnz[row]);
            dst_rownnz[row] += 1;
            dst_colind[w] = to_i32(col);
            dst_val[w] = src_val[j];
        }
    }
    for r in 0..nv {
        let nnz = idx(dst_rownnz[r]);
        let start = idx(dst_rowadr[r]);
        sort_sparse_row(
            nnz,
            &mut dst_colind[start..start + nnz],
            &mut dst_val[start..start + nnz],
        );
    }
}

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

/// Degree-bucketed greedy minimum-degree ordering on undirected bitset graph `adj` (`mju_minDegree`).
fn min_degree(
    bperm: &mut [i32],
    adj: &mut [u64],
    nb: usize,
    bsz: Option<&[i32]>,
    n_l_out: &mut usize,
    flops_out: &mut usize,
    max_flops: usize,
    deg_scratch: &mut [i32],
    nz_bits: &mut [u64],
) -> bool {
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
        for w in 0..words {
            dg += ak[w].count_ones() as usize;
        }
        bucket_insert(k, dg, deg, head, prev, next, &mut mindeg);
    }

    let mut n_l = 0_usize;
    let mut flops = 0_usize;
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
        let mut w_off = 0_usize;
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
                    if let Some(bsz) = bsz {
                        w_off += idx(bsz[u]);
                    }
                }
            }
        }
        if let Some(bsz) = bsz {
            let sv = idx(bsz[v]);
            for a in 1..=sv {
                let lnnz = w_off + a;
                n_l += lnnz;
                flops += lnnz * lnnz;
            }
            if max_flops != 0 && 5 * flops >= 4 * max_flops {
                *n_l_out = n_l;
                *flops_out = flops;
                return false;
            }
        }

        bperm[v] = to_i32(nb - 1 - step);

        let vw = v >> 6;
        let vmask = !(1_u64 << (v & 63));
        for idx_nbr in 0..nnbr {
            let u = idx(nbr[idx_nbr]);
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
                let mut add_bits = nz_bits[i] & !au[w];
                if w == uw {
                    add_bits &= !ubit;
                }
                if add_bits != 0 {
                    au[w] |= add_bits;
                    dg += add_bits.count_ones() as usize;
                }
            }

            bucket_insert(u, dg, deg, head, prev, next, &mut mindeg);
        }
    }

    *n_l_out = n_l;
    *flops_out = flops;
    true
}

const MJ_MAX_SUPER: usize = 8;

/// Reusable scratch buffers for sparse weighted matrix squaring (`sqr_mat_td_sparse_*`).
#[derive(Default)]
struct SqrMatScratch {
    marker: Vec<i32>,
    rowstart: Vec<usize>,
    lower_nnz: Vec<i32>,
    buffer: Vec<Real>,
    upper_pos: Vec<usize>,
}

impl SqrMatScratch {
    const fn new() -> Self {
        Self {
            marker: Vec::new(),
            rowstart: Vec::new(),
            lower_nnz: Vec::new(),
            buffer: Vec::new(),
            upper_pos: Vec::new(),
        }
    }
}

thread_local! {
    static SQR_MAT_SCRATCH: RefCell<SqrMatScratch> = const { RefCell::new(SqrMatScratch::new()) };
}

/// Column-based symbolic sparsity builder for lower-triangular `M^T * M` (`mju_sqrMatTDSparseSymbolic`).
pub(crate) fn sqr_mat_td_sparse_symbolic(
    res_rownnz: &mut [i32],
    res_rowadr: &mut [i32],
    res_colind: Option<&mut [i32]>,
    res_diagind: Option<&mut [i32]>,
    nr: usize,
    nc: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    rowsuper: Option<&[i32]>,
    rownnz_t: &[i32],
    rowadr_t: &[i32],
    colind_t: &[i32],
    rowsuper_t: Option<&[i32]>,
    arena: &mut Arena,
) -> usize {
    SQR_MAT_SCRATCH.with_borrow_mut(|sqr| {
        sqr_mat_td_sparse_symbolic_impl(
            res_rownnz,
            res_rowadr,
            res_colind,
            res_diagind,
            nr,
            nc,
            rownnz,
            rowadr,
            colind,
            rowsuper,
            rownnz_t,
            rowadr_t,
            colind_t,
            rowsuper_t,
            arena,
            sqr,
        )
    })
}

fn sqr_mat_td_sparse_symbolic_impl(
    res_rownnz: &mut [i32],
    res_rowadr: &mut [i32],
    mut res_colind: Option<&mut [i32]>,
    mut res_diagind: Option<&mut [i32]>,
    nr: usize,
    nc: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    rowsuper: Option<&[i32]>,
    rownnz_t: &[i32],
    rowadr_t: &[i32],
    colind_t: &[i32],
    rowsuper_t: Option<&[i32]>,
    arena: &mut Arena,
    sqr: &mut SqrMatScratch,
) -> usize {
    if nc == 0 || nr == 0 {
        if nc > 0 {
            res_rownnz[..nc].fill(0);
            if res_colind.is_none() {
                res_rowadr[..nc].fill(0);
            }
            if let Some(ref mut diag) = res_diagind {
                diag[..nc].fill(-1);
            }
        }
        return 0;
    }

    let mark = arena.mark_stack();
    record_stack_alloc_arena::<i32>(arena, nc);
    record_stack_alloc_arena::<i32>(arena, nr);

    let colsuper = rowsuper_t.filter(|cs| cs[..nc].iter().any(|&v| v != 0));

    reuse_zero(&mut sqr.marker, nc);
    reuse_zero(&mut sqr.rowstart, nr);
    let marker = sqr.marker.as_mut_slice();
    let rowstart = sqr.rowstart.as_mut_slice();
    res_rownnz[..nc].fill(0);

    let mut c = 0_usize;
    while c < nc {
        let nnz_c = idx(rownnz_t[c]);
        let adr_c = idx(rowadr_t[c]);
        let ind_c = &colind_t[adr_c..adr_c + nnz_c];
        let ns = colsuper.map_or(1, |cs| 1 + idx(cs[c]));

        if nnz_c == 0 {
            c += ns;
            continue;
        }

        let tag = to_i32(c + 1);

        if let Some(ref mut out_colind) = res_colind {
            if ns == 1 {
                let pos_c = idx(res_rowadr[c] + res_rownnz[c]);
                out_colind[pos_c] = to_i32(c);
                res_rownnz[c] += 1;

                if let Some(cs) = colsuper {
                    let mut i = 0_usize;
                    while i < nnz_c {
                        let r = idx(ind_c[i]);
                        let nnz_t = idx(rownnz[r]);
                        let ind_t = &colind[idx(rowadr[r])..idx(rowadr[r]) + nnz_t];
                        rowstart[r] += 1;
                        let mut k = rowstart[r];
                        while k < nnz_t {
                            let j = idx(ind_t[k]);
                            let ns_j = 1 + idx(cs[j]);
                            if marker[j] != tag {
                                marker[j] = tag;
                                for t in 0..ns_j {
                                    let row = j + t;
                                    let dst = idx(res_rowadr[row] + res_rownnz[row]);
                                    out_colind[dst] = to_i32(c);
                                    res_rownnz[row] += 1;
                                }
                            }
                            k += ns_j;
                        }
                        i += 1 + rowsuper.map_or(0, |rs| idx(rs[r]));
                    }
                } else {
                    let mut i = 0_usize;
                    while i < nnz_c {
                        let r = idx(ind_c[i]);
                        let nnz_t = idx(rownnz[r]);
                        let ind_t = &colind[idx(rowadr[r])..idx(rowadr[r]) + nnz_t];
                        rowstart[r] += 1;
                        for &j_raw in &ind_t[rowstart[r]..nnz_t] {
                            let j = idx(j_raw);
                            let is_new = i32::from(marker[j] != tag);
                            marker[j] = tag;
                            let pos = res_rownnz[j];
                            out_colind[idx(res_rowadr[j] + pos)] = to_i32(c);
                            res_rownnz[j] = pos + is_new;
                        }
                        i += 1 + rowsuper.map_or(0, |rs| idx(rs[r]));
                    }
                }
            } else {
                let cs = colsuper.unwrap_or(&[]);
                for s in 0..ns {
                    let col = c + s;
                    let adr_col = idx(res_rowadr[col] + res_rownnz[col]);
                    for k in 0..=s {
                        out_colind[adr_col + k] = to_i32(c + k);
                    }
                    res_rownnz[col] += to_i32(s + 1);
                }

                let mut i = 0_usize;
                while i < nnz_c {
                    let r = idx(ind_c[i]);
                    let nnz_t = idx(rownnz[r]);
                    let ind_t = &colind[idx(rowadr[r])..idx(rowadr[r]) + nnz_t];
                    rowstart[r] += ns;
                    let mut k = rowstart[r];
                    while k < nnz_t {
                        let j = idx(ind_t[k]);
                        let ns_j = 1 + idx(cs[j]);
                        if marker[j] != tag {
                            marker[j] = tag;
                            for t in 0..ns_j {
                                let row = j + t;
                                let adr_j = idx(res_rowadr[row] + res_rownnz[row]);
                                for s in 0..ns {
                                    out_colind[adr_j + s] = to_i32(c + s);
                                }
                                res_rownnz[row] += to_i32(ns);
                            }
                        }
                        k += ns_j;
                    }
                    i += 1 + rowsuper.map_or(0, |rs| idx(rs[r]));
                }
            }
        } else {
            let mut off_cnt = 0_i32;
            if let Some(cs) = colsuper {
                let mut i = 0_usize;
                while i < nnz_c {
                    let r = idx(ind_c[i]);
                    let nnz_t = idx(rownnz[r]);
                    let ind_t = &colind[idx(rowadr[r])..idx(rowadr[r]) + nnz_t];
                    rowstart[r] += ns;
                    let mut k = rowstart[r];
                    while k < nnz_t {
                        let j = idx(ind_t[k]);
                        let ns_j = 1 + idx(cs[j]);
                        if marker[j] != tag {
                            marker[j] = tag;
                            off_cnt += to_i32(ns_j);
                            for t in 0..ns_j {
                                res_rownnz[j + t] += to_i32(ns);
                            }
                        }
                        k += ns_j;
                    }
                    i += 1 + rowsuper.map_or(0, |rs| idx(rs[r]));
                }
            } else {
                let mut i = 0_usize;
                while i < nnz_c {
                    let r = idx(ind_c[i]);
                    let nnz_t = idx(rownnz[r]);
                    let ind_t = &colind[idx(rowadr[r])..idx(rowadr[r]) + nnz_t];
                    rowstart[r] += 1;
                    for &j_raw in &ind_t[rowstart[r]..nnz_t] {
                        let j = idx(j_raw);
                        let is_new = i32::from(marker[j] != tag);
                        marker[j] = tag;
                        off_cnt += is_new;
                        res_rownnz[j] += is_new;
                    }
                    i += 1 + rowsuper.map_or(0, |rs| idx(rs[r]));
                }
            }

            if res_diagind.is_some() {
                for s in 0..ns {
                    res_rownnz[c + s] += to_i32(ns) + off_cnt;
                }
            } else {
                for s in 0..ns {
                    res_rownnz[c + s] += to_i32(s + 1);
                }
            }
        }

        c += ns;
    }

    if res_colind.is_none() {
        res_rowadr[0] = 0;
        for r in 1..nc {
            res_rowadr[r] = res_rowadr[r - 1] + res_rownnz[r - 1];
        }
    }

    if let (Some(out_colind), Some(diagind)) = (res_colind, res_diagind) {
        record_stack_alloc_arena::<i32>(arena, nc);
        reuse_slice(&mut sqr.lower_nnz, &res_rownnz[..nc]);
        let lower_nnz = sqr.lower_nnz.as_slice();
        for r in 0..nc {
            diagind[r] = if lower_nnz[r] != 0 {
                res_rowadr[r] + lower_nnz[r] - 1
            } else {
                -1
            };
        }
        for r in 0..nc {
            let adr = idx(res_rowadr[r]);
            let off = idx(lower_nnz[r]).saturating_sub(1);
            for j in 0..off {
                let col = idx(out_colind[adr + j]);
                let dst = idx(res_rowadr[col] + res_rownnz[col]);
                out_colind[dst] = to_i32(r);
                res_rownnz[col] += 1;
            }
        }
    }

    let _ = arena.free_stack(mark);
    idx(res_rowadr[nc - 1] + res_rownnz[nc - 1])
}

#[inline]
#[allow(clippy::float_cmp)]
fn next_active_row(
    pi: &mut usize,
    colind_t_r: &[i32],
    diag: Option<&[Real]>,
    nnz_t_r: usize,
) -> Option<(usize, usize, Real)> {
    for i in *pi..nnz_t_r {
        let k = idx(colind_t_r[i]);
        let dk = diag.map_or(1.0, |d| d[k]);
        if diag.is_none() || dk != 0.0 {
            *pi = i + 1;
            return Some((i, k, dk));
        }
    }
    *pi = nnz_t_r;
    None
}

#[inline]
fn load_scale4(
    v0: Real,
    v1: Real,
    v2: Real,
    v3: Real,
    has_diag: bool,
    dk: Real,
    mask: Mask4,
) -> V4 {
    let mut sc = v4_set(v0, v1, v2, v3);
    if has_diag {
        sc = v4_mul(sc, v4_splat(dk));
    }
    v4_select(mask, sc, v4_splat(0.0))
}

#[inline]
fn load_scale8(
    p: &[&[Real]; MJ_MAX_SUPER],
    i_idx: usize,
    has_diag: bool,
    dk: Real,
    mask_hi: Mask4,
) -> (V4, V4) {
    let mut lo = v4_set(p[0][i_idx], p[1][i_idx], p[2][i_idx], p[3][i_idx]);
    let mut hi = v4_set(p[4][i_idx], p[5][i_idx], p[6][i_idx], p[7][i_idx]);
    if has_diag {
        let vdk = v4_splat(dk);
        lo = v4_mul(lo, vdk);
        hi = v4_mul(hi, vdk);
    }
    (lo, v4_select(mask_hi, hi, v4_splat(0.0)))
}

#[inline]
fn accum_off_diag4(buffer: &mut [Real], ind: &[i32], val: &[Real], sc: V4, mut j: usize, r: usize) {
    loop {
        let c = idx(ind[j]);
        if c >= r {
            break;
        }
        let buf = &mut buffer[c * MJ_MAX_SUPER..c * MJ_MAX_SUPER + 4];
        let cur = v4_load(buf);
        v4_store(buf, v4_add(cur, v4_mul(sc, v4_splat(val[j]))));
        j += 1;
    }
}

#[inline]
fn accum_off_diag8(
    buffer: &mut [Real],
    ind: &[i32],
    val: &[Real],
    sc_lo: V4,
    sc_hi: V4,
    mut j: usize,
    r: usize,
) {
    loop {
        let c = idx(ind[j]);
        if c >= r {
            break;
        }
        let base = c * MJ_MAX_SUPER;
        let vk = v4_splat(val[j]);
        let cur_lo = v4_load(&buffer[base..base + 4]);
        let cur_hi = v4_load(&buffer[base + 4..base + 8]);
        v4_store(
            &mut buffer[base..base + 4],
            v4_add(cur_lo, v4_mul(sc_lo, vk)),
        );
        v4_store(
            &mut buffer[base + 4..base + 8],
            v4_add(cur_hi, v4_mul(sc_hi, vk)),
        );
        j += 1;
    }
}

fn sqr_mat_super4(
    block: &mut [[Real; MJ_MAX_SUPER]; MJ_MAX_SUPER],
    buffer: &mut [Real],
    mat: &[Real],
    rowadr: &[i32],
    colind: &[i32],
    diag: Option<&[Real]>,
    mat_t_s: &[&[Real]; MJ_MAX_SUPER],
    colind_t_r: &[i32],
    nnz_t_r: usize,
    r: usize,
    ns: usize,
    any_off: bool,
) {
    let p0 = mat_t_s[0];
    let p1 = mat_t_s[1];
    let p2 = if ns > 2 { mat_t_s[2] } else { p0 };
    let p3 = if ns > 3 { mat_t_s[3] } else { p0 };
    let has_diag = diag.is_some();

    let vzero = v4_splat(0.0);
    let mask = v4_cmplt(v4_set(0.0, 1.0, 2.0, 3.0), v4_splat(usize_to_real(ns)));

    let mut b0 = vzero;
    let mut b1 = vzero;
    let mut b2 = vzero;
    let mut b3 = vzero;

    let mut i = 0_usize;
    while i < nnz_t_r {
        let Some((i0, k0, dk0)) = next_active_row(&mut i, colind_t_r, diag, nnz_t_r) else {
            break;
        };

        let (v00, v01, v02, v03) = (p0[i0], p1[i0], p2[i0], p3[i0]);
        let sc0 = load_scale4(v00, v01, v02, v03, has_diag, dk0, mask);

        b0 = v4_add(b0, v4_mul(sc0, v4_splat(v00)));
        b1 = v4_add(b1, v4_mul(sc0, v4_splat(v01)));
        if ns > 2 {
            b2 = v4_add(b2, v4_mul(sc0, v4_splat(v02)));
        }
        if ns > 3 {
            b3 = v4_add(b3, v4_mul(sc0, v4_splat(v03)));
        }

        if !any_off {
            continue;
        }

        let second = next_active_row(&mut i, colind_t_r, diag, nnz_t_r);
        let adr0 = idx(rowadr[k0]);
        let ind0 = &colind[adr0..];
        let val0 = &mat[adr0..];

        if let Some((i1, k1, dk1)) = second {
            let (v10, v11, v12, v13) = (p0[i1], p1[i1], p2[i1], p3[i1]);
            let sc1 = load_scale4(v10, v11, v12, v13, has_diag, dk1, mask);
            b0 = v4_add(b0, v4_mul(sc1, v4_splat(v10)));
            b1 = v4_add(b1, v4_mul(sc1, v4_splat(v11)));
            if ns > 2 {
                b2 = v4_add(b2, v4_mul(sc1, v4_splat(v12)));
            }
            if ns > 3 {
                b3 = v4_add(b3, v4_mul(sc1, v4_splat(v13)));
            }

            let adr1 = idx(rowadr[k1]);
            let ind1 = &colind[adr1..];
            let val1 = &mat[adr1..];

            let mut j = 0_usize;
            loop {
                let c0 = idx(ind0[j]);
                let c1 = idx(ind1[j]);
                if c0 != c1 || c0 >= r {
                    break;
                }
                let buf = &mut buffer[c0 * MJ_MAX_SUPER..c0 * MJ_MAX_SUPER + 4];
                let mut b = v4_load(buf);
                b = v4_add(b, v4_mul(sc0, v4_splat(val0[j])));
                b = v4_add(b, v4_mul(sc1, v4_splat(val1[j])));
                v4_store(buf, b);
                j += 1;
            }

            accum_off_diag4(buffer, ind0, val0, sc0, j, r);
            accum_off_diag4(buffer, ind1, val1, sc1, j, r);
        } else {
            accum_off_diag4(buffer, ind0, val0, sc0, 0, r);
        }
    }

    v4_store(&mut block[0][..4], b0);
    v4_store(&mut block[1][..4], b1);
    if ns > 2 {
        v4_store(&mut block[2][..4], b2);
    }
    if ns > 3 {
        v4_store(&mut block[3][..4], b3);
    }
}

fn sqr_mat_super8(
    block: &mut [[Real; MJ_MAX_SUPER]; MJ_MAX_SUPER],
    buffer: &mut [Real],
    mat: &[Real],
    rowadr: &[i32],
    colind: &[i32],
    diag: Option<&[Real]>,
    mat_t_s: &[&[Real]; MJ_MAX_SUPER],
    colind_t_r: &[i32],
    nnz_t_r: usize,
    r: usize,
    ns: usize,
    any_off: bool,
) {
    let p: [&[Real]; MJ_MAX_SUPER] = [
        mat_t_s[0],
        mat_t_s[1],
        mat_t_s[2],
        mat_t_s[3],
        mat_t_s[4],
        if ns > 5 { mat_t_s[5] } else { mat_t_s[0] },
        if ns > 6 { mat_t_s[6] } else { mat_t_s[0] },
        if ns > 7 { mat_t_s[7] } else { mat_t_s[0] },
    ];
    let has_diag = diag.is_some();

    let vzero = v4_splat(0.0);
    let mask_hi = v4_cmplt(v4_set(4.0, 5.0, 6.0, 7.0), v4_splat(usize_to_real(ns)));

    for t in 0..4 {
        v4_store(&mut block[t][..4], vzero);
        v4_store(&mut block[t][4..8], vzero);
    }
    for t in 4..ns {
        v4_store(&mut block[t][4..8], vzero);
    }

    let mut i = 0_usize;
    while i < nnz_t_r {
        let Some((i0, k0, dk0)) = next_active_row(&mut i, colind_t_r, diag, nnz_t_r) else {
            break;
        };
        let (sc0_lo, sc0_hi) = load_scale8(&p, i0, has_diag, dk0, mask_hi);

        let second = next_active_row(&mut i, colind_t_r, diag, nnz_t_r);
        if let Some((i1, k1, dk1)) = second {
            let (sc1_lo, sc1_hi) = load_scale8(&p, i1, has_diag, dk1, mask_hi);

            for t in 0..4 {
                let v0t = v4_splat(mat_t_s[t][i0]);
                let v1t = v4_splat(mat_t_s[t][i1]);
                let mut rlo = v4_load(&block[t][..4]);
                let mut rhi = v4_load(&block[t][4..8]);
                rlo = v4_add(rlo, v4_mul(sc0_lo, v0t));
                rhi = v4_add(rhi, v4_mul(sc0_hi, v0t));
                rlo = v4_add(rlo, v4_mul(sc1_lo, v1t));
                rhi = v4_add(rhi, v4_mul(sc1_hi, v1t));
                v4_store(&mut block[t][..4], rlo);
                v4_store(&mut block[t][4..8], rhi);
            }
            for t in 4..ns {
                let v0t = v4_splat(mat_t_s[t][i0]);
                let v1t = v4_splat(mat_t_s[t][i1]);
                let mut rhi = v4_load(&block[t][4..8]);
                rhi = v4_add(rhi, v4_mul(sc0_hi, v0t));
                rhi = v4_add(rhi, v4_mul(sc1_hi, v1t));
                v4_store(&mut block[t][4..8], rhi);
            }

            if !any_off {
                continue;
            }

            let adr0 = idx(rowadr[k0]);
            let ind0 = &colind[adr0..];
            let val0 = &mat[adr0..];
            let adr1 = idx(rowadr[k1]);
            let ind1 = &colind[adr1..];
            let val1 = &mat[adr1..];

            let mut j = 0_usize;
            loop {
                let c0 = idx(ind0[j]);
                let c1 = idx(ind1[j]);
                if c0 != c1 || c0 >= r {
                    break;
                }
                let base = c0 * MJ_MAX_SUPER;
                let v0 = v4_splat(val0[j]);
                let v1 = v4_splat(val1[j]);
                let mut blo = v4_load(&buffer[base..base + 4]);
                let mut bhi = v4_load(&buffer[base + 4..base + 8]);
                blo = v4_add(blo, v4_mul(sc0_lo, v0));
                bhi = v4_add(bhi, v4_mul(sc0_hi, v0));
                blo = v4_add(blo, v4_mul(sc1_lo, v1));
                bhi = v4_add(bhi, v4_mul(sc1_hi, v1));
                v4_store(&mut buffer[base..base + 4], blo);
                v4_store(&mut buffer[base + 4..base + 8], bhi);
                j += 1;
            }

            accum_off_diag8(buffer, ind0, val0, sc0_lo, sc0_hi, j, r);
            accum_off_diag8(buffer, ind1, val1, sc1_lo, sc1_hi, j, r);
        } else {
            for t in 0..4 {
                let v0t = v4_splat(mat_t_s[t][i0]);
                let cur_lo = v4_load(&block[t][..4]);
                let cur_hi = v4_load(&block[t][4..8]);
                v4_store(&mut block[t][..4], v4_add(cur_lo, v4_mul(sc0_lo, v0t)));
                v4_store(&mut block[t][4..8], v4_add(cur_hi, v4_mul(sc0_hi, v0t)));
            }
            for t in 4..ns {
                let v0t = v4_splat(mat_t_s[t][i0]);
                let cur_hi = v4_load(&block[t][4..8]);
                v4_store(&mut block[t][4..8], v4_add(cur_hi, v4_mul(sc0_hi, v0t)));
            }

            if !any_off {
                continue;
            }

            let adr0 = idx(rowadr[k0]);
            accum_off_diag8(buffer, &colind[adr0..], &mat[adr0..], sc0_lo, sc0_hi, 0, r);
        }
    }
}

/// Supernode numeric phase for sparse weighted matrix squaring `M^T * diag(D) * M` (`mju_sqrMatTDSparseNumeric`).
pub(crate) fn sqr_mat_td_sparse_numeric(
    res: &mut [Real],
    nc: usize,
    res_rownnz: &[i32],
    res_rowadr: &[i32],
    res_colind: &[i32],
    res_diagind: Option<&[i32]>,
    mat: &[Real],
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    mat_t: &[Real],
    rownnz_t: &[i32],
    rowadr_t: &[i32],
    colind_t: &[i32],
    rowsuper_t: Option<&[i32]>,
    diag: Option<&[Real]>,
    arena: &mut Arena,
) {
    SQR_MAT_SCRATCH.with_borrow_mut(|sqr| {
        sqr_mat_td_sparse_numeric_impl(
            res,
            nc,
            res_rownnz,
            res_rowadr,
            res_colind,
            res_diagind,
            mat,
            rownnz,
            rowadr,
            colind,
            mat_t,
            rownnz_t,
            rowadr_t,
            colind_t,
            rowsuper_t,
            diag,
            arena,
            sqr,
        );
    });
}

#[allow(clippy::float_cmp)]
fn sqr_mat_td_sparse_numeric_impl(
    res: &mut [Real],
    nc: usize,
    res_rownnz: &[i32],
    res_rowadr: &[i32],
    res_colind: &[i32],
    res_diagind: Option<&[i32]>,
    mat: &[Real],
    _rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    mat_t: &[Real],
    rownnz_t: &[i32],
    rowadr_t: &[i32],
    colind_t: &[i32],
    rowsuper_t: Option<&[i32]>,
    diag: Option<&[Real]>,
    arena: &mut Arena,
    sqr: &mut SqrMatScratch,
) {
    if nc == 0 {
        return;
    }

    let mark = arena.mark_stack();
    record_stack_alloc_arena::<Real>(arena, nc * MJ_MAX_SUPER);

    reuse_zero(&mut sqr.buffer, nc * MJ_MAX_SUPER);
    let buffer = sqr.buffer.as_mut_slice();
    let mut buf_zeroed = 0_usize;

    let mut r = 0_usize;
    while r < nc {
        let mut ns = 1_usize;
        if let Some(rs_t) = rowsuper_t {
            ns = (idx(rs_t[r]) + 1).min(MJ_MAX_SUPER);
        }

        let nnz_t_r = idx(rownnz_t[r]);
        if nnz_t_r == 0 {
            for s in 0..ns {
                let row = r + s;
                let adr = idx(res_rowadr[row]);
                let nnz = res_diagind.map_or_else(
                    || idx(res_rownnz[row]),
                    |di| {
                        let d_idx = di[row];
                        if d_idx >= to_i32(adr) {
                            idx(d_idx) - adr + 1
                        } else {
                            0
                        }
                    },
                );
                if nnz > 0 {
                    res[adr..adr + nnz].fill(0.0);
                }
            }
            r += ns;
            continue;
        }
        let adr_r = idx(rowadr_t[r]);

        if ns == 1 {
            let res_adr = idx(res_rowadr[r]);
            let res_nnz =
                res_diagind.map_or_else(|| idx(res_rownnz[r]), |di| idx(di[r]) - res_adr + 1);
            let off_nnz = res_nnz - 1;
            let mut diag_r: Real = 0.0;

            if off_nnz > 0 && r > buf_zeroed {
                buffer[buf_zeroed..r].fill(0.0);
                buf_zeroed = r;
            }

            for i in 0..nnz_t_r {
                let k = idx(colind_t[adr_r + i]);
                let val_t = mat_t[adr_r + i];
                let scale = diag.map_or(val_t, |d| d[k] * val_t);
                if scale == 0.0 {
                    continue;
                }
                diag_r += scale * val_t;

                if off_nnz > 0 {
                    let adr_k = idx(rowadr[k]);
                    let ind_k = &colind[adr_k..];
                    let val_k = &mat[adr_k..];
                    let mut j = 0_usize;
                    loop {
                        let c = idx(ind_k[j]);
                        if c >= r {
                            break;
                        }
                        buffer[c] += scale * val_k[j];
                        j += 1;
                    }
                }
            }

            let res_ind = &res_colind[res_adr..res_adr + off_nnz];
            let res_val = &mut res[res_adr..res_adr + res_nnz];
            for j in 0..off_nnz {
                let c = idx(res_ind[j]);
                res_val[j] = buffer[c];
                buffer[c] = 0.0;
            }
            res_val[off_nnz] = diag_r;
        } else {
            let mut res_adr_s = [0_usize; MJ_MAX_SUPER];
            let mut off_nnz_s = [0_usize; MJ_MAX_SUPER];
            let mut any_off = false;
            let empty_slice: &[Real] = &[];
            let mut mat_t_s: [&[Real]; MJ_MAX_SUPER] = [empty_slice; MJ_MAX_SUPER];
            for s in 0..ns {
                let row = r + s;
                let adr = idx(res_rowadr[row]);
                let nnz =
                    res_diagind.map_or_else(|| idx(res_rownnz[row]), |di| idx(di[row]) - adr + 1);
                res_adr_s[s] = adr;
                off_nnz_s[s] = nnz - (s + 1);
                if off_nnz_s[s] != 0 {
                    any_off = true;
                }
                let start_t = idx(rowadr_t[row]);
                mat_t_s[s] = &mat_t[start_t..start_t + nnz_t_r];
            }

            if any_off && r * MJ_MAX_SUPER > buf_zeroed {
                buffer[buf_zeroed..r * MJ_MAX_SUPER].fill(0.0);
                buf_zeroed = r * MJ_MAX_SUPER;
            }

            let mut block = [[0.0 as Real; MJ_MAX_SUPER]; MJ_MAX_SUPER];
            let col_t_r = &colind_t[adr_r..adr_r + nnz_t_r];
            if ns <= 4 {
                sqr_mat_super4(
                    &mut block, buffer, mat, rowadr, colind, diag, &mat_t_s, col_t_r, nnz_t_r, r,
                    ns, any_off,
                );
            } else {
                sqr_mat_super8(
                    &mut block, buffer, mat, rowadr, colind, diag, &mat_t_s, col_t_r, nnz_t_r, r,
                    ns, any_off,
                );
            }

            for s in 0..ns {
                let off_s = off_nnz_s[s];
                let res_ind = &res_colind[res_adr_s[s]..res_adr_s[s] + off_s];
                let res_val = &mut res[res_adr_s[s]..=(res_adr_s[s] + off_s + s)];
                for j in 0..off_s {
                    let c = idx(res_ind[j]);
                    res_val[j] = buffer[c * MJ_MAX_SUPER + s];
                    buffer[c * MJ_MAX_SUPER + s] = 0.0;
                }
                for t in 0..=s {
                    res_val[off_s + t] = block[t][s];
                }
            }
        }

        r += ns;
    }

    if let Some(diagind) = res_diagind {
        record_stack_alloc_arena::<i32>(arena, nc);
        reuse_zero(&mut sqr.upper_pos, nc);
        let upper_pos = sqr.upper_pos.as_mut_slice();
        for row in 0..nc {
            upper_pos[row] = idx(diagind[row] + 1);
        }
        for row in 0..nc {
            let adr = idx(res_rowadr[row]);
            let lower_nnz = if diagind[row] >= to_i32(adr) {
                idx(diagind[row]) - adr + 1
            } else {
                0
            };
            for j in 0..lower_nnz {
                let c = idx(res_colind[adr + j]);
                if c < row {
                    let dst = upper_pos[c];
                    upper_pos[c] += 1;
                    res[dst] = res[adr + j];
                }
            }
        }
    }

    let _ = arena.free_stack(mark);
}

// ------------------------------ Symbolic & Numeric Sparse Reverse-Cholesky ------------------------------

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
    let end_r = idx(rowadr[r_end] + rownnz[r_end]);
    let u_end = upper_start(colind, idx(rowadr[r_end]), end_r, to_i32(r_end));
    let mut u_cur = u_end;
    let mut len_cur = end_r - u_end;

    let mut r_start = r_end;
    while r_start > 0 {
        let r_prev = r_start - 1;
        let end_p = idx(rowadr[r_prev] + rownnz[r_prev]);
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

/// Reusable scratch buffers for symbolic reverse-Cholesky factorization.
#[derive(Default)]
struct CholSymbolicScratch {
    parent: Vec<i32>,
    flag: Vec<i32>,
    cursor: Vec<i32>,
}

/// Symbolic reverse-Cholesky factorization (`mju_cholFactorSymbolic`).
///
/// When `l_colind` is `None`, counts `L` and `LT` non-zeros, populates `*_rownnz` and `*_rowadr`,
/// and returns `nL`. When `l_colind` is `Some(...)`, populates `L_colind`, `LT_colind`, `LT_map`,
/// and `L_super`.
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
    data: &mut MjData,
    chol: &mut CholSymbolicScratch,
) -> usize {
    if n == 0 {
        return 0;
    }

    let nscratch = if l_colind.is_some() { 3 * n } else { 2 * n };
    let mark = data.arena.mark_stack();
    record_stack_alloc::<i32>(data, nscratch);

    reuse_fill(&mut chol.parent, n, -1);
    reuse_fill(&mut chol.flag, n, -1);
    let parent = chol.parent.as_mut_slice();
    let flag = chol.flag.as_mut_slice();

    let Some(l_colind) = l_colind else {
        // Counting phase: reuse `l_rowadr` to record supernode chain heads, then overwrite with cumsum.
        let chain = &mut l_rowadr[..n];
        let mut r_end_opt = Some(n - 1);
        while let Some(r_end) = r_end_opt {
            let (r_start, u_end, end_r) = extend_upper_chain(rownnz, rowadr, colind, r_end);
            let s = r_end - r_start + 1;
            let r_end_i32 = to_i32(r_end);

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
                            l_rownnz[k] += to_i32(s);
                            flag[k] = r_end_i32;
                        }
                        let p = parent[head];
                        if p == -1 {
                            parent[head] = r_end_i32;
                            break;
                        }
                        i = idx(p);
                    } else {
                        l_rownnz[i] += to_i32(s);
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

        let _ = data.arena.free_stack(mark);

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

    let lt_colind = lt_colind.expect("LT_colind required in filling phase");
    let lt_map = lt_map.expect("LT_map required in filling phase");
    let l_super = l_super.expect("L_super required in filling phase");
    reuse_zero(&mut chol.cursor, n);
    let cursor = chol.cursor.as_mut_slice();

    let mut r_end_opt = Some(n - 1);
    while let Some(r_end) = r_end_opt {
        let (r_start, u_end, end_r) = extend_upper_chain(rownnz, rowadr, colind, r_end);
        let s = r_end - r_start + 1;
        let r_start_i32 = to_i32(r_start);
        let r_end_i32 = to_i32(r_end);

        for a in 0..s {
            let row = r_start + a;
            let diag_idx = idx(l_rowadr[row] + l_rownnz[row]) - 1;
            let dst = &mut l_colind[diag_idx - a..=diag_idx];
            for k in 0..=a {
                dst[k] = to_i32(r_start + k);
            }
            cursor[row] = to_i32(diag_idx - a) - 1;
            parent[row] = if a > 0 { to_i32(row - 1) } else { -1 };
            flag[row] = r_start_i32;
        }

        let mut lt_write = idx(lt_rowadr[r_end]);
        lt_colind[lt_write] = r_end_i32;
        lt_map[lt_write] = l_rowadr[r_end] + l_rownnz[r_end] - 1;
        lt_write += 1;

        let mut overlap = 0_i32;
        if s == 1 {
            for &col_raw in &colind[u_end..end_r] {
                let mut i = idx(col_raw);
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
            for &col_raw in &colind[u_end..end_r] {
                let mut i = idx(col_raw);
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
            for &col_raw in &colind[u_end..end_r] {
                let mut i = idx(col_raw);
                while flag[i] != r_start_i32 {
                    overlap += i32::from(flag[i] == r_end_i32 + 1);
                    let l_idx = idx(cursor[i]);
                    cursor[i] -= to_i32(s);
                    let dst = &mut l_colind[l_idx - (s - 1)..=l_idx];
                    for k in 0..s {
                        dst[k] = to_i32(r_start + k);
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

        if r_end + 1 < n {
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
            for t in 0..prev_len {
                lt_colind[dst_adr + 1 + t] = lt_colind[prev_adr + t];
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

    let _ = data.arena.free_stack(mark);
    0
}

#[inline]
fn chol_load(p: &[Real], width: usize) -> V4 {
    if width == 4 { v4_load(p) } else { v4_load3(p) }
}

#[inline]
fn chol_store(p: &mut [Real], v: V4, width: usize) {
    if width == 4 {
        v4_store(p, v);
    } else {
        v4_store3(p, v);
    }
}

#[inline]
fn chol_splat_scales(ns: usize, batch: usize, s_off: usize, p: &[&[Real]; 4]) -> [[V4; 4]; 3] {
    let mut s4 = [[[0.0 as Real; 4]; 4]; 3];
    for t in 0..ns {
        for b in 0..batch {
            s4[t][b] = v4_splat(p[b][s_off - t]);
        }
    }
    s4
}

#[inline]
fn chol_update_step_simd(
    ns: usize,
    batch: usize,
    width: usize,
    dptr0: &mut [Real],
    mut dptr1: Option<&mut [Real]>,
    mut dptr2: Option<&mut [Real]>,
    dst: usize,
    p: &[&[Real]; 4],
    src: usize,
    s4: &[[V4; 4]; 3],
) {
    let mut a0 = chol_load(&dptr0[dst..], width);
    let mut a1 = if ns >= 2 {
        chol_load(&dptr1.as_deref().unwrap_or(&[])[dst..], width)
    } else {
        [0.0; 4]
    };
    let mut a2 = if ns >= 3 {
        chol_load(&dptr2.as_deref().unwrap_or(&[])[dst..], width)
    } else {
        [0.0; 4]
    };

    for b in 0..batch {
        let v = chol_load(&p[b][src..], width);
        a0 = v4_sub(a0, v4_mul(s4[0][b], v));
        if ns >= 2 {
            a1 = v4_sub(a1, v4_mul(s4[1][b], v));
        }
        if ns >= 3 {
            a2 = v4_sub(a2, v4_mul(s4[2][b], v));
        }
    }

    chol_store(&mut dptr0[dst..], a0, width);
    if ns >= 2
        && let Some(ref mut d1) = dptr1
    {
        chol_store(&mut d1[dst..], a1, width);
    }
    if ns >= 3
        && let Some(ref mut d2) = dptr2
    {
        chol_store(&mut d2[dst..], a2, width);
    }
}

#[inline]
fn chol_update_step_scalar(
    ns: usize,
    batch: usize,
    s_off: usize,
    dptr0: &mut [Real],
    mut dptr1: Option<&mut [Real]>,
    mut dptr2: Option<&mut [Real]>,
    dst: usize,
    p: &[&[Real]; 4],
    src: usize,
) {
    let mut v = [0.0 as Real; 4];
    for b in 0..batch {
        v[b] = p[b][src];
    }

    let mut a0 = dptr0[dst];
    for b in 0..batch {
        a0 -= p[b][s_off] * v[b];
    }
    dptr0[dst] = a0;

    if ns >= 2
        && let Some(ref mut d1) = dptr1
    {
        let mut a1 = d1[dst];
        for b in 0..batch {
            a1 -= p[b][s_off - 1] * v[b];
        }
        d1[dst] = a1;
    }
    if ns >= 3
        && let Some(ref mut d2) = dptr2
    {
        let mut a2 = d2[dst];
        for b in 0..batch {
            a2 -= p[b][s_off - 2] * v[b];
        }
        d2[dst] = a2;
    }
}

#[inline]
fn chol_update_tail(
    ns: usize,
    batch: usize,
    s_off: usize,
    tail_pos: usize,
    dptr0: &mut [Real],
    mut dptr1: Option<&mut [Real]>,
    p: &[&[Real]; 4],
) {
    for u in 0..ns.saturating_sub(1) {
        let pos = tail_pos + u;
        let col_t = ns - 2 - u;
        let mut v = [0.0 as Real; 4];
        for b in 0..batch {
            v[b] = p[b][s_off - col_t];
        }
        let mut a0 = dptr0[pos];
        for b in 0..batch {
            a0 -= p[b][s_off] * v[b];
        }
        dptr0[pos] = a0;

        if u == 0
            && ns >= 3
            && let Some(ref mut d1) = dptr1
        {
            let mut a1 = d1[pos];
            for b in 0..batch {
                a1 -= v[b] * v[b];
            }
            d1[pos] = a1;
        }
    }
}

#[inline]
fn chol_suffix_update(
    ns: usize,
    batch: usize,
    nlead: usize,
    dptr0: &mut [Real],
    mut dptr1: Option<&mut [Real]>,
    mut dptr2: Option<&mut [Real]>,
    p: &[&[Real]; 4],
) {
    let s_off = nlead + ns - 2;
    let n4 = nlead & !3;
    if n4 > 0 {
        let s4 = chol_splat_scales(ns, batch, s_off, p);
        let mut i = 0_usize;
        while i < n4 {
            chol_update_step_simd(
                ns,
                batch,
                4,
                dptr0,
                dptr1.as_deref_mut(),
                dptr2.as_deref_mut(),
                i,
                p,
                i,
                &s4,
            );
            i += 4;
        }
    }

    let rem = nlead & 3;
    for t in 0..rem {
        let i = n4 + t;
        chol_update_step_scalar(
            ns,
            batch,
            s_off,
            dptr0,
            dptr1.as_deref_mut(),
            dptr2.as_deref_mut(),
            i,
            p,
            i,
        );
    }

    chol_update_tail(ns, batch, s_off, nlead, dptr0, dptr1, p);
}

#[inline]
fn chol_mapped_update(
    ns: usize,
    batch: usize,
    nlead: usize,
    l_nnz: usize,
    pos_map: &[i32],
    colptr: &[i32],
    dptr0: &mut [Real],
    mut dptr1: Option<&mut [Real]>,
    mut dptr2: Option<&mut [Real]>,
    p: &[&[Real]; 4],
) {
    let s_off = nlead + ns - 2;
    if nlead < 3 {
        for i in 0..nlead {
            let pos = idx(pos_map[idx(colptr[i])]);
            chol_update_step_scalar(
                ns,
                batch,
                s_off,
                dptr0,
                dptr1.as_deref_mut(),
                dptr2.as_deref_mut(),
                pos,
                p,
                i,
            );
        }
    } else {
        let s4 = chol_splat_scales(ns, batch, s_off, p);
        let mut i = 0_usize;
        while i < nlead {
            let pos = idx(pos_map[idx(colptr[i])]);
            if i + 4 <= nlead && idx(pos_map[idx(colptr[i + 3])]) == pos + 3 {
                chol_update_step_simd(
                    ns,
                    batch,
                    4,
                    dptr0,
                    dptr1.as_deref_mut(),
                    dptr2.as_deref_mut(),
                    pos,
                    p,
                    i,
                    &s4,
                );
                i += 4;
            } else if i + 3 <= nlead && idx(pos_map[idx(colptr[i + 2])]) == pos + 2 {
                chol_update_step_simd(
                    ns,
                    batch,
                    3,
                    dptr0,
                    dptr1.as_deref_mut(),
                    dptr2.as_deref_mut(),
                    pos,
                    p,
                    i,
                    &s4,
                );
                i += 3;
            } else {
                chol_update_step_scalar(
                    ns,
                    batch,
                    s_off,
                    dptr0,
                    dptr1.as_deref_mut(),
                    dptr2.as_deref_mut(),
                    pos,
                    p,
                    i,
                );
                i += 1;
            }
        }
    }

    chol_update_tail(ns, batch, s_off, l_nnz - ns + 1, dptr0, dptr1, p);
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
    lptr0: &mut [Real],
    mut lptr1: Option<&mut [Real]>,
    mut lptr2: Option<&mut [Real]>,
    h_mat: &[Real],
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

        let mut n_match: Option<usize> = Some(0);
        while let Some(m) = n_match {
            if m >= n_min {
                break;
            }
            let c = ci2[m];
            if c > r2 {
                break;
            }
            if ci0[m] != c || ci1[m] != c {
                n_match = None;
                break;
            }
            n_match = Some(m + 1);
        }

        if let Some(n_m) = n_match
            && (n_m == n2 || ci2[n_m] > r2)
            && (n_m == n1 || ci1[n_m] > r2)
            && (n_m == n0 || ci0[n_m] > r2)
        {
            let v0 = &h_mat[h0..h0 + n0];
            let v1 = &h_mat[h1..h1 + n1];
            let v2 = &h_mat[h2..h2 + n2];
            let l1 = lptr1.as_deref_mut().expect("ns==3 has lptr1");
            let l2 = lptr2.as_deref_mut().expect("ns==3 has lptr2");
            let n_off = l_nnz - 3;
            let mut j = 0_usize;

            for i in 0..n_m {
                let c = ci2[i];
                while l_colptr[j] < c {
                    lptr0[j] = 0.0;
                    l1[j] = 0.0;
                    l2[j] = 0.0;
                    j += 1;
                }
                lptr0[j] = v0[i];
                l1[j] = v1[i];
                l2[j] = v2[i];
                j += 1;
            }
            while j <= n_off {
                lptr0[j] = 0.0;
                l1[j] = 0.0;
                l2[j] = 0.0;
                j += 1;
            }

            let r1_i32 = to_i32(r - 1);
            let r0_i32 = to_i32(r);
            l1[n_off + 1] = if n_m < n1 && ci1[n_m] == r1_i32 {
                v1[n_m]
            } else {
                0.0
            };
            let mut i0 = n_m;
            lptr0[n_off + 1] = if i0 < n0 && ci0[i0] == r1_i32 {
                let val = v0[i0];
                i0 += 1;
                val
            } else {
                0.0
            };
            lptr0[n_off + 2] = if i0 < n0 && ci0[i0] == r0_i32 {
                v0[i0]
            } else {
                0.0
            };
            return;
        }
    }

    ensure_pos_map(l_colptr, l_nnz, mapped, pos_map);
    for s in s_start..ns {
        let row = r - s;
        let nnz_s = l_nnz - s;
        let h_adr = idx(h_rowadr[row]);
        let h_nnz = idx(h_rownnz[row]);
        let row_s: &mut [Real] = match s {
            0 => lptr0,
            1 => lptr1.as_deref_mut().expect("s==1 has lptr1"),
            _ => lptr2.as_deref_mut().expect("s==2 has lptr2"),
        };
        if h_nnz >= nnz_s && idx(h_colind[h_adr + nnz_s - 1]) == row {
            row_s[..nnz_s].copy_from_slice(&h_mat[h_adr..h_adr + nnz_s]);
        } else {
            row_s[..nnz_s].fill(0.0);
            for i in 0..h_nnz {
                let c = idx(h_colind[h_adr + i]);
                if c > row {
                    break;
                }
                row_s[idx(pos_map[c])] = h_mat[h_adr + i];
            }
        }
    }
}

fn chol_mapped_run(
    ns: usize,
    mut k: usize,
    lt_nnz: usize,
    lt_adr: usize,
    l_nnz: usize,
    l_colptr: &[i32],
    l_desc: &[Real],
    desc_start: usize,
    l_rownnz: &[i32],
    l_rowadr: &[i32],
    l_colind: &[i32],
    lt_colind: &[i32],
    lt_map: &[i32],
    lptr0: &mut [Real],
    mut lptr1: Option<&mut [Real]>,
    mut lptr2: Option<&mut [Real]>,
    mapped: &mut bool,
    pos_map: &mut [i32],
) -> usize {
    ensure_pos_map(l_colptr, l_nnz, mapped, pos_map);
    let empty: &[Real] = &[];

    while k < lt_nnz {
        let c0 = idx(lt_colind[lt_adr + k]);
        let idx0 = idx(lt_map[lt_adr + k]);
        let c0_adr = idx(l_rowadr[c0]);
        let num_cols = idx0 - c0_adr + 1;
        let colptr = &l_colind[c0_adr..c0_adr + num_cols];
        if l_colptr[l_nnz - num_cols] == colptr[0] {
            break;
        }

        let mut p: [&[Real]; 4] = [
            &l_desc[c0_adr - desc_start..c0_adr - desc_start + num_cols],
            empty,
            empty,
            empty,
        ];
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
            if lo_nnz >= idx(l_rownnz[hi]) || idx(l_colind[hi_adr + lo_nnz - 1]) != lo {
                break;
            }
            prev_c = next_c;
            prev_adr = next_adr;
            p[batch] = &l_desc[next_adr - desc_start..next_adr - desc_start + num_cols];
            batch += 1;
        }

        let nlead = num_cols - (ns - 1);
        chol_mapped_update(
            ns,
            batch,
            nlead,
            l_nnz,
            pos_map,
            colptr,
            lptr0,
            lptr1.as_deref_mut(),
            lptr2.as_deref_mut(),
            &p,
        );
        k += batch;
    }

    k
}

fn chol_factor_supernode_general(
    ns: usize,
    l_nnz: usize,
    mindiag: Real,
    lptr0: &mut [Real],
    mut lptr1: Option<&mut [Real]>,
    mut lptr2: Option<&mut [Real]>,
) -> usize {
    let mut rank_dec = 0_usize;
    let n_off = l_nnz - ns;

    for s in 0..ns {
        let nnz_s = l_nnz - s;
        let diag_raw = match s {
            0 => lptr0[nnz_s - 1],
            1 => lptr1.as_deref().expect("s==1")[nnz_s - 1],
            _ => lptr2.as_deref().expect("s==2")[nnz_s - 1],
        };

        let deficient = below_or_nan(diag_raw, mindiag);
        let diag = if deficient {
            rank_dec += 1;
            mindiag
        } else {
            diag_raw
        };
        let l_rr = diag.sqrt();

        if deficient {
            match s {
                0 => {
                    lptr0[..nnz_s - 1].fill(0.0);
                    lptr0[nnz_s - 1] = l_rr;
                }
                1 => {
                    let r1 = lptr1.as_deref_mut().expect("s==1");
                    r1[..nnz_s - 1].fill(0.0);
                    r1[nnz_s - 1] = l_rr;
                }
                _ => {
                    let r2 = lptr2.as_deref_mut().expect("s==2");
                    r2[..nnz_s - 1].fill(0.0);
                    r2[nnz_s - 1] = l_rr;
                }
            }
        } else {
            let l_rr_inv = 1.0 / l_rr;
            let mut s_st = [0.0 as Real; 3];
            if s == 0 {
                for t in 1..ns {
                    lptr0[l_nnz - 1 - t] *= l_rr_inv;
                    s_st[t] = lptr0[l_nnz - 1 - t];
                }
                scl_in_place(&mut lptr0[..n_off], l_rr_inv);
                if ns >= 2 {
                    let r1 = lptr1.as_deref_mut().expect("ns>=2");
                    add_to_scl(&mut r1[..n_off], &lptr0[..n_off], -s_st[1]);
                    r1[l_nnz - 2] -= s_st[1] * s_st[1];
                    if ns >= 3 {
                        r1[l_nnz - 3] -= s_st[1] * s_st[2];
                    }
                }
                if ns >= 3 {
                    let r2 = lptr2.as_deref_mut().expect("ns>=3");
                    add_to_scl(&mut r2[..n_off], &lptr0[..n_off], -s_st[2]);
                    r2[l_nnz - 3] -= s_st[2] * s_st[2];
                }
                lptr0[nnz_s - 1] = l_rr;
            } else if s == 1 {
                let r1 = lptr1.as_deref_mut().expect("s==1");
                if ns >= 3 {
                    r1[l_nnz - 3] *= l_rr_inv;
                    s_st[2] = r1[l_nnz - 3];
                }
                scl_in_place(&mut r1[..n_off], l_rr_inv);
                if ns >= 3 {
                    let r2 = lptr2.as_deref_mut().expect("ns>=3");
                    add_to_scl(&mut r2[..n_off], &r1[..n_off], -s_st[2]);
                    r2[l_nnz - 3] -= s_st[2] * s_st[2];
                }
                r1[nnz_s - 1] = l_rr;
            } else {
                let r2 = lptr2.as_deref_mut().expect("s==2");
                scl_in_place(&mut r2[..n_off], l_rr_inv);
                r2[nnz_s - 1] = l_rr;
            }
        }
    }

    rank_dec
}

fn chol_factor_diag3(
    lptr0: &mut [Real],
    lptr1: &mut [Real],
    lptr2: &mut [Real],
    l_nnz: usize,
    mindiag: Real,
) -> usize {
    let n_off = l_nnz - 3;
    let d00 = lptr0[n_off + 2];
    if below_or_nan(d00, mindiag) {
        return chol_factor_supernode_general(3, l_nnz, mindiag, lptr0, Some(lptr1), Some(lptr2));
    }
    let l00 = d00.sqrt();
    let inv0 = 1.0 / l00;
    let s01 = lptr0[n_off + 1] * inv0;
    let s02 = lptr0[n_off] * inv0;
    let d11 = lptr1[n_off + 1] - s01 * s01;
    if below_or_nan(d11, mindiag) {
        return chol_factor_supernode_general(3, l_nnz, mindiag, lptr0, Some(lptr1), Some(lptr2));
    }
    let l11 = d11.sqrt();
    let inv1 = 1.0 / l11;
    let s12 = (lptr1[n_off] - s01 * s02) * inv1;
    let d22 = (lptr2[n_off] - s02 * s02) - s12 * s12;
    if below_or_nan(d22, mindiag) {
        return chol_factor_supernode_general(3, l_nnz, mindiag, lptr0, Some(lptr1), Some(lptr2));
    }
    let l22 = d22.sqrt();
    let inv2 = 1.0 / l22;

    lptr0[n_off + 2] = l00;
    lptr0[n_off + 1] = s01;
    lptr0[n_off] = s02;
    lptr1[n_off + 1] = l11;
    lptr1[n_off] = s12;
    lptr2[n_off] = l22;

    let ns01 = -s01;
    let ns02 = -s02;
    let ns12 = -s12;

    let n4 = n_off & !3;
    if n4 > 0 {
        let (vinv0, vinv1, vinv2) = (v4_splat(inv0), v4_splat(inv1), v4_splat(inv2));
        let (vns01, vns02, vns12) = (v4_splat(ns01), v4_splat(ns02), v4_splat(ns12));
        let mut i = 0_usize;
        while i < n4 {
            let r0 = v4_mul(v4_load(&lptr0[i..]), vinv0);
            let r1 = v4_mul(v4_add(v4_load(&lptr1[i..]), v4_mul(r0, vns01)), vinv1);
            let r2 = v4_mul(
                v4_add(
                    v4_add(v4_load(&lptr2[i..]), v4_mul(r0, vns02)),
                    v4_mul(r1, vns12),
                ),
                vinv2,
            );
            v4_store(&mut lptr0[i..], r0);
            v4_store(&mut lptr1[i..], r1);
            v4_store(&mut lptr2[i..], r2);
            i += 4;
        }
    }

    let rem = n_off & 3;
    for t in 0..rem {
        let i = n4 + t;
        let r0 = lptr0[i] * inv0;
        let r1 = (lptr1[i] + r0 * ns01) * inv1;
        let r2 = ((lptr2[i] + r0 * ns02) + r1 * ns12) * inv2;
        lptr0[i] = r0;
        lptr1[i] = r1;
        lptr2[i] = r2;
    }
    0
}

fn chol_factor_supernode(
    r: usize,
    ns: usize,
    mindiag: Real,
    l_mat: &mut [Real],
    l_rownnz: &[i32],
    l_rowadr: &[i32],
    l_colind: &[i32],
    lt_rownnz: &[i32],
    lt_rowadr: &[i32],
    lt_colind: &[i32],
    lt_map: &[i32],
    h_mat: &[Real],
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

    let desc_start = l_adr + l_nnz;
    let (l_active_prefix, l_desc) = l_mat.split_at_mut(desc_start);
    let (pre0, lptr0) = l_active_prefix.split_at_mut(l_adr);

    let (mut lptr1, mut lptr2): (Option<&mut [Real]>, Option<&mut [Real]>) = if ns == 3 {
        let adr1 = idx(l_rowadr[r - 1]);
        let adr2 = idx(l_rowadr[r - 2]);
        let (pre1, rest1) = pre0.split_at_mut(adr1);
        (
            Some(&mut rest1[..l_nnz - 1]),
            Some(&mut pre1[adr2..adr2 + l_nnz - 2]),
        )
    } else if ns == 2 {
        let adr1 = idx(l_rowadr[r - 1]);
        (Some(&mut pre0[adr1..adr1 + l_nnz - 1]), None)
    } else {
        (None, None)
    };

    // Initialize L rows for the supernode from H.
    for s in 0..ns {
        let row = r - s;
        let nnz_s = l_nnz - s;
        let h_adr = idx(h_rowadr[row]);
        let h_nnz = idx(h_rownnz[row]);
        if h_nnz >= nnz_s && idx(h_colind[h_adr + nnz_s - 1]) == row {
            match s {
                0 => lptr0[..nnz_s].copy_from_slice(&h_mat[h_adr..h_adr + nnz_s]),
                1 => lptr1.as_deref_mut().expect("ns>=2")[..nnz_s]
                    .copy_from_slice(&h_mat[h_adr..h_adr + nnz_s]),
                _ => lptr2.as_deref_mut().expect("ns>=3")[..nnz_s]
                    .copy_from_slice(&h_mat[h_adr..h_adr + nnz_s]),
            }
        } else {
            chol_init_mapped_h(
                ns,
                r,
                s,
                l_nnz,
                l_colptr,
                lptr0,
                lptr1.as_deref_mut(),
                lptr2.as_deref_mut(),
                h_mat,
                h_rownnz,
                h_rowadr,
                h_colind,
                &mut mapped,
                pos_map,
            );
            break;
        }
    }

    let empty: &[Real] = &[];
    let mut k = 1_usize;
    while k < lt_nnz {
        let c0 = idx(lt_colind[lt_adr + k]);
        let idx0 = idx(lt_map[lt_adr + k]);
        let c0_adr = idx(l_rowadr[c0]);
        let num_cols = idx0 - c0_adr + 1;
        let col0 = l_colind[c0_adr];

        if l_colptr[l_nnz - num_cols] == col0 {
            let mut p: [&[Real]; 4] = [
                &l_desc[c0_adr - desc_start..c0_adr - desc_start + num_cols],
                empty,
                empty,
                empty,
            ];
            let mut batch = 1_usize;
            while k + batch < lt_nnz && batch < 4 {
                let next_c = idx(lt_colind[lt_adr + k + batch]);
                let next_idx = idx(lt_map[lt_adr + k + batch]);
                let next_adr = idx(l_rowadr[next_c]);
                if next_idx - next_adr + 1 != num_cols || l_colind[next_adr] != col0 {
                    break;
                }
                p[batch] = &l_desc[next_adr - desc_start..next_adr - desc_start + num_cols];
                batch += 1;
            }

            let off = l_nnz - num_cols;
            let nlead = num_cols - (ns - 1);
            let d0 = &mut lptr0[off..];
            let d1 = lptr1.as_deref_mut().map(|s1| &mut s1[off..]);
            let d2 = lptr2.as_deref_mut().map(|s2| &mut s2[off..]);
            chol_suffix_update(ns, batch, nlead, d0, d1, d2, &p);
            k += batch;
        } else {
            k = chol_mapped_run(
                ns,
                k,
                lt_nnz,
                lt_adr,
                l_nnz,
                l_colptr,
                l_desc,
                desc_start,
                l_rownnz,
                l_rowadr,
                l_colind,
                lt_colind,
                lt_map,
                lptr0,
                lptr1.as_deref_mut(),
                lptr2.as_deref_mut(),
                &mut mapped,
                pos_map,
            );
        }
    }

    if ns == 3 {
        chol_factor_diag3(
            lptr0,
            lptr1.expect("ns==3"),
            lptr2.expect("ns==3"),
            l_nnz,
            mindiag,
        )
    } else if ns == 1 {
        let d00 = lptr0[l_nnz - 1];
        if below_or_nan(d00, mindiag) {
            return chol_factor_supernode_general(1, l_nnz, mindiag, lptr0, None, None);
        }
        let l00 = d00.sqrt();
        scl_in_place(&mut lptr0[..l_nnz - 1], 1.0 / l00);
        lptr0[l_nnz - 1] = l00;
        0
    } else {
        chol_factor_supernode_general(ns, l_nnz, mindiag, lptr0, lptr1, lptr2)
    }
}

/// Supernode numeric reverse-Cholesky factorization `H = L^T * L` (`mju_cholFactorNumeric`).
fn chol_factor_numeric(
    l_mat: &mut [Real],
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
    h_mat: &[Real],
    h_rownnz: &[i32],
    h_rowadr: &[i32],
    h_colind: &[i32],
    pos_map: &mut [i32],
) -> usize {
    let mut rank = n;
    let mut r_opt = n.checked_sub(1);

    while let Some(r) = r_opt {
        let lt_nnz = idx(lt_rownnz[r]);
        if lt_nnz == 1 {
            let l_nnz = idx(l_rownnz[r]);
            let h_adr = idx(h_rowadr[r]);
            let h_nnz = idx(h_rownnz[r]);
            if h_nnz >= l_nnz && idx(h_colind[h_adr + l_nnz - 1]) == r {
                let l_adr = idx(l_rowadr[r]);
                let lptr = &mut l_mat[l_adr..l_adr + l_nnz];
                let hptr = &h_mat[h_adr..h_adr + l_nnz];
                let mut diag = hptr[l_nnz - 1];
                let deficient = below_or_nan(diag, mindiag);
                if deficient {
                    diag = mindiag;
                    rank -= 1;
                }
                let l_rr = diag.sqrt();
                if deficient {
                    lptr[..l_nnz - 1].fill(0.0);
                } else {
                    scl(&mut lptr[..l_nnz - 1], &hptr[..l_nnz - 1], 1.0 / l_rr);
                }
                lptr[l_nnz - 1] = l_rr;
                r_opt = r.checked_sub(1);
                continue;
            }
        }

        let ns = idx(l_super[r]).clamp(1, 3);
        rank -= chol_factor_supernode(
            r, ns, mindiag, l_mat, l_rownnz, l_rowadr, l_colind, lt_rownnz, lt_rowadr, lt_colind,
            lt_map, h_mat, h_rownnz, h_rowadr, h_colind, pos_map,
        );
        r_opt = r.checked_sub(ns);
    }

    rank
}

// ------------------------------ Shared Dual / Primal Utilities ------------------------------

#[inline]
fn zero2(res: &mut [Real]) {
    res[0] = 0.0;
    res[1] = 0.0;
}

#[inline]
fn copy2(res: &mut [Real], vec: &[Real]) {
    res[0] = vec[0];
    res[1] = vec[1];
}

#[inline]
fn dot2(vec1: &[Real], vec2: &[Real]) -> Real {
    vec1[0] * vec2[0] + vec1[1] * vec2[1]
}

/// Record per-island, per-iteration diagnostics into `data.solver` (`saveStats`).
fn save_stats(
    data: &mut MjData,
    island: i32,
    iter: usize,
    improvement: Real,
    gradient: Real,
    lineslope: Real,
    nactive: i32,
    nchange: i32,
    neval: i32,
    nupdate: i32,
) {
    if island >= to_i32(MJ_NISLAND) || iter >= MJ_NSOLVER {
        return;
    }
    let isl = usize::try_from(island.max(0)).unwrap_or(0);
    let slot_idx = isl * MJ_NSOLVER + iter;
    if let Some(stat) = data.solver.get_mut(slot_idx) {
        *stat = MjSolverStat {
            improvement,
            gradient,
            lineslope,
            nactive,
            nchange,
            neval,
            nupdate,
        };
    }
}

/// Map dual constraint forces `data.efc_force` back to joint space (`data.qfrc_constraint`) and
/// solve for constrained joint accelerations `data.qacc` in the active metric (`mj_dualFinish`).
pub fn dual_finish(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);

    let mut qfrc_constraint = core::mem::take(&mut data.qfrc_constraint);
    if qfrc_constraint.len() < nv {
        qfrc_constraint.resize(nv, 0.0);
    }
    let efc_force = core::mem::take(&mut data.efc_force);
    mul_jac_t_vec(
        model,
        data,
        &mut qfrc_constraint[..nv],
        &efc_force[..nefc.min(efc_force.len())],
    );
    data.efc_force = efc_force;

    let mut qacc = core::mem::take(&mut data.qacc);
    if qacc.len() < nv {
        qacc.resize(nv, 0.0);
    }
    crate::metric::eff_solve(model, data, &mut qacc[..nv], &qfrc_constraint[..nv]);
    add_to(&mut qacc[..nv], &data.qacc_smooth[..nv]);

    data.qfrc_constraint = qfrc_constraint;
    data.qacc = qacc;
}

#[inline]
fn store_ar_diag(
    res: &mut [Real],
    c: usize,
    interleaved: bool,
    diag_raw: Real,
    r_i: Real,
    flg_sub_r: bool,
) {
    let diag = if flg_sub_r {
        mju_max(MJ_MINVAL, diag_raw - r_i)
    } else {
        diag_raw
    };
    let inv = 1.0 / diag;
    if interleaved {
        res[2 * c] = inv;
        res[2 * c + 1] = 1.0 / inv;
    } else {
        res[c] = inv;
    }
}

fn ar_diag_inv(
    model: &MjModel,
    data: &MjData,
    res: &mut [Real],
    interleaved: bool,
    mut diagoff: Option<&mut [i32]>,
    nefc: usize,
    efclist: Option<&[i32]>,
    flg_sub_r: bool,
) {
    let ar = &data.efc_AR;
    let r_vec = &data.efc_R;

    if is_sparse(model) {
        let rowadr = &data.efc_AR_rowadr;
        let rownnz = &data.efc_AR_rownnz;
        let colind = &data.efc_AR_colind;

        for c in 0..nefc {
            let i = efclist.map_or(c, |el| idx(el[c]));
            let nnz = idx(rownnz[i]);
            let adr0 = idx(rowadr[i]);
            let i_i32 = to_i32(i);
            for j in 0..nnz {
                let adr = adr0 + j;
                if colind[adr] == i_i32 {
                    store_ar_diag(res, c, interleaved, ar[adr], r_vec[i], flg_sub_r);
                    if let Some(ref mut doff) = diagoff {
                        doff[c] = to_i32(j);
                    }
                    break;
                }
            }
        }
    } else {
        let d_nefc = idx(data.nefc);
        for c in 0..nefc {
            let i = efclist.map_or(c, |el| idx(el[c]));
            let adr = i * (d_nefc + 1);
            store_ar_diag(res, c, interleaved, ar[adr], r_vec[i], flg_sub_r);
        }
    }
}

fn extract_block(
    model: &MjModel,
    data: &MjData,
    ac: &mut [Real],
    start: usize,
    n: usize,
    flg_sub_r: bool,
) {
    let nefc = idx(data.nefc);
    let ar = &data.efc_AR;

    if is_sparse(model) {
        let rownnz = &data.efc_AR_rownnz;
        let rowadr = &data.efc_AR_rowadr;
        let colind = &data.efc_AR_colind;
        let nnz_start = idx(rownnz[start]);
        let adr_start = idx(rowadr[start]);
        let start_i32 = to_i32(start);
        let k = (0..nnz_start)
            .find(|&j| colind[adr_start + j] == start_i32)
            .expect("missing diagonal block in efc_AR");
        for j in 0..n {
            let src = idx(rowadr[start + j]) + k;
            ac[j * n..(j + 1) * n].copy_from_slice(&ar[src..src + n]);
        }
    } else {
        for j in 0..n {
            let src = start + (start + j) * nefc;
            ac[j * n..(j + 1) * n].copy_from_slice(&ar[src..src + n]);
        }
    }

    if flg_sub_r {
        let r_vec = &data.efc_R;
        for j in 0..n {
            let d_slot = &mut ac[j * (n + 1)];
            *d_slot -= r_vec[start + j];
            *d_slot = mju_max(1e-10, *d_slot);
        }
    }
}

fn residual(
    model: &MjModel,
    data: &MjData,
    force: &[Real],
    res: &mut [Real],
    i: usize,
    dim: usize,
    flg_sub_r: bool,
) {
    let nefc = idx(data.nefc);

    if is_sparse(model) {
        let ar = &data.efc_AR;
        let b = &data.efc_b;
        let rowadr = &data.efc_AR_rowadr;
        let rownnz = &data.efc_AR_rownnz;
        let colind = &data.efc_AR_colind;
        let rowsuper = &data.efc_J_rowsuper;

        let mut j = 0_usize;
        while j + 3 <= dim && i + j < rowsuper.len() && rowsuper[i + j] >= 2 {
            let a0 = idx(rowadr[i + j]);
            let a1 = idx(rowadr[i + j + 1]);
            let a2 = idx(rowadr[i + j + 2]);
            let nnz = idx(rownnz[i + j]);
            let [d0, d1, d2] = dot_sparse_x3(
                &ar[a0..a0 + nnz],
                &ar[a1..a1 + nnz],
                &ar[a2..a2 + nnz],
                force,
                nnz,
                &colind[a0..a0 + nnz],
            );
            res[j] = b[i + j] + d0;
            res[j + 1] = b[i + j + 1] + d1;
            res[j + 2] = b[i + j + 2] + d2;
            j += 3;
        }

        while j < dim {
            let adr = idx(rowadr[i + j]);
            let nnz = idx(rownnz[i + j]);
            res[j] =
                b[i + j] + dot_sparse(&ar[adr..adr + nnz], force, nnz, &colind[adr..adr + nnz]);
            j += 1;
        }
    } else {
        let ar = &data.efc_AR;
        let b = &data.efc_b;

        let mut j = 0_usize;
        while j + 3 <= dim {
            let base = (i + j) * nefc;
            let [d0, d1, d2] = dot_x3(
                &ar[base..base + nefc],
                &ar[base + nefc..base + 2 * nefc],
                &ar[base + 2 * nefc..base + 3 * nefc],
                force,
                nefc,
            );
            res[j] = b[i + j] + d0;
            res[j + 1] = b[i + j + 1] + d1;
            res[j + 2] = b[i + j + 2] + d2;
            j += 3;
        }

        while j < dim {
            let base = (i + j) * nefc;
            res[j] = b[i + j] + dot(&ar[base..base + nefc], &force[..nefc]);
            j += 1;
        }
    }

    if flg_sub_r {
        for j in 0..dim {
            res[j] -= data.efc_R[i + j] * force[i + j];
        }
    }
}

#[inline]
fn cost_change3(a: &[Real; 9], force: &mut [Real], oldforce: &[Real; 3], res: &[Real; 3]) -> Real {
    let delta = [
        force[0] - oldforce[0],
        force[1] - oldforce[1],
        force[2] - oldforce[2],
    ];
    let mut vmv: Real = 0.0;
    vmv += delta[0] * dot3(&[a[0], a[1], a[2]], &delta);
    vmv += delta[1] * dot3(&[a[3], a[4], a[5]], &delta);
    vmv += delta[2] * dot3(&[a[6], a[7], a[8]], &delta);
    let mut change = vmv / 2.0 + dot3(&delta, res);

    if change > 1e-10 {
        force[..3].copy_from_slice(oldforce);
        change = 0.0;
    }
    change
}

fn cost_change(
    a: &[Real],
    force: &mut [Real],
    oldforce: &[Real],
    res: &[Real],
    dim: usize,
) -> Real {
    if dim == 3 {
        let a9: [Real; 9] = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]];
        let old3: [Real; 3] = [oldforce[0], oldforce[1], oldforce[2]];
        let res3: [Real; 3] = [res[0], res[1], res[2]];
        return cost_change3(&a9, force, &old3, &res3);
    }

    let mut change = if dim == 1 {
        let delta = force[0] - oldforce[0];
        delta * delta * a[0] / 2.0 + delta * res[0]
    } else if dim == 2 {
        let delta = [force[0] - oldforce[0], force[1] - oldforce[1]];
        let mut vmv: Real = 0.0;
        vmv += delta[0] * dot2(&a[0..2], &delta);
        vmv += delta[1] * dot2(&a[2..4], &delta);
        vmv / 2.0 + dot2(&delta, &res[0..2])
    } else {
        let mut delta = [0.0 as Real; 6];
        sub(&mut delta[..dim], &force[..dim], &oldforce[..dim]);
        mul_vec_mat_vec(&delta[..dim], a, &delta[..dim], dim) / 2.0
            + dot(&delta[..dim], &res[..dim])
    };

    if change > 1e-10 {
        if dim == 1 {
            force[0] = oldforce[0];
        } else if dim == 2 {
            copy2(force, oldforce);
        } else {
            copy(&mut force[..dim], &oldforce[..dim]);
        }
        change = 0.0;
    }
    change
}

struct Pcg32State {
    state: u64,
    inc: u64,
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn pcg32_next(rng: &mut Pcg32State) -> u32 {
    let oldstate = rng.state;
    rng.state = oldstate
        .wrapping_mul(6_364_136_223_846_793_005_u64)
        .wrapping_add(rng.inc | 1);
    let xorshifted = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
    let rot = (oldstate >> 59) as u32;
    (xorshifted >> rot) | (xorshifted << (rot.wrapping_neg() & 31))
}

#[allow(clippy::cast_possible_truncation)]
fn shuffle_int(array: &mut [i32], n: usize, rng: &mut Pcg32State) {
    if n <= 1 {
        return;
    }
    for i in (1..n).rev() {
        let bound = (i + 1) as u32;
        let j = (pcg32_next(rng) % bound) as usize;
        array.swap(i, j);
    }
}

#[inline]
#[allow(clippy::float_cmp)]
fn elliptic_state3(f: &[Real], con: &MjContact) -> i32 {
    let fn_val = f[0];
    let mut f1 = f[1];
    let mut f2 = f[2];

    if fn_val == 0.0 && f1 == 0.0 && f2 == 0.0 {
        return ConstraintState::Satisfied as i32;
    }

    let mu = con.mu;
    let fric0 = con.friction[0];
    let fric1 = con.friction[1];

    if mu == 1.0 && fric0 == 1.0 && fric1 == 1.0 {
        let t = (f1 * f1 + f2 * f2).sqrt();
        if fn_val >= t {
            return ConstraintState::Satisfied as i32;
        }
        if fn_val + t <= 0.0 {
            return ConstraintState::Quadratic as i32;
        }
        return ConstraintState::Cone as i32;
    }

    let n_val = fn_val / mu;
    f1 /= fric0;
    f2 /= fric1;
    let t = (f1 * f1 + f2 * f2).sqrt();

    if mu * n_val >= t {
        return ConstraintState::Satisfied as i32;
    }
    if n_val + mu * t <= 0.0 {
        return ConstraintState::Quadratic as i32;
    }
    ConstraintState::Cone as i32
}

fn dual_state_impl(
    data: &MjData,
    force: &[Real],
    state: &mut [i32],
    ne: usize,
    nf: usize,
    nefc: usize,
    efclist: Option<&[i32]>,
    has_elliptic: bool,
    nchange_out: Option<&mut i32>,
) -> i32 {
    let floss = &data.efc_frictionloss;
    let count_change = nchange_out.is_some();
    let mut nchange = 0_i32;
    let mut nactive = to_i32(ne + nf);

    let quad_i32 = ConstraintState::Quadratic as i32;
    let sat_i32 = ConstraintState::Satisfied as i32;
    let lpos_i32 = ConstraintState::LinearPos as i32;
    let lneg_i32 = ConstraintState::LinearNeg as i32;
    let cone_i32 = ConstraintState::Cone as i32;
    let ell_type = ConstraintType::ContactElliptic as i32;

    for c in 0..ne {
        let i = efclist.map_or(c, |el| idx(el[c]));
        if count_change {
            nchange += i32::from(state[i] != quad_i32);
        }
        state[i] = quad_i32;
    }

    for c in ne..(ne + nf) {
        let i = efclist.map_or(c, |el| idx(el[c]));
        let fi = force[i];
        let result = if fi <= -floss[i] {
            lpos_i32
        } else if fi >= floss[i] {
            lneg_i32
        } else {
            quad_i32
        };
        if count_change {
            nchange += i32::from(state[i] != result);
        }
        state[i] = result;
    }

    let efc_type = &data.efc_type;
    let efc_id = &data.efc_id;
    if has_elliptic {
        let mut c = ne + nf;
        while c < nefc {
            let i = efclist.map_or(c, |el| idx(el[c]));
            #[allow(clippy::if_not_else)]
            if efc_type[i] != ell_type {
                let active = force[i] > 0.0;
                let result = if active { quad_i32 } else { sat_i32 };
                nactive += i32::from(active);
                if count_change {
                    nchange += i32::from(state[i] != result);
                }
                state[i] = result;
                c += 1;
            } else {
                let con = &data.contact[idx(efc_id[i])];
                let dim = idx(con.dim);
                let fblk = &force[i..i + dim];
                if dim == 3 {
                    let result = elliptic_state3(fblk, con);
                    if result != sat_i32 {
                        nactive += 3;
                    }
                    if count_change {
                        nchange += i32::from(state[i] != result)
                            + i32::from(state[i + 1] != result)
                            + i32::from(state[i + 2] != result);
                    }
                    state[i] = result;
                    state[i + 1] = result;
                    state[i + 2] = result;
                    c += 3;
                } else {
                    let mu = con.mu;
                    let mut f = [0.0 as Real; 6];
                    f[0] = fblk[0] / mu;
                    for j in 1..dim {
                        f[j] = fblk[j] / con.friction[j - 1];
                    }
                    let n_val = f[0];
                    let t_val = if dim == 4 {
                        norm3(&[f[1], f[2], f[3]])
                    } else {
                        norm(&f[1..dim])
                    };

                    let result = if mu * n_val >= t_val {
                        sat_i32
                    } else if n_val + mu * t_val <= 0.0 {
                        nactive += to_i32(dim);
                        quad_i32
                    } else {
                        nactive += to_i32(dim);
                        cone_i32
                    };

                    for j in 0..dim {
                        if count_change {
                            nchange += i32::from(state[i + j] != result);
                        }
                        state[i + j] = result;
                    }
                    c += dim;
                }
            }
        }
    } else {
        for c in (ne + nf)..nefc {
            let i = efclist.map_or(c, |el| idx(el[c]));
            let active = force[i] > 0.0;
            let result = if active { quad_i32 } else { sat_i32 };
            nactive += i32::from(active);
            if count_change {
                nchange += i32::from(state[i] != result);
            }
            state[i] = result;
        }
    }

    if let Some(out) = nchange_out {
        *out = nchange;
    }
    nactive
}

#[allow(clippy::float_cmp)]
fn project_ellipsoid(friction: &mut [Real], normal: Real, mu: &[Real], dim: usize, feasible: bool) {
    if dim == 3 {
        let (f0, f1) = (friction[0], friction[1]);
        let (m0, m1) = (mu[0], mu[1]);
        let s = if m0 == 1.0 && m1 == 1.0 {
            f0 * f0 + f1 * f1
        } else {
            f0 * f0 / (m0 * m0) + f1 * f1 / (m1 * m1)
        };
        let normal2 = normal * normal;
        if !feasible || s > normal2 {
            let scl_val = (normal2 / mju_max(MJ_MINVAL, s)).sqrt();
            friction[0] = f0 * scl_val;
            friction[1] = f1 * scl_val;
        }
        return;
    }

    let mut s: Real = 0.0;
    for j in 0..(dim - 1) {
        s += friction[j] * friction[j] / (mu[j] * mu[j]);
    }
    let normal2 = normal * normal;
    if !feasible || s > normal2 {
        let scl_val = (normal2 / mju_max(MJ_MINVAL, s)).sqrt();
        for slot in &mut friction[..(dim - 1)] {
            *slot *= scl_val;
        }
    }
}

fn solve_qcqp(force: &mut [Real], i: usize, dim: usize, ac: &[Real], bc: &[Real], mu: &[Real]) {
    let mut v = [0.0 as Real; 6];
    let normal = force[i];
    let flg_active = if dim == 3 {
        let mut v2 = [0.0 as Real; 2];
        let ac4 = [ac[0], ac[1], ac[2], ac[3]];
        let bc2 = [bc[0], bc[1]];
        let mu2 = [mu[0], mu[1]];
        let act = qcqp2(&mut v2, &ac4, &bc2, &mu2, normal);
        v[0] = v2[0];
        v[1] = v2[1];
        act
    } else if dim == 4 {
        let mut v3 = [0.0 as Real; 3];
        let ac9 = [
            ac[0], ac[1], ac[2], ac[3], ac[4], ac[5], ac[6], ac[7], ac[8],
        ];
        let bc3 = [bc[0], bc[1], bc[2]];
        let mu3 = [mu[0], mu[1], mu[2]];
        let act = qcqp3(&mut v3, &ac9, &bc3, &mu3, normal);
        v[0] = v3[0];
        v[1] = v3[1];
        v[2] = v3[2];
        act
    } else {
        qcqp(
            &mut v[..(dim - 1)],
            &ac[..(dim - 1) * (dim - 1)],
            &bc[..(dim - 1)],
            &mu[..(dim - 1)],
            normal,
            dim - 1,
        )
        .unwrap_or(false)
    };

    if flg_active {
        project_ellipsoid(&mut v[..(dim - 1)], normal, mu, dim, false);
    }

    if dim == 3 {
        copy2(&mut force[i + 1..i + 3], &v[..2]);
    } else {
        copy(&mut force[i + 1..i + dim], &v[..(dim - 1)]);
    }
}

fn project_cone(force: &mut [Real], mu: Option<&[Real]>, dim: usize, ctype: i32) {
    if ctype == (ConstraintType::ContactElliptic as i32) {
        if force[0] < 0.0 {
            if dim == 3 {
                force[0] = 0.0;
                force[1] = 0.0;
                force[2] = 0.0;
            } else {
                zero(&mut force[..dim]);
            }
        } else if let Some(mu) = mu {
            let f0 = force[0];
            project_ellipsoid(&mut force[1..dim], f0, mu, dim, true);
        }
    } else if force[0] < 0.0 {
        force[0] = 0.0;
    }
}

/// Resolve island `DoF` index `i` to global `DoF` index, handling single-island identity fallback.
#[inline]
fn island_dof_to_global(model: &MjModel, data: &MjData, island: usize, i: usize) -> usize {
    let model_nv = mjsize_usize(model.nv);
    if data.nisland == 1 && idx(data.nidof) == model_nv {
        return i;
    }
    let idofadr = idx(data.island_idofadr[island]);
    idx(data.map_idof2dof[idofadr + i])
}

/// Inverse trace of the inertia matrix over all `DoFs` (`island < 0`) or one island (`inertiaScale`).
fn inertia_scale(model: &MjModel, data: &MjData, island: i32) -> Real {
    let nv = if island < 0 {
        mjsize_usize(model.nv)
    } else {
        idx(data.island_nv[idx(island)])
    };
    let mut trace: Real = 0.0;
    if island < 0 {
        for dof in 0..nv {
            let diag_adr = idx(model.M_rowadr[dof] + model.M_rownnz[dof]) - 1;
            trace += data.M[diag_adr];
        }
    } else {
        let isl = idx(island);
        for i in 0..nv {
            let dof = island_dof_to_global(model, data, isl, i);
            let diag_adr = idx(model.M_rowadr[dof] + model.M_rownnz[dof]) - 1;
            trace += data.M[diag_adr];
        }
    }
    1.0 / mju_max(MJ_MINVAL, trace)
}

/// Mirror C `mj_island`'s `single_efc` pointer aliasing (`d->iefc_force = d->efc_force` when
/// `nisland == 1`) after a dual island solve (`sol_pgs_island` / `sol_noslip_island`).
///
/// In MuJoCo C (`src/engine/engine_island.c`), `iefc_state` is never aliased to `efc_state` and
/// dual solvers (`mj_solPGS_island`, `mj_solNoSlip_island`) only write `d->efc_force` and
/// `d->efc_state` — never `d->iefc_state`.
fn sync_single_island_dual_force(data: &mut MjData, iefcadr: usize, nefc: usize) {
    if data.nisland == 1
        && data.iefc_force.len() >= iefcadr + nefc
        && data.efc_force.len() >= iefcadr + nefc
    {
        data.iefc_force[iefcadr..iefcadr + nefc]
            .copy_from_slice(&data.efc_force[iefcadr..iefcadr + nefc]);
    }
}

// ------------------------------ Dual PGS Solver ------------------------------

#[inline]
fn pgs_scalar_cost_change(
    f_slot: &mut Real,
    oldf: Real,
    newf: Real,
    res0: Real,
    diag: Real,
) -> Real {
    *f_slot = newf;
    let delta = newf - oldf;
    let change = delta * delta * diag / 2.0 + delta * res0;
    if change > 1e-10 {
        *f_slot = oldf;
        return 0.0;
    }
    -change
}

#[inline]
fn pgs_scalar_step(
    f_slot: &mut Real,
    res0: Real,
    inv: Real,
    diag: Real,
    c: usize,
    ne: usize,
    nenf: usize,
    floss: &[Real],
    i: usize,
) -> Real {
    let oldf = *f_slot;
    let mut newf = oldf - res0 * inv;
    if c >= nenf {
        if newf < 0.0 {
            newf = 0.0;
        }
    } else if c >= ne {
        let fl = floss[i];
        if newf < -fl {
            newf = -fl;
        } else if newf > fl {
            newf = fl;
        }
    }
    pgs_scalar_cost_change(f_slot, oldf, newf, res0, diag)
}

#[inline]
fn pgs_ineq_step(f_slot: &mut Real, res0: Real, inv: Real, diag: Real) -> Real {
    let oldf = *f_slot;
    let mut newf = oldf - res0 * inv;
    if newf < 0.0 {
        newf = 0.0;
    }
    pgs_scalar_cost_change(f_slot, oldf, newf, res0, diag)
}

fn pgs_sweep_scalar_sparse(
    data: &MjData,
    force: &mut [Real],
    ar_diag: &[Real],
    blockstart: &[i32],
    efclist: Option<&[i32]>,
    ne: usize,
    nf: usize,
    nblocks: usize,
) -> Real {
    let ar = &data.efc_AR;
    let b = &data.efc_b;
    let floss = &data.efc_frictionloss;
    let rowadr = &data.efc_AR_rowadr;
    let rownnz = &data.efc_AR_rownnz;
    let colind = &data.efc_AR_colind;
    let nenf = ne + nf;
    let mut improvement: Real = 0.0;

    if nenf == 0 {
        for bi in 0..nblocks {
            let c = idx(blockstart[bi]);
            let i = efclist.map_or(c, |el| idx(el[c]));
            let adr = idx(rowadr[i]);
            let nnz = idx(rownnz[i]);
            let res0 = b[i] + dot_sparse(&ar[adr..adr + nnz], force, nnz, &colind[adr..adr + nnz]);
            improvement += pgs_ineq_step(&mut force[i], res0, ar_diag[2 * c], ar_diag[2 * c + 1]);
        }
    } else {
        for bi in 0..nblocks {
            let c = idx(blockstart[bi]);
            let i = efclist.map_or(c, |el| idx(el[c]));
            let adr = idx(rowadr[i]);
            let nnz = idx(rownnz[i]);
            let res0 = b[i] + dot_sparse(&ar[adr..adr + nnz], force, nnz, &colind[adr..adr + nnz]);
            improvement += pgs_scalar_step(
                &mut force[i],
                res0,
                ar_diag[2 * c],
                ar_diag[2 * c + 1],
                c,
                ne,
                nenf,
                floss,
                i,
            );
        }
    }
    improvement
}

fn pgs_sweep_scalar_dense(
    data: &MjData,
    force: &mut [Real],
    ar_diag: &[Real],
    blockstart: &[i32],
    efclist: Option<&[i32]>,
    ne: usize,
    nf: usize,
    nblocks: usize,
) -> Real {
    let ar = &data.efc_AR;
    let b = &data.efc_b;
    let floss = &data.efc_frictionloss;
    let d_nefc = idx(data.nefc);
    let nenf = ne + nf;
    let mut improvement: Real = 0.0;

    if nenf == 0 {
        for bi in 0..nblocks {
            let c = idx(blockstart[bi]);
            let i = efclist.map_or(c, |el| idx(el[c]));
            let res0 = b[i] + dot(&ar[i * d_nefc..(i + 1) * d_nefc], &force[..d_nefc]);
            improvement += pgs_ineq_step(&mut force[i], res0, ar_diag[2 * c], ar_diag[2 * c + 1]);
        }
    } else {
        for bi in 0..nblocks {
            let c = idx(blockstart[bi]);
            let i = efclist.map_or(c, |el| idx(el[c]));
            let res0 = b[i] + dot(&ar[i * d_nefc..(i + 1) * d_nefc], &force[..d_nefc]);
            improvement += pgs_scalar_step(
                &mut force[i],
                res0,
                ar_diag[2 * c],
                ar_diag[2 * c + 1],
                c,
                ne,
                nenf,
                floss,
                i,
            );
        }
    }
    improvement
}

#[inline]
fn pgs_update_elliptic3(
    fblk: &mut [Real],
    res: &[Real; 3],
    athis: &[Real; 9],
    arinv: Real,
    mu: &[Real; 5],
) -> Real {
    let oldforce = [fblk[0], fblk[1], fblk[2]];

    if fblk[0] < MJ_MINVAL {
        fblk[0] -= res[0] * arinv;
        if fblk[0] < 0.0 {
            fblk[0] = 0.0;
        }
        zero2(&mut fblk[1..3]);
    } else {
        let v = [fblk[0], fblk[1], fblk[2]];
        let v1 = mul_mat_vec3(athis, &v);
        let denom = dot3(&v, &v1);
        if denom >= MJ_MINVAL {
            let mut x = -dot3(&v, res) / denom;
            if fblk[0] + x * v[0] < 0.0 {
                x = -1.0;
            }
            fblk[0] += x * v[0];
            fblk[1] += x * v[1];
            fblk[2] += x * v[2];
        }
    }

    let df0 = fblk[0] - oldforce[0];
    let ac = [athis[4], athis[5], athis[7], athis[8]];
    let bc = [
        (res[1] - dot2(&ac[0..2], &oldforce[1..3])) + athis[3] * df0,
        (res[2] - dot2(&ac[2..4], &oldforce[1..3])) + athis[6] * df0,
    ];

    if fblk[0] < MJ_MINVAL {
        zero2(&mut fblk[1..3]);
    } else {
        let mut v = [0.0 as Real; 2];
        let mu2 = [mu[0], mu[1]];
        if qcqp2(&mut v, &ac, &bc, &mu2, fblk[0]) {
            project_ellipsoid(&mut v, fblk[0], mu, 3, false);
        }
        copy2(&mut fblk[1..3], &v);
    }

    -cost_change3(athis, fblk, &oldforce, res)
}

fn pgs_update_elliptic_general(
    model: &MjModel,
    data: &MjData,
    force: &mut [Real],
    i: usize,
    dim: usize,
    diagoff: usize,
    arinv: Real,
    mu: &[Real; 5],
) -> Real {
    let ar = &data.efc_AR;
    let rowadr = &data.efc_AR_rowadr;
    let d_nefc = idx(data.nefc);
    let mut res = [0.0 as Real; 6];
    let mut oldforce = [0.0 as Real; 6];
    let mut athis = [0.0 as Real; 36];

    residual(model, data, force, &mut res, i, dim, false);
    copy(&mut oldforce[..dim], &force[i..i + dim]);

    if is_sparse(model) {
        for j in 0..dim {
            let src = idx(rowadr[i + j]) + diagoff;
            copy(&mut athis[j * dim..(j + 1) * dim], &ar[src..src + dim]);
        }
    } else {
        for j in 0..dim {
            let src = i + (i + j) * d_nefc;
            copy(&mut athis[j * dim..(j + 1) * dim], &ar[src..src + dim]);
        }
    }

    let fblk = &mut force[i..i + dim];
    if fblk[0] < MJ_MINVAL {
        fblk[0] -= res[0] * arinv;
        if fblk[0] < 0.0 {
            fblk[0] = 0.0;
        }
        zero(&mut fblk[1..dim]);
    } else {
        let mut v = [0.0 as Real; 6];
        let mut v1 = [0.0 as Real; 6];
        copy(&mut v[..dim], fblk);
        mul_mat_vec(&mut v1[..dim], &athis[..dim * dim], &v[..dim], dim, dim);
        let denom = dot(&v[..dim], &v1[..dim]);
        if denom >= MJ_MINVAL {
            let mut x = -dot(&v[..dim], &res[..dim]) / denom;
            if fblk[0] + x * v[0] < 0.0 {
                x = -1.0;
            }
            for j in 0..dim {
                fblk[j] += x * v[j];
            }
        }
    }

    let mut bc = [0.0 as Real; 5];
    let mut ac = [0.0 as Real; 25];
    copy(&mut bc[..(dim - 1)], &res[1..dim]);
    for j in 0..(dim - 1) {
        let dst_start = j * (dim - 1);
        let src_start = (j + 1) * dim + 1;
        copy(
            &mut ac[dst_start..dst_start + dim - 1],
            &athis[src_start..src_start + dim - 1],
        );
        bc[j] -= if dim == 4 {
            dot3(
                &[ac[j * 3], ac[j * 3 + 1], ac[j * 3 + 2]],
                &[oldforce[1], oldforce[2], oldforce[3]],
            )
        } else {
            dot(&ac[dst_start..dst_start + dim - 1], &oldforce[1..dim])
        };
        bc[j] += athis[(j + 1) * dim] * (fblk[0] - oldforce[0]);
    }

    if fblk[0] < MJ_MINVAL {
        zero(&mut fblk[1..dim]);
    } else {
        solve_qcqp(fblk, 0, dim, &ac, &bc, mu);
    }

    -cost_change(
        &athis[..dim * dim],
        fblk,
        &oldforce[..dim],
        &res[..dim],
        dim,
    )
}

fn pgs_sweep_elliptic_dense(
    model: &MjModel,
    data: &MjData,
    force: &mut [Real],
    ar_diag: &[Real],
    blockstart: &[i32],
    efclist: Option<&[i32]>,
    ne: usize,
    nf: usize,
    nblocks: usize,
) -> Real {
    let ar = &data.efc_AR;
    let b = &data.efc_b;
    let floss = &data.efc_frictionloss;
    let efc_type = &data.efc_type;
    let efc_id = &data.efc_id;
    let d_nefc = idx(data.nefc);
    let nenf = ne + nf;
    let ell_type = ConstraintType::ContactElliptic as i32;
    let mut improvement: Real = 0.0;

    for bi in 0..nblocks {
        let c = idx(blockstart[bi]);
        let i = efclist.map_or(c, |el| idx(el[c]));

        if efc_type[i] != ell_type {
            let res0 = b[i] + dot(&ar[i * d_nefc..(i + 1) * d_nefc], &force[..d_nefc]);
            improvement += pgs_scalar_step(
                &mut force[i],
                res0,
                ar_diag[2 * c],
                ar_diag[2 * c + 1],
                c,
                ne,
                nenf,
                floss,
                i,
            );
            continue;
        }

        let con = &data.contact[idx(efc_id[i])];
        let dim = idx(con.dim);
        let mu = &con.friction;

        if dim == 3 {
            let row0 = &ar[i * d_nefc..(i + 1) * d_nefc];
            let row1 = &ar[(i + 1) * d_nefc..(i + 2) * d_nefc];
            let row2 = &ar[(i + 2) * d_nefc..(i + 3) * d_nefc];
            let [d0, d1, d2] = dot_x3(row0, row1, row2, force, d_nefc);
            let res = [b[i] + d0, b[i + 1] + d1, b[i + 2] + d2];
            let athis = [
                row0[i],
                row0[i + 1],
                row0[i + 2],
                row1[i],
                row1[i + 1],
                row1[i + 2],
                row2[i],
                row2[i + 1],
                row2[i + 2],
            ];
            improvement +=
                pgs_update_elliptic3(&mut force[i..i + 3], &res, &athis, ar_diag[2 * c], mu);
        } else {
            improvement +=
                pgs_update_elliptic_general(model, data, force, i, dim, 0, ar_diag[2 * c], mu);
        }
    }
    improvement
}

fn pgs_sweep_elliptic_sparse(
    model: &MjModel,
    data: &MjData,
    force: &mut [Real],
    ar_diag: &[Real],
    ar_diagoff: &[i32],
    blockstart: &[i32],
    efclist: Option<&[i32]>,
    ne: usize,
    nf: usize,
    nblocks: usize,
) -> Real {
    let ar = &data.efc_AR;
    let b = &data.efc_b;
    let floss = &data.efc_frictionloss;
    let rowadr = &data.efc_AR_rowadr;
    let rownnz = &data.efc_AR_rownnz;
    let colind = &data.efc_AR_colind;
    let rowsuper = &data.efc_J_rowsuper;
    let efc_type = &data.efc_type;
    let efc_id = &data.efc_id;
    let nenf = ne + nf;
    let ell_type = ConstraintType::ContactElliptic as i32;
    let mut improvement: Real = 0.0;

    for bi in 0..nblocks {
        let c = idx(blockstart[bi]);
        let i = efclist.map_or(c, |el| idx(el[c]));

        if efc_type[i] != ell_type {
            let adr = idx(rowadr[i]);
            let nnz = idx(rownnz[i]);
            let res0 = b[i] + dot_sparse(&ar[adr..adr + nnz], force, nnz, &colind[adr..adr + nnz]);
            improvement += pgs_scalar_step(
                &mut force[i],
                res0,
                ar_diag[2 * c],
                ar_diag[2 * c + 1],
                c,
                ne,
                nenf,
                floss,
                i,
            );
            continue;
        }

        let con = &data.contact[idx(efc_id[i])];
        let dim = idx(con.dim);
        let mu = &con.friction;
        let diagoff = idx(ar_diagoff[c]);

        if dim == 3 {
            let a0 = idx(rowadr[i]);
            let a1 = idx(rowadr[i + 1]);
            let a2 = idx(rowadr[i + 2]);
            let res = if i < rowsuper.len() && rowsuper[i] >= 2 {
                let nnz = idx(rownnz[i]);
                let [d0, d1, d2] = dot_sparse_x3(
                    &ar[a0..a0 + nnz],
                    &ar[a1..a1 + nnz],
                    &ar[a2..a2 + nnz],
                    force,
                    nnz,
                    &colind[a0..a0 + nnz],
                );
                [b[i] + d0, b[i + 1] + d1, b[i + 2] + d2]
            } else {
                let n0 = idx(rownnz[i]);
                let n1 = idx(rownnz[i + 1]);
                let n2 = idx(rownnz[i + 2]);
                [
                    b[i] + dot_sparse(&ar[a0..a0 + n0], force, n0, &colind[a0..a0 + n0]),
                    b[i + 1] + dot_sparse(&ar[a1..a1 + n1], force, n1, &colind[a1..a1 + n1]),
                    b[i + 2] + dot_sparse(&ar[a2..a2 + n2], force, n2, &colind[a2..a2 + n2]),
                ]
            };

            let athis = [
                ar[a0 + diagoff],
                ar[a0 + diagoff + 1],
                ar[a0 + diagoff + 2],
                ar[a1 + diagoff],
                ar[a1 + diagoff + 1],
                ar[a1 + diagoff + 2],
                ar[a2 + diagoff],
                ar[a2 + diagoff + 1],
                ar[a2 + diagoff + 2],
            ];
            improvement +=
                pgs_update_elliptic3(&mut force[i..i + 3], &res, &athis, ar_diag[2 * c], mu);
        } else {
            improvement += pgs_update_elliptic_general(
                model,
                data,
                force,
                i,
                dim,
                diagoff,
                ar_diag[2 * c],
                mu,
            );
        }
    }
    improvement
}

#[inline]
fn pgs_nesterov_eq(
    force: &mut [Real],
    fprev: &mut [Real],
    fmom: &mut [Real],
    efclist: Option<&[i32]>,
    beta: Real,
    ne: usize,
) {
    if let Some(el) = efclist {
        for c in 0..ne {
            let i = idx(el[c]);
            let fs = force[i];
            let fn_val = fs + beta * (fs - fprev[c]);
            fprev[c] = fs;
            force[i] = fn_val;
            fmom[c] = fn_val;
        }
    } else {
        for c in 0..ne {
            let fs = force[c];
            let fn_val = fs + beta * (fs - fprev[c]);
            fprev[c] = fs;
            force[c] = fn_val;
            fmom[c] = fn_val;
        }
    }
}

#[inline]
fn pgs_nesterov_floss(
    force: &mut [Real],
    fprev: &mut [Real],
    fmom: &mut [Real],
    floss: &[Real],
    efclist: Option<&[i32]>,
    beta: Real,
    ne: usize,
    nenf: usize,
) {
    if let Some(el) = efclist {
        for c in ne..nenf {
            let i = idx(el[c]);
            let fs = force[i];
            let fn_val = mju_clip(fs + beta * (fs - fprev[c]), -floss[i], floss[i]);
            fprev[c] = fs;
            force[i] = fn_val;
            fmom[c] = fn_val;
        }
    } else {
        for c in ne..nenf {
            let fs = force[c];
            let fn_val = mju_clip(fs + beta * (fs - fprev[c]), -floss[c], floss[c]);
            fprev[c] = fs;
            force[c] = fn_val;
            fmom[c] = fn_val;
        }
    }
}

#[inline]
fn pgs_nesterov_ineq(
    force: &mut [Real],
    fprev: &mut [Real],
    fmom: &mut [Real],
    efclist: Option<&[i32]>,
    beta: Real,
    nenf: usize,
    nefc: usize,
) {
    if let Some(el) = efclist {
        for c in nenf..nefc {
            let i = idx(el[c]);
            let fs = force[i];
            let mut fn_val = fs + beta * (fs - fprev[c]);
            if fn_val < 0.0 {
                fn_val = 0.0;
            }
            fprev[c] = fs;
            force[i] = fn_val;
            fmom[c] = fn_val;
        }
    } else {
        for c in nenf..nefc {
            let fs = force[c];
            let mut fn_val = fs + beta * (fs - fprev[c]);
            if fn_val < 0.0 {
                fn_val = 0.0;
            }
            fprev[c] = fs;
            force[c] = fn_val;
            fmom[c] = fn_val;
        }
    }
}

#[inline]
fn pgs_nesterov_ell(
    force: &mut [Real],
    fprev: &mut [Real],
    efclist: Option<&[i32]>,
    beta: Real,
    nefc: usize,
) {
    if let Some(el) = efclist {
        for c in 0..nefc {
            let i = idx(el[c]);
            let fs = force[i];
            force[i] = fs + beta * (fs - fprev[c]);
            fprev[c] = fs;
        }
    } else {
        for c in 0..nefc {
            let fs = force[c];
            force[c] = fs + beta * (fs - fprev[c]);
            fprev[c] = fs;
        }
    }
}

/// Reusable scratch buffers for the dual Projected Gauss-Seidel (`PGS`) solver.
#[derive(Default)]
struct PgsScratch {
    ar_diag: Vec<Real>,
    blockstart: Vec<i32>,
    ar_diagoff: Vec<i32>,
    force_prev: Vec<Real>,
    force_momentum: Vec<Real>,
}

fn sol_pgs_core(
    model: &MjModel,
    data: &mut MjData,
    island: i32,
    ne: usize,
    nf: usize,
    nefc: usize,
    efclist_in: Option<&[i32]>,
    maxiter: i32,
    pgs: &mut PgsScratch,
) {
    let sparse = is_sparse(model);

    let efclist = efclist_in.and_then(|el| {
        let is_identity = (0..nefc).all(|c| idx(el[c]) == c);
        if is_identity { None } else { Some(el) }
    });

    let mark = data.arena.mark_stack();
    record_stack_alloc::<Real>(data, 2 * nefc);
    record_stack_alloc::<i32>(data, nefc);

    reuse_zero(&mut pgs.ar_diag, 2 * nefc);
    reuse_zero(&mut pgs.blockstart, nefc);
    let blockstart = pgs.blockstart.as_mut_slice();

    let mut nblocks = 0_usize;
    let mut has_elliptic = false;
    let ell_type = ConstraintType::ContactElliptic as i32;
    let mut c_cur = 0_usize;
    while c_cur < nefc {
        blockstart[nblocks] = to_i32(c_cur);
        nblocks += 1;
        let i = efclist.map_or(c_cur, |el| idx(el[c_cur]));
        if data.efc_type[i] == ell_type {
            has_elliptic = true;
            c_cur += idx(data.contact[idx(data.efc_id[i])].dim);
        } else {
            c_cur += 1;
        }
    }

    if sparse && has_elliptic {
        record_stack_alloc::<i32>(data, nefc);
        reuse_zero(&mut pgs.ar_diagoff, nefc);
    } else {
        pgs.ar_diagoff.clear();
    }

    record_stack_alloc::<Real>(data, nefc);
    record_stack_alloc::<Real>(data, nefc);
    reuse_zero(&mut pgs.force_prev, nefc);
    reuse_zero(&mut pgs.force_momentum, nefc);
    let force_prev = pgs.force_prev.as_mut_slice();
    let force_momentum = pgs.force_momentum.as_mut_slice();

    let mut force = core::mem::take(&mut data.efc_force);
    let mut state = core::mem::take(&mut data.efc_state);

    gather_real(force_prev, &force, efclist, nefc);

    let island_stat = usize::try_from(island.max(0)).unwrap_or(0);
    let record_stats = island < to_i32(MJ_NISLAND);
    let scale = inertia_scale(model, data, island);

    ar_diag_inv(
        model,
        data,
        pgs.ar_diag.as_mut_slice(),
        true,
        if sparse && has_elliptic {
            Some(pgs.ar_diagoff.as_mut_slice())
        } else {
            None
        },
        nefc,
        efclist,
        false,
    );
    let ar_diag = pgs.ar_diag.as_slice();
    let ar_diagoff = pgs.ar_diagoff.as_slice();

    if record_stats {
        let _ = dual_state_impl(
            data,
            &force,
            &mut state,
            ne,
            nf,
            nefc,
            efclist,
            has_elliptic,
            None,
        );
    }

    let mut rng = Pcg32State { state: 0, inc: 1 };
    let _ = pcg32_next(&mut rng);

    let maxiter_u = usize::try_from(maxiter.max(0)).unwrap_or(0);
    let mut iter = 0_usize;
    let mut nesterov_k = 0_i32;
    let nenf = ne + nf;

    while iter < maxiter_u {
        let beta: Real = if iter > 0 {
            i32_to_real(nesterov_k - 1) / i32_to_real(nesterov_k + 2)
        } else {
            0.0
        };

        if beta > 0.0 {
            if has_elliptic {
                pgs_nesterov_ell(&mut force, force_prev, efclist, beta, nefc);
                for c in ne..nenf {
                    let i = efclist.map_or(c, |el| idx(el[c]));
                    let fl = data.efc_frictionloss[i];
                    force[i] = mju_clip(force[i], -fl, fl);
                }
                let mut c = nenf;
                while c < nefc {
                    let i = efclist.map_or(c, |el| idx(el[c]));
                    let ctype = data.efc_type[i];
                    let (dim, mu_opt): (usize, Option<&[Real]>) = if ctype == ell_type {
                        let con = &data.contact[idx(data.efc_id[i])];
                        (idx(con.dim), Some(&con.friction))
                    } else {
                        (1, None)
                    };
                    project_cone(&mut force[i..i + dim], mu_opt, dim, ctype);
                    c += dim;
                }
                gather_real(force_momentum, &force, efclist, nefc);
            } else {
                pgs_nesterov_eq(&mut force, force_prev, force_momentum, efclist, beta, ne);
                pgs_nesterov_floss(
                    &mut force,
                    force_prev,
                    force_momentum,
                    &data.efc_frictionloss,
                    efclist,
                    beta,
                    ne,
                    nenf,
                );
                pgs_nesterov_ineq(
                    &mut force,
                    force_prev,
                    force_momentum,
                    efclist,
                    beta,
                    nenf,
                    nefc,
                );
            }
        } else {
            gather_real(force_prev, &force, efclist, nefc);
            copy(&mut force_momentum[..nefc], &force_prev[..nefc]);
        }

        shuffle_int(blockstart, nblocks, &mut rng);

        let mut improvement = if !has_elliptic {
            if sparse {
                pgs_sweep_scalar_sparse(
                    data, &mut force, ar_diag, blockstart, efclist, ne, nf, nblocks,
                )
            } else {
                pgs_sweep_scalar_dense(
                    data, &mut force, ar_diag, blockstart, efclist, ne, nf, nblocks,
                )
            }
        } else if sparse {
            pgs_sweep_elliptic_sparse(
                model, data, &mut force, ar_diag, ar_diagoff, blockstart, efclist, ne, nf, nblocks,
            )
        } else {
            pgs_sweep_elliptic_dense(
                model, data, &mut force, ar_diag, blockstart, efclist, ne, nf, nblocks,
            )
        };

        improvement *= scale;
        if record_stats && iter < MJ_NSOLVER {
            let mut nchange = 0_i32;
            let nactive = dual_state_impl(
                data,
                &force,
                &mut state,
                ne,
                nf,
                nefc,
                efclist,
                has_elliptic,
                Some(&mut nchange),
            );
            save_stats(
                data,
                to_i32(island_stat),
                iter,
                improvement,
                0.0,
                0.0,
                nactive,
                nchange,
                0,
                0,
            );
        }

        let mut restart = false;
        if iter > 0 {
            let mut dot_corr_extr: Real = 0.0;
            for c in 0..nefc {
                let i = efclist.map_or(c, |el| idx(el[c]));
                let correction = force[i] - force_momentum[c];
                let extrapolation = force_momentum[c] - force_prev[c];
                dot_corr_extr += correction * extrapolation;
            }
            restart = dot_corr_extr < 0.0;
        }
        if restart {
            nesterov_k = 0;
        } else {
            nesterov_k += 1;
        }

        iter += 1;
        if improvement < model.opt.tolerance {
            break;
        }
    }

    if !record_stats || iter > MJ_NSOLVER {
        let _ = dual_state_impl(
            data,
            &force,
            &mut state,
            ne,
            nf,
            nefc,
            efclist,
            has_elliptic,
            None,
        );
    }

    data.efc_force = force;
    data.efc_state = state;

    if island_stat < MJ_NISLAND {
        data.solver_niter[island_stat] += to_i32(iter);
        if sparse {
            let mut nnz = 0_i32;
            for c in 0..nefc {
                let i = efclist.map_or(c, |el| idx(el[c]));
                nnz += data.efc_AR_rownnz[i];
            }
            data.solver_nnz[island_stat] = nnz;
        } else {
            data.solver_nnz[island_stat] = to_i32(nefc * nefc);
        }
    }

    let _ = data.arena.free_stack(mark);
}

/// Monolithic dual Projected Gauss-Seidel constraint solver (`mj_solPGS`).
///
/// Updates `data.efc_force`, `data.efc_state`, and solver statistics without calling
/// [`dual_finish`].
pub fn sol_pgs(model: &MjModel, data: &mut MjData, maxiter: i32) {
    let ne = usize::try_from(data.ne.max(0)).unwrap_or(0);
    let nf = usize::try_from(data.nf.max(0)).unwrap_or(0);
    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);
    with_slot::<SolverScratch, _>(data, SLOT_SOLVER, |data, sc| {
        sol_pgs_core(model, data, -1, ne, nf, nefc, None, maxiter, &mut sc.pgs);
    });
}

/// Per-island dual Projected Gauss-Seidel constraint solver (`mj_solPGS_island`).
///
/// Updates `data.efc_force` and `data.efc_state` for `island` (and mirrors single-island
/// `iefc_force` aliasing when `data.nisland == 1`).
pub fn sol_pgs_island(model: &MjModel, data: &mut MjData, island: usize, maxiter: i32) {
    let ne = idx(data.island_ne[island]);
    let nf = idx(data.island_nf[island]);
    let nefc = idx(data.island_nefc[island]);
    let iefcadr = idx(data.island_iefcadr[island]);

    with_slot::<SolverScratch, _>(data, SLOT_SOLVER, |data, sc| {
        let efclist_in = if data.nisland == 1 && island == 0 {
            None
        } else {
            reuse_slice(&mut sc.efclist, &data.map_iefc2efc[iefcadr..iefcadr + nefc]);
            Some(sc.efclist.as_slice())
        };
        sol_pgs_core(
            model,
            data,
            to_i32(island),
            ne,
            nf,
            nefc,
            efclist_in,
            maxiter,
            &mut sc.pgs,
        );
    });
    sync_single_island_dual_force(data, iefcadr, nefc);
}

// ------------------------------ Dual NoSlip Solver ------------------------------

fn sol_noslip_core(
    model: &MjModel,
    data: &mut MjData,
    island: i32,
    ne: usize,
    nf: usize,
    nefc: usize,
    efclist: Option<&[i32]>,
    maxiter: i32,
    ar_inv_buf: &mut Vec<Real>,
) {
    let mark = data.arena.mark_stack();
    record_stack_alloc::<Real>(data, nefc);
    reuse_zero(ar_inv_buf, nefc);

    let island_stat = usize::try_from(island.max(0)).unwrap_or(0);
    let scale = inertia_scale(model, data, island);

    ar_diag_inv(
        model,
        data,
        ar_inv_buf.as_mut_slice(),
        false,
        None,
        nefc,
        efclist,
        true,
    );
    let ar_inv = ar_inv_buf.as_slice();

    let mut force = core::mem::take(&mut data.efc_force);
    let mut state = core::mem::take(&mut data.efc_state);

    let _ = dual_state_impl(data, &force, &mut state, ne, nf, nefc, efclist, true, None);

    let maxiter_u = usize::try_from(maxiter.max(0)).unwrap_or(0);
    let mut iter = 0_usize;
    let mut ac = [0.0 as Real; 25];
    let mut bc = [0.0 as Real; 5];
    let mut res = [0.0 as Real; 5];
    let mut oldforce = [0.0 as Real; 5];

    let pyr_type = ConstraintType::ContactPyramidal as i32;
    let ell_type = ConstraintType::ContactElliptic as i32;

    while iter < maxiter_u {
        let mut improvement: Real = 0.0;

        if iter == 0 {
            for c in 0..nefc {
                let i = efclist.map_or(c, |el| idx(el[c]));
                improvement += force[i] * force[i] * data.efc_R[i] / 2.0;
            }
        }

        // Dry friction rows.
        for c in ne..(ne + nf) {
            let i = efclist.map_or(c, |el| idx(el[c]));
            residual(model, data, &force, &mut res, i, 1, true);
            oldforce[0] = force[i];
            force[i] -= res[0] * ar_inv[c];

            let fl = data.efc_frictionloss[i];
            if force[i] < -fl {
                force[i] = -fl;
            } else if force[i] > fl {
                force[i] = fl;
            }

            let delta0 = force[i] - oldforce[0];
            improvement -= delta0 * delta0 / (2.0 * ar_inv[c]) + delta0 * res[0];
        }

        // Contact friction rows.
        let mut c = ne + nf;
        while c < nefc {
            let i = efclist.map_or(c, |el| idx(el[c]));
            let ctype = data.efc_type[i];

            if ctype == pyr_type {
                let dim = idx(data.contact[idx(data.efc_id[i])].dim);
                let mut j = i;
                while j < i + 2 * (dim - 1) {
                    residual(model, data, &force, &mut res, j, 2, true);
                    copy2(&mut oldforce, &force[j..j + 2]);
                    extract_block(model, data, &mut ac, j, 2, true);

                    bc[0] = res[0] - dot2(&ac[0..2], &oldforce[0..2]);
                    bc[1] = res[1] - dot2(&ac[2..4], &oldforce[0..2]);

                    let mid = (force[j] + force[j + 1]) / 2.0;
                    let k1 = ac[0] + ac[3] - ac[1] - ac[2];
                    let k0 = mid * (ac[0] - ac[3]) + bc[0] - bc[1];

                    if k1 < MJ_MINVAL {
                        force[j] = mid;
                        force[j + 1] = mid;
                    } else {
                        let y = -k0 / k1;
                        if y < -mid {
                            force[j] = 0.0;
                            force[j + 1] = 2.0 * mid;
                        } else if y > mid {
                            force[j] = 2.0 * mid;
                            force[j + 1] = 0.0;
                        } else {
                            force[j] = mid + y;
                            force[j + 1] = mid - y;
                        }
                    }

                    improvement -=
                        cost_change(&ac[..4], &mut force[j..j + 2], &oldforce[..2], &res[..2], 2);
                    j += 2;
                }
                c += 2 * (dim - 1);
            } else if ctype == ell_type {
                let con_id = idx(data.efc_id[i]);
                let dim = idx(data.contact[con_id].dim);
                let mu = data.contact[con_id].friction;

                residual(model, data, &force, &mut res, i + 1, dim - 1, true);
                if dim == 3 {
                    copy2(&mut oldforce, &force[i + 1..i + 3]);
                } else {
                    copy(&mut oldforce[..(dim - 1)], &force[i + 1..i + dim]);
                }

                extract_block(model, data, &mut ac, i + 1, dim - 1, true);

                if dim == 3 {
                    bc[0] = res[0] - dot2(&ac[0..2], &oldforce[0..2]);
                    bc[1] = res[1] - dot2(&ac[2..4], &oldforce[0..2]);
                } else {
                    copy(&mut bc[..(dim - 1)], &res[..(dim - 1)]);
                    for j in 0..(dim - 1) {
                        bc[j] -= if dim == 4 {
                            dot3(
                                &[ac[j * 3], ac[j * 3 + 1], ac[j * 3 + 2]],
                                &[oldforce[0], oldforce[1], oldforce[2]],
                            )
                        } else {
                            let start = j * (dim - 1);
                            dot(&ac[start..start + dim - 1], &oldforce[..(dim - 1)])
                        };
                    }
                }

                if force[i] < MJ_MINVAL {
                    if dim == 3 {
                        zero2(&mut force[i + 1..i + 3]);
                    } else {
                        zero(&mut force[i + 1..i + dim]);
                    }
                } else {
                    solve_qcqp(&mut force, i, dim, &ac, &bc, &mu);
                }

                improvement -= cost_change(
                    &ac[..(dim - 1) * (dim - 1)],
                    &mut force[i + 1..i + dim],
                    &oldforce[..(dim - 1)],
                    &res[..(dim - 1)],
                    dim - 1,
                );
                c += dim;
            } else {
                c += 1;
            }
        }

        let mut nchange = 0_i32;
        let nactive = dual_state_impl(
            data,
            &force,
            &mut state,
            ne,
            nf,
            nefc,
            efclist,
            true,
            Some(&mut nchange),
        );

        improvement *= scale;
        if island_stat < MJ_NISLAND {
            let stats_iter =
                iter + usize::try_from(data.solver_niter[island_stat].max(0)).unwrap_or(0);
            save_stats(
                data,
                to_i32(island_stat),
                stats_iter,
                improvement,
                0.0,
                0.0,
                nactive,
                nchange,
                0,
                0,
            );
        }

        iter += 1;
        if improvement < model.opt.noslip_tolerance {
            break;
        }
    }

    data.efc_force = force;
    data.efc_state = state;

    if island_stat < MJ_NISLAND {
        data.solver_niter[island_stat] += to_i32(iter);
    }

    let _ = data.arena.free_stack(mark);
}

/// Monolithic dual `NoSlip` post-processing constraint solver (`mj_solNoSlip`).
///
/// Refines tangential friction forces in `data.efc_force` with zero tangential regularization `R`
/// while holding normal contact forces fixed.
pub fn sol_noslip(model: &MjModel, data: &mut MjData, maxiter: i32) {
    let ne = usize::try_from(data.ne.max(0)).unwrap_or(0);
    let nf = usize::try_from(data.nf.max(0)).unwrap_or(0);
    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);
    with_slot::<SolverScratch, _>(data, SLOT_SOLVER, |data, sc| {
        sol_noslip_core(
            model,
            data,
            -1,
            ne,
            nf,
            nefc,
            None,
            maxiter,
            &mut sc.noslip_ar_inv,
        );
    });
}

/// Per-island dual `NoSlip` post-processing constraint solver (`mj_solNoSlip_island`).
///
/// Refines tangential friction forces in `data.efc_force` and updates `data.efc_state` for
/// `island` (and mirrors single-island `iefc_force` aliasing when `data.nisland == 1`).
pub fn sol_noslip_island(model: &MjModel, data: &mut MjData, island: usize, maxiter: i32) {
    let ne = idx(data.island_ne[island]);
    let nf = idx(data.island_nf[island]);
    let nefc = idx(data.island_nefc[island]);
    let iefcadr = idx(data.island_iefcadr[island]);

    with_slot::<SolverScratch, _>(data, SLOT_SOLVER, |data, sc| {
        let efclist = if data.nisland == 1 && island == 0 {
            None
        } else {
            reuse_slice(&mut sc.efclist, &data.map_iefc2efc[iefcadr..iefcadr + nefc]);
            Some(sc.efclist.as_slice())
        };
        sol_noslip_core(
            model,
            data,
            to_i32(island),
            ne,
            nf,
            nefc,
            efclist,
            maxiter,
            &mut sc.noslip_ar_inv,
        );
    });
    sync_single_island_dual_force(data, iefcadr, nefc);
}

// ------------------------------ Primal Solvers (CG & Newton) ------------------------------

const MJ_MAX_CONE_RUNS: usize = 64;

/// Stride per `efc` row in `PrimalContext::quad` (`>= 4` provides defense-in-depth against
/// `D-ELLIPTIC-CONDIM2` so even a programmatic `condim == 2` contact has `8 >= 7` slots without
/// overlapping adjacent constraints, while 4-wide `dim = 3 / 4 / 6` batches have `48 / 64 / 96`
/// slots covering `36 / 40 / 48` `SoA` entries).
const QUAD_STRIDE: usize = 4;

// SoA offsets within a 4-wide `CONE4` block in `ctx.quad`.
const CONE4_Q0: usize = 0;
const CONE4_Q1: usize = 4;
const CONE4_Q2: usize = 8;
const CONE4_U0: usize = 12;
const CONE4_T0: usize = 16;
const CONE4_DM: usize = 20;
const CONE4_MU: usize = 24;
const CONE4_F0: usize = 28;
const CONE4_F1: usize = 32;

#[derive(Clone, Copy, Default)]
struct ConeRun {
    start: usize,
    end: usize,
    dim: usize,
}

#[derive(Clone, Copy, Default)]
struct PrimalPnt {
    alpha: Real,
    cost: Real,
    deriv: [Real; 2],
}

struct ConeState4 {
    mu: V4,
    dm: V4,
    u0: V4,
    v0: V4,
    t0: V4,
    n_val: V4,
    t_val: V4,
}

struct ConeZones4 {
    top0: Mask4,
    bot0: Mask4,
    mid0: Mask4,
    top: Mask4,
    bot: Mask4,
    mid: Mask4,
}

#[allow(clippy::struct_excessive_bools)]
struct PrimalContext {
    is_sparse: bool,
    is_elliptic: bool,
    island: i32,

    nv: usize,
    ne: usize,
    nf: usize,
    nefc: usize,
    n_j: usize,

    idofadr: usize,
    iefcadr: usize,
    has_qacc_smooth: bool,
    copy_island: bool,
    use_qh_monolithic_island: bool,
    flg_metric: bool,

    efc_cone_start: usize,
    ncone_runs: usize,
    cone_runs: [ConeRun; MJ_MAX_CONE_RUNS],

    // Gathered island inertia & Jacobian matrices (populated only when `copy_island` is true).
    isl_m_rownnz: Vec<i32>,
    isl_m_rowadr: Vec<i32>,
    isl_m_colind: Vec<i32>,
    isl_m: Vec<Real>,
    isl_qld: Vec<Real>,
    isl_qldiag_inv: Vec<Real>,
    isl_j: Vec<Real>,
    isl_j_rownnz: Vec<i32>,
    isl_j_rowadr: Vec<i32>,
    isl_j_rowsuper: Vec<i32>,
    isl_j_colind: Vec<i32>,

    // Shifted smooth force when `flg_metric` is active.
    qfrc_eff: Vec<Real>,

    // Common primal workspace.
    jaref: Vec<Real>,
    jv: Vec<Real>,
    ma: Vec<Real>,
    mv: Vec<Real>,
    grad: Vec<Real>,
    mgrad: Vec<Real>,
    search: Vec<Real>,
    quad: Vec<Real>,
    oldstate: Vec<i32>,

    // Sparse Jacobian transpose.
    jt: Vec<Real>,
    jt_rownnz: Vec<i32>,
    jt_rowadr: Vec<i32>,
    jt_rowsuper: Vec<i32>,
    jt_colind: Vec<i32>,

    // CG workspace.
    gradold: Vec<Real>,
    mgradold: Vec<Real>,
    has_cg_vecs: bool,

    // Newton workspace (known size).
    d_vec: Vec<Real>,
    cholupd: Vec<Real>,
    cholscratch: Vec<Real>,
    chol_pos_map: Vec<i32>,
    ltj: Vec<Real>,
    has_ltj: bool,
    h_rowadr: Vec<i32>,
    h_rownnz: Vec<i32>,
    ht_rownnz: Vec<i32>,
    ht_rowadr: Vec<i32>,
    l_rownnz: Vec<i32>,
    l_rowadr: Vec<i32>,
    lt_rownnz: Vec<i32>,
    lt_rowadr: Vec<i32>,

    // Newton workspace (computed size in `make_hessian`).
    n_h: usize,
    h_colind: Vec<i32>,
    ht_colind: Vec<i32>,
    h_mat: Vec<Real>,
    has_h: bool,
    n_l: usize,
    l_colind: Vec<i32>,
    lt_colind: Vec<i32>,
    lt_map: Vec<i32>,
    l_super: Vec<i32>,
    l_mat: Vec<Real>,
    lcone: Vec<Real>,
    has_lcone: bool,

    // Optional supernode minimum-degree ordering.
    has_perm: bool,
    perm: Vec<i32>,
    hj_colind: Vec<i32>,
    hj: Vec<Real>,
    hjt_rownnz: Vec<i32>,
    hjt_rowadr: Vec<i32>,
    hjt_rowsuper: Vec<i32>,
    hjt_colind: Vec<i32>,
    hjt: Vec<Real>,
    hm_rownnz: Vec<i32>,
    hm_rowadr: Vec<i32>,
    hm_colind: Vec<i32>,
    hm: Vec<Real>,

    // Effective metric CG folded preconditioner & Newton lower-triangle S view.
    ep_l: Vec<Real>,
    has_ep_l: bool,
    nep: usize,
    n_s: usize,
    s_nr1: usize,
    s_n_r: usize,
    s_con_k: bool,
    s_rownnz: Vec<i32>,
    s_rowadr: Vec<i32>,
    s_colind: Vec<i32>,
    s_val: Vec<Real>,

    // Cone fold gate & workspace.
    pathcost: Vec<i32>,
    dense_cols: Vec<i32>,
    l_flops: usize,
    cone_fold: i32,
    flg_lvalid: bool,
    flg_hdirty: bool,
    ndowndate: usize,
    hcone: Vec<Real>,
    has_hcone: bool,

    // Objective & linesearch diagnostics.
    cost: Real,
    quad_gauss: [Real; 3],
    scale: Real,
    nactive: i32,
    ncone: i32,
    nupdate: i32,
    ls_iter: i32,
    ls_result: i32,
    ls_slope: Real,
    snorm: Real,
}

impl PrimalContext {
    fn new() -> Self {
        Self {
            is_sparse: false,
            is_elliptic: false,
            island: -1,
            nv: 0,
            ne: 0,
            nf: 0,
            nefc: 0,
            n_j: 0,
            idofadr: 0,
            iefcadr: 0,
            has_qacc_smooth: false,
            copy_island: false,
            use_qh_monolithic_island: false,
            flg_metric: false,
            efc_cone_start: 0,
            ncone_runs: 0,
            cone_runs: [ConeRun::default(); MJ_MAX_CONE_RUNS],
            isl_m_rownnz: Vec::new(),
            isl_m_rowadr: Vec::new(),
            isl_m_colind: Vec::new(),
            isl_m: Vec::new(),
            isl_qld: Vec::new(),
            isl_qldiag_inv: Vec::new(),
            isl_j: Vec::new(),
            isl_j_rownnz: Vec::new(),
            isl_j_rowadr: Vec::new(),
            isl_j_rowsuper: Vec::new(),
            isl_j_colind: Vec::new(),
            qfrc_eff: Vec::new(),
            jaref: Vec::new(),
            jv: Vec::new(),
            ma: Vec::new(),
            mv: Vec::new(),
            grad: Vec::new(),
            mgrad: Vec::new(),
            search: Vec::new(),
            quad: Vec::new(),
            oldstate: Vec::new(),
            jt: Vec::new(),
            jt_rownnz: Vec::new(),
            jt_rowadr: Vec::new(),
            jt_rowsuper: Vec::new(),
            jt_colind: Vec::new(),
            gradold: Vec::new(),
            mgradold: Vec::new(),
            has_cg_vecs: false,
            d_vec: Vec::new(),
            cholupd: Vec::new(),
            cholscratch: Vec::new(),
            chol_pos_map: Vec::new(),
            ltj: Vec::new(),
            has_ltj: false,
            h_rowadr: Vec::new(),
            h_rownnz: Vec::new(),
            ht_rownnz: Vec::new(),
            ht_rowadr: Vec::new(),
            l_rownnz: Vec::new(),
            l_rowadr: Vec::new(),
            lt_rownnz: Vec::new(),
            lt_rowadr: Vec::new(),
            n_h: 0,
            h_colind: Vec::new(),
            ht_colind: Vec::new(),
            h_mat: Vec::new(),
            has_h: false,
            n_l: 0,
            l_colind: Vec::new(),
            lt_colind: Vec::new(),
            lt_map: Vec::new(),
            l_super: Vec::new(),
            l_mat: Vec::new(),
            lcone: Vec::new(),
            has_lcone: false,
            has_perm: false,
            perm: Vec::new(),
            hj_colind: Vec::new(),
            hj: Vec::new(),
            hjt_rownnz: Vec::new(),
            hjt_rowadr: Vec::new(),
            hjt_rowsuper: Vec::new(),
            hjt_colind: Vec::new(),
            hjt: Vec::new(),
            hm_rownnz: Vec::new(),
            hm_rowadr: Vec::new(),
            hm_colind: Vec::new(),
            hm: Vec::new(),
            ep_l: Vec::new(),
            has_ep_l: false,
            nep: 0,
            n_s: 0,
            s_nr1: 0,
            s_n_r: 0,
            s_con_k: false,
            s_rownnz: Vec::new(),
            s_rowadr: Vec::new(),
            s_colind: Vec::new(),
            s_val: Vec::new(),
            pathcost: Vec::new(),
            dense_cols: Vec::new(),
            l_flops: 0,
            cone_fold: -1,
            flg_lvalid: false,
            flg_hdirty: false,
            ndowndate: 0,
            hcone: Vec::new(),
            has_hcone: false,
            cost: 0.0,
            quad_gauss: [0.0; 3],
            scale: 0.0,
            nactive: 0,
            ncone: 0,
            nupdate: 0,
            ls_iter: 0,
            ls_result: 0,
            ls_slope: 0.0,
            snorm: 0.0,
        }
    }

    /// Reset every scalar field to its initial default and clear every `Vec` while preserving
    /// allocated capacities so no stale state leaks across solves or islands.
    fn reset(&mut self) {
        let Self {
            is_sparse,
            is_elliptic,
            island,
            nv,
            ne,
            nf,
            nefc,
            n_j,
            idofadr,
            iefcadr,
            has_qacc_smooth,
            copy_island,
            use_qh_monolithic_island,
            flg_metric,
            efc_cone_start,
            ncone_runs,
            cone_runs,
            isl_m_rownnz,
            isl_m_rowadr,
            isl_m_colind,
            isl_m,
            isl_qld,
            isl_qldiag_inv,
            isl_j,
            isl_j_rownnz,
            isl_j_rowadr,
            isl_j_rowsuper,
            isl_j_colind,
            qfrc_eff,
            jaref,
            jv,
            ma,
            mv,
            grad,
            mgrad,
            search,
            quad,
            oldstate,
            jt,
            jt_rownnz,
            jt_rowadr,
            jt_rowsuper,
            jt_colind,
            gradold,
            mgradold,
            has_cg_vecs,
            d_vec,
            cholupd,
            cholscratch,
            chol_pos_map,
            ltj,
            has_ltj,
            h_rowadr,
            h_rownnz,
            ht_rownnz,
            ht_rowadr,
            l_rownnz,
            l_rowadr,
            lt_rownnz,
            lt_rowadr,
            n_h,
            h_colind,
            ht_colind,
            h_mat,
            has_h,
            n_l,
            l_colind,
            lt_colind,
            lt_map,
            l_super,
            l_mat,
            lcone,
            has_lcone,
            has_perm,
            perm,
            hj_colind,
            hj,
            hjt_rownnz,
            hjt_rowadr,
            hjt_rowsuper,
            hjt_colind,
            hjt,
            hm_rownnz,
            hm_rowadr,
            hm_colind,
            hm,
            ep_l,
            has_ep_l,
            nep,
            n_s,
            s_nr1,
            s_n_r,
            s_con_k,
            s_rownnz,
            s_rowadr,
            s_colind,
            s_val,
            pathcost,
            dense_cols,
            l_flops,
            cone_fold,
            flg_lvalid,
            flg_hdirty,
            ndowndate,
            hcone,
            has_hcone,
            cost,
            quad_gauss,
            scale,
            nactive,
            ncone,
            nupdate,
            ls_iter,
            ls_result,
            ls_slope,
            snorm,
        } = self;

        *is_sparse = false;
        *is_elliptic = false;
        *island = -1;
        *nv = 0;
        *ne = 0;
        *nf = 0;
        *nefc = 0;
        *n_j = 0;
        *idofadr = 0;
        *iefcadr = 0;
        *has_qacc_smooth = false;
        *copy_island = false;
        *use_qh_monolithic_island = false;
        *flg_metric = false;
        *efc_cone_start = 0;
        *ncone_runs = 0;
        cone_runs.fill(ConeRun::default());

        isl_m_rownnz.clear();
        isl_m_rowadr.clear();
        isl_m_colind.clear();
        isl_m.clear();
        isl_qld.clear();
        isl_qldiag_inv.clear();
        isl_j.clear();
        isl_j_rownnz.clear();
        isl_j_rowadr.clear();
        isl_j_rowsuper.clear();
        isl_j_colind.clear();

        qfrc_eff.clear();

        jaref.clear();
        jv.clear();
        ma.clear();
        mv.clear();
        grad.clear();
        mgrad.clear();
        search.clear();
        quad.clear();
        oldstate.clear();

        jt.clear();
        jt_rownnz.clear();
        jt_rowadr.clear();
        jt_rowsuper.clear();
        jt_colind.clear();

        gradold.clear();
        mgradold.clear();
        *has_cg_vecs = false;

        d_vec.clear();
        cholupd.clear();
        cholscratch.clear();
        chol_pos_map.clear();
        ltj.clear();
        *has_ltj = false;
        h_rowadr.clear();
        h_rownnz.clear();
        ht_rownnz.clear();
        ht_rowadr.clear();
        l_rownnz.clear();
        l_rowadr.clear();
        lt_rownnz.clear();
        lt_rowadr.clear();

        *n_h = 0;
        h_colind.clear();
        ht_colind.clear();
        h_mat.clear();
        *has_h = false;
        *n_l = 0;
        l_colind.clear();
        lt_colind.clear();
        lt_map.clear();
        l_super.clear();
        l_mat.clear();
        lcone.clear();
        *has_lcone = false;

        *has_perm = false;
        perm.clear();
        hj_colind.clear();
        hj.clear();
        hjt_rownnz.clear();
        hjt_rowadr.clear();
        hjt_rowsuper.clear();
        hjt_colind.clear();
        hjt.clear();
        hm_rownnz.clear();
        hm_rowadr.clear();
        hm_colind.clear();
        hm.clear();

        ep_l.clear();
        *has_ep_l = false;
        *nep = 0;
        *n_s = 0;
        *s_nr1 = 0;
        *s_n_r = 0;
        *s_con_k = false;
        s_rownnz.clear();
        s_rowadr.clear();
        s_colind.clear();
        s_val.clear();

        pathcost.clear();
        dense_cols.clear();
        *l_flops = 0;
        *cone_fold = -1;
        *flg_lvalid = false;
        *flg_hdirty = false;
        *ndowndate = 0;
        hcone.clear();
        *has_hcone = false;

        *cost = 0.0;
        *quad_gauss = [0.0; 3];
        *scale = 0.0;
        *nactive = 0;
        *ncone = 0;
        *nupdate = 0;
        *ls_iter = 0;
        *ls_result = 0;
        *ls_slope = 0.0;
        *snorm = 0.0;
    }
}

impl Default for PrimalContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Reusable temporary buffers used during primal setup and proximal friction outer loops.
#[derive(Default)]
struct PrimalTmpScratch {
    perm_r: Vec<i32>,
    prox_shift: Vec<Real>,
    prox_new: Vec<Real>,
    qacc_init: Vec<Real>,
    efc_d: Vec<Real>,
}

/// Reusable scratch buffers for supernode minimum-degree `DoF` reordering (`primal_try_reorder`).
#[derive(Default)]
struct ReorderScratch {
    perm: Vec<i32>,
    bstart: Vec<i32>,
    bsz: Vec<i32>,
    bperm: Vec<i32>,
    order: Vec<i32>,
    row_blks: Vec<usize>,
    deg_scratch: Vec<i32>,
    dof2blk: Vec<i32>,
    adj: Vec<u64>,
    row_bits: Vec<u64>,
    nz_bits: Vec<u64>,
    invperm: Vec<usize>,
    hj_pos: Vec<usize>,
    col_adr: Vec<usize>,
    col_pos: Vec<usize>,
    row_cnt: Vec<usize>,
    tmp_row: Vec<usize>,
    tmp_val: Vec<Real>,
}

/// Reusable scratch buffers for sparse `Hessian` assembly, symbolic factorization, and reordering.
#[derive(Default)]
struct HessianScratch {
    sqr: SqrMatScratch,
    chol: CholSymbolicScratch,
    reorder: ReorderScratch,
}

/// Top-level solver scratch stored in `MjData::scratch` slot `SLOT_SOLVER`.
#[derive(Default)]
struct SolverScratch {
    primal: PrimalContext,
    primal_tmp: PrimalTmpScratch,
    hess: HessianScratch,
    pgs: PgsScratch,
    noslip_ar_inv: Vec<Real>,
    efclist: Vec<i32>,
}

// ------------------------------ Primal Context Slice Accessors ------------------------------

#[inline]
fn ctx_qfrc_smooth<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [Real] {
    if ctx.flg_metric {
        &ctx.qfrc_eff[..ctx.nv]
    } else if ctx.island < 0 {
        &data.qfrc_smooth[..ctx.nv]
    } else {
        &data.ifrc_smooth[ctx.idofadr..ctx.idofadr + ctx.nv]
    }
}

#[inline]
fn ctx_qacc_smooth<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> Option<&'a [Real]> {
    if !ctx.has_qacc_smooth {
        None
    } else if ctx.island < 0 {
        Some(&data.qacc_smooth[..ctx.nv])
    } else {
        Some(&data.iacc_smooth[ctx.idofadr..ctx.idofadr + ctx.nv])
    }
}

#[inline]
fn ctx_qacc<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [Real] {
    if ctx.island < 0 {
        &data.qacc[..ctx.nv]
    } else {
        &data.iacc[ctx.idofadr..ctx.idofadr + ctx.nv]
    }
}

#[inline]
fn ctx_qacc_mut<'a>(data: &'a mut MjData, ctx: &PrimalContext) -> &'a mut [Real] {
    if ctx.island < 0 {
        &mut data.qacc[..ctx.nv]
    } else {
        &mut data.iacc[ctx.idofadr..ctx.idofadr + ctx.nv]
    }
}

#[inline]
fn ctx_efc_d<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [Real] {
    if ctx.island < 0 {
        &data.efc_D[..ctx.nefc]
    } else {
        &data.iefc_D[ctx.iefcadr..ctx.iefcadr + ctx.nefc]
    }
}

#[inline]
fn ctx_efc_r<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [Real] {
    if ctx.island < 0 {
        &data.efc_R[..ctx.nefc]
    } else {
        &data.iefc_R[ctx.iefcadr..ctx.iefcadr + ctx.nefc]
    }
}

#[inline]
fn ctx_efc_frictionloss<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [Real] {
    if ctx.island < 0 {
        &data.efc_frictionloss[..ctx.nefc]
    } else {
        &data.iefc_frictionloss[ctx.iefcadr..ctx.iefcadr + ctx.nefc]
    }
}

#[inline]
fn ctx_efc_aref<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [Real] {
    if ctx.island < 0 {
        &data.efc_aref[..ctx.nefc]
    } else {
        &data.iefc_aref[ctx.iefcadr..ctx.iefcadr + ctx.nefc]
    }
}

#[inline]
fn ctx_efc_id<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [i32] {
    if ctx.island < 0 {
        &data.efc_id[..ctx.nefc]
    } else {
        &data.iefc_id[ctx.iefcadr..ctx.iefcadr + ctx.nefc]
    }
}

#[inline]
fn ctx_efc_type<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [i32] {
    if ctx.island < 0 {
        &data.efc_type[..ctx.nefc]
    } else {
        &data.iefc_type[ctx.iefcadr..ctx.iefcadr + ctx.nefc]
    }
}

#[inline]
fn ctx_efc_force<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [Real] {
    if ctx.island < 0 {
        &data.efc_force[..ctx.nefc]
    } else {
        &data.iefc_force[ctx.iefcadr..ctx.iefcadr + ctx.nefc]
    }
}

#[inline]
fn ctx_efc_state<'a>(data: &'a MjData, ctx: &PrimalContext) -> &'a [i32] {
    if ctx.island < 0 {
        &data.efc_state[..ctx.nefc]
    } else {
        &data.iefc_state[ctx.iefcadr..ctx.iefcadr + ctx.nefc]
    }
}

#[inline]
fn ctx_m_rownnz<'a>(model: &'a MjModel, ctx: &'a PrimalContext) -> &'a [i32] {
    if ctx.copy_island {
        &ctx.isl_m_rownnz
    } else {
        &model.M_rownnz[..ctx.nv]
    }
}

#[inline]
fn ctx_m_rowadr<'a>(model: &'a MjModel, ctx: &'a PrimalContext) -> &'a [i32] {
    if ctx.copy_island {
        &ctx.isl_m_rowadr
    } else {
        &model.M_rowadr[..ctx.nv]
    }
}

#[inline]
fn ctx_m_colind<'a>(model: &'a MjModel, ctx: &'a PrimalContext) -> &'a [i32] {
    if ctx.copy_island {
        &ctx.isl_m_colind
    } else {
        &model.M_colind
    }
}

#[inline]
fn ctx_m_val<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [Real] {
    if ctx.copy_island { &ctx.isl_m } else { &data.M }
}

#[inline]
fn ctx_j_val<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [Real] {
    if ctx.copy_island {
        &ctx.isl_j
    } else {
        &data.efc_J
    }
}

#[inline]
fn ctx_j_rownnz<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [i32] {
    if !ctx.is_sparse {
        &[]
    } else if ctx.copy_island {
        &ctx.isl_j_rownnz
    } else {
        &data.efc_J_rownnz[..ctx.nefc]
    }
}

#[inline]
fn ctx_j_rowadr<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [i32] {
    if !ctx.is_sparse {
        &[]
    } else if ctx.copy_island {
        &ctx.isl_j_rowadr
    } else {
        &data.efc_J_rowadr[..ctx.nefc]
    }
}

#[inline]
fn ctx_j_rowsuper<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [i32] {
    if !ctx.is_sparse {
        &[]
    } else if ctx.copy_island {
        &ctx.isl_j_rowsuper
    } else {
        &data.efc_J_rowsuper[..ctx.nefc]
    }
}

#[inline]
fn ctx_j_colind<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [i32] {
    if !ctx.is_sparse {
        &[]
    } else if ctx.copy_island {
        &ctx.isl_j_colind
    } else {
        &data.efc_J_colind
    }
}

#[inline]
fn ctx_hj_val<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [Real] {
    if ctx.has_perm {
        &ctx.hj
    } else {
        ctx_j_val(data, ctx)
    }
}

#[inline]
fn ctx_hj_colind<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [i32] {
    if ctx.has_perm {
        &ctx.hj_colind
    } else {
        ctx_j_colind(data, ctx)
    }
}

#[inline]
fn ctx_hjt_val(ctx: &PrimalContext) -> &[Real] {
    if ctx.has_perm { &ctx.hjt } else { &ctx.jt }
}

#[inline]
fn ctx_hjt_rownnz(ctx: &PrimalContext) -> &[i32] {
    if ctx.has_perm {
        &ctx.hjt_rownnz
    } else {
        &ctx.jt_rownnz
    }
}

#[inline]
fn ctx_hjt_rowadr(ctx: &PrimalContext) -> &[i32] {
    if ctx.has_perm {
        &ctx.hjt_rowadr
    } else {
        &ctx.jt_rowadr
    }
}

#[inline]
fn ctx_hjt_rowsuper(ctx: &PrimalContext) -> &[i32] {
    if ctx.has_perm {
        &ctx.hjt_rowsuper
    } else {
        &ctx.jt_rowsuper
    }
}

#[inline]
fn ctx_hjt_colind(ctx: &PrimalContext) -> &[i32] {
    if ctx.has_perm {
        &ctx.hjt_colind
    } else {
        &ctx.jt_colind
    }
}

#[inline]
fn ctx_hm_val<'a>(data: &'a MjData, ctx: &'a PrimalContext) -> &'a [Real] {
    if ctx.has_perm {
        &ctx.hm
    } else {
        ctx_m_val(data, ctx)
    }
}

#[inline]
fn ctx_hm_rownnz<'a>(model: &'a MjModel, ctx: &'a PrimalContext) -> &'a [i32] {
    if ctx.has_perm {
        &ctx.hm_rownnz
    } else {
        ctx_m_rownnz(model, ctx)
    }
}

#[inline]
fn ctx_hm_rowadr<'a>(model: &'a MjModel, ctx: &'a PrimalContext) -> &'a [i32] {
    if ctx.has_perm {
        &ctx.hm_rowadr
    } else {
        ctx_m_rowadr(model, ctx)
    }
}

#[inline]
fn ctx_hm_colind<'a>(model: &'a MjModel, ctx: &'a PrimalContext) -> &'a [i32] {
    if ctx.has_perm {
        &ctx.hm_colind
    } else {
        ctx_m_colind(model, ctx)
    }
}

#[inline]
fn island_efc_to_global(data: &MjData, iefcadr: usize, r: usize) -> usize {
    if data.nisland == 1 {
        r
    } else {
        idx(data.map_iefc2efc[iefcadr + r])
    }
}

/// Ensure single-island (`nisland == 1`) `iefc_*` buffers mirror `efc_*` when a standalone caller
/// invokes `sol_*_island` without pre-copying `efc_*` to `iefc_*` (in C these pointers alias).
#[allow(clippy::float_cmp)]
fn ensure_single_island_primal_inputs(data: &mut MjData, iefcadr: usize, nefc: usize) {
    if data.nisland != 1 || nefc == 0 {
        return;
    }
    let need_sync = data.iefc_D.len() < iefcadr + nefc
        || (data.iefc_D[iefcadr..iefcadr + nefc]
            .iter()
            .all(|&x| x == 0.0)
            && data.efc_D[..nefc].iter().any(|&x| x != 0.0));
    if need_sync {
        if data.iefc_D.len() < iefcadr + nefc {
            data.iefc_D.resize(iefcadr + nefc, 0.0);
        }
        if data.iefc_R.len() < iefcadr + nefc {
            data.iefc_R.resize(iefcadr + nefc, 0.0);
        }
        if data.iefc_frictionloss.len() < iefcadr + nefc {
            data.iefc_frictionloss.resize(iefcadr + nefc, 0.0);
        }
        if data.iefc_aref.len() < iefcadr + nefc {
            data.iefc_aref.resize(iefcadr + nefc, 0.0);
        }
        if data.iefc_id.len() < iefcadr + nefc {
            data.iefc_id.resize(iefcadr + nefc, 0);
        }
        if data.iefc_type.len() < iefcadr + nefc {
            data.iefc_type.resize(iefcadr + nefc, 0);
        }
        if data.iefc_force.len() < iefcadr + nefc {
            data.iefc_force.resize(iefcadr + nefc, 0.0);
        }
        if data.iefc_state.len() < iefcadr + nefc {
            data.iefc_state.resize(iefcadr + nefc, 0);
        }
        data.iefc_D[iefcadr..iefcadr + nefc].copy_from_slice(&data.efc_D[..nefc]);
        data.iefc_R[iefcadr..iefcadr + nefc].copy_from_slice(&data.efc_R[..nefc]);
        data.iefc_frictionloss[iefcadr..iefcadr + nefc]
            .copy_from_slice(&data.efc_frictionloss[..nefc]);
        data.iefc_aref[iefcadr..iefcadr + nefc].copy_from_slice(&data.efc_aref[..nefc]);
        data.iefc_id[iefcadr..iefcadr + nefc].copy_from_slice(&data.efc_id[..nefc]);
        data.iefc_type[iefcadr..iefcadr + nefc].copy_from_slice(&data.efc_type[..nefc]);
        data.iefc_force[iefcadr..iefcadr + nefc].copy_from_slice(&data.efc_force[..nefc]);
    } else if data.iefc_state.len() < iefcadr + nefc {
        data.iefc_state.resize(iefcadr + nefc, 0);
    }
}

// ------------------------------ Cone Batch Partitioning & Context Setup ------------------------------

#[inline]
fn match_cone_batch4(data: &MjData, ctx: &PrimalContext, pos: usize) -> usize {
    let efc_type = ctx_efc_type(data, ctx);
    let efc_id = ctx_efc_id(data, ctx);
    let ell_type = ConstraintType::ContactElliptic as i32;
    if efc_type[pos] != ell_type {
        return 0;
    }
    let dim_i32 = data.contact[idx(efc_id[pos])].dim;
    if dim_i32 != 3 && dim_i32 != 4 && dim_i32 != 6 {
        return 0;
    }
    let dim = idx(dim_i32);
    if pos + 4 * dim > ctx.nefc {
        return 0;
    }
    if efc_type[pos + dim] == ell_type
        && data.contact[idx(efc_id[pos + dim])].dim == dim_i32
        && efc_type[pos + 2 * dim] == ell_type
        && data.contact[idx(efc_id[pos + 2 * dim])].dim == dim_i32
        && efc_type[pos + 3 * dim] == ell_type
        && data.contact[idx(efc_id[pos + 3 * dim])].dim == dim_i32
    {
        return dim;
    }
    0
}

fn scan_cone_runs(data: &MjData, ctx: &mut PrimalContext) {
    let mut nruns = 0_usize;
    let mut pos = ctx.efc_cone_start;
    let nefc = ctx.nefc;
    let ell_type = ConstraintType::ContactElliptic as i32;

    while pos < nefc {
        if nruns == MJ_MAX_CONE_RUNS - 1 {
            ctx.cone_runs[nruns] = ConeRun {
                start: pos,
                end: nefc,
                dim: 0,
            };
            nruns += 1;
            break;
        }

        let dim = match_cone_batch4(data, ctx, pos);
        if dim != 0 {
            let start = pos;
            loop {
                pos += 4 * dim;
                if pos >= nefc || match_cone_batch4(data, ctx, pos) != dim {
                    break;
                }
            }
            ctx.cone_runs[nruns] = ConeRun {
                start,
                end: pos,
                dim,
            };
            nruns += 1;
        } else {
            let start = pos;
            loop {
                let ctype = ctx_efc_type(data, ctx)[pos];
                let step = if ctype == ell_type {
                    let cid = idx(ctx_efc_id(data, ctx)[pos]);
                    idx(data.contact[cid].dim).max(1)
                } else {
                    1
                };
                pos += step;
                if pos >= nefc || match_cone_batch4(data, ctx, pos) != 0 {
                    break;
                }
            }
            ctx.cone_runs[nruns] = ConeRun {
                start,
                end: pos,
                dim: 0,
            };
            nruns += 1;
        }
    }
    ctx.ncone_runs = nruns;
}

fn primal_pointers(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    island: i32,
    flg_skip_smooth: i32,
) {
    let model_nv = mjsize_usize(model.nv);
    ctx.is_sparse = is_sparse(model);
    ctx.is_elliptic = model.opt.cone == (ConeType::Elliptic as i32);
    ctx.island = island;
    ctx.cone_fold = -1;

    if island < 0 {
        ctx.nv = model_nv;
        ctx.ne = usize::try_from(data.ne.max(0)).unwrap_or(0);
        ctx.nf = usize::try_from(data.nf.max(0)).unwrap_or(0);
        ctx.nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);
        ctx.n_j = usize::try_from(data.nJ.max(0)).unwrap_or(0);
        ctx.idofadr = 0;
        ctx.iefcadr = 0;
        ctx.has_qacc_smooth = flg_skip_smooth == 0;
        ctx.copy_island = false;
        ctx.use_qh_monolithic_island = false;
    } else {
        let isl = idx(island);
        ctx.nv = idx(data.island_nv[isl]);
        ctx.ne = idx(data.island_ne[isl]);
        ctx.nf = idx(data.island_nf[isl]);
        ctx.nefc = idx(data.island_nefc[isl]);
        ctx.idofadr = idx(data.island_idofadr[isl]);
        ctx.iefcadr = idx(data.island_iefcadr[isl]);
        ctx.has_qacc_smooth = !(flg_skip_smooth != 0 && ctx.nefc > 0);

        ensure_single_island_primal_inputs(data, ctx.iefcadr, ctx.nefc);

        if data.nisland == 1 && usize::try_from(data.nidof.max(0)).unwrap_or(0) == model_nv {
            ctx.n_j = usize::try_from(data.nJ.max(0)).unwrap_or(0);
            ctx.copy_island = false;
            ctx.use_qh_monolithic_island = eff_use_qh(data);
        } else {
            ctx.copy_island = true;
            ctx.use_qh_monolithic_island = false;
        }
    }

    ctx.efc_cone_start = ctx.nefc;
    ctx.ncone_runs = 0;
    if ctx.is_elliptic {
        let mut has_elliptic = false;
        if data.ncon > 0 {
            let efc_type = ctx_efc_type(data, ctx);
            let ell_type = ConstraintType::ContactElliptic as i32;
            for i in (ctx.ne + ctx.nf)..ctx.nefc {
                if efc_type[i] == ell_type {
                    ctx.efc_cone_start = i;
                    has_elliptic = true;
                    break;
                }
            }
        }
        ctx.is_elliptic = has_elliptic;
        if has_elliptic {
            scan_cone_runs(data, ctx);
        }
    }
}

fn primal_extract_island_m(model: &MjModel, data: &MjData, ctx: &mut PrimalContext) {
    let nv = ctx.nv;
    let idof2dof = &data.map_idof2dof[ctx.idofadr..ctx.idofadr + nv];
    let use_qh = eff_use_qh(data);
    let g_ld = if use_qh { &data.qH } else { &data.qLD };
    let g_ldiag_inv = if use_qh {
        &data.qHDiagInv
    } else {
        &data.qLDiagInv
    };

    let mut adr = 0_usize;
    let mut r = 0_usize;
    while r < nv {
        let k0 = idx(idof2dof[r]);
        let delta = to_i32(k0) - to_i32(r);
        let mut len = 1_usize;
        while r + len < nv && idx(idof2dof[r + len]) == k0 + len {
            len += 1;
        }

        let src0 = idx(model.M_rowadr[k0]);
        let last = k0 + len - 1;
        let run_nnz = idx(model.M_rowadr[last] + model.M_rownnz[last]) - src0;
        ctx.isl_m_rownnz[r..r + len].copy_from_slice(&model.M_rownnz[k0..k0 + len]);
        let row_shift = to_i32(src0) - to_i32(adr);
        for i in 0..len {
            ctx.isl_m_rowadr[r + i] = model.M_rowadr[k0 + i] - row_shift;
        }
        if delta == 0 {
            ctx.isl_m_colind[adr..adr + run_nnz]
                .copy_from_slice(&model.M_colind[src0..src0 + run_nnz]);
        } else {
            let src_col = &model.M_colind[src0..src0 + run_nnz];
            let dst_col = &mut ctx.isl_m_colind[adr..adr + run_nnz];
            for j in 0..run_nnz {
                dst_col[j] = src_col[j] - delta;
            }
        }
        ctx.isl_qld[adr..adr + run_nnz].copy_from_slice(&g_ld[src0..src0 + run_nnz]);
        ctx.isl_m[adr..adr + run_nnz].copy_from_slice(&data.M[src0..src0 + run_nnz]);
        ctx.isl_qldiag_inv[r..r + len].copy_from_slice(&g_ldiag_inv[k0..k0 + len]);

        adr += run_nnz;
        r += len;
    }
}

fn primal_extract_island_j_and_transpose(data: &MjData, ctx: &mut PrimalContext) {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    let idofadr = ctx.idofadr;
    let iefcadr = ctx.iefcadr;
    let idof2dof = &data.map_idof2dof[idofadr..idofadr + nv];
    let dof2idof = &data.map_dof2idof;

    ctx.jt_rownnz[..nv].fill(0);
    if nv > 1 {
        ctx.jt_rowsuper[..nv - 1].fill(1);
    }
    if nv > 0 {
        ctx.jt_rowsuper[nv - 1] = 0;
    }

    let contiguous_dof = nv > 0 && (idof2dof[nv - 1] - idof2dof[0]) == to_i32(nv - 1);
    let dof0 = if nv > 0 { idof2dof[0] } else { 0 };
    let idofadr_i32 = to_i32(idofadr);

    let mut j_adr = 0_usize;
    let mut prev_nnz: Option<usize> = None;
    let mut prev_col_start = 0_usize;
    let mut r = 0_usize;

    while r < nefc {
        let k = island_efc_to_global(data, iefcadr, r);
        let nnz = idx(data.efc_J_rownnz[k]);

        let s = idx(data.efc_J_rowsuper[k]);
        let mut ns = 1_usize;
        if s > 0 {
            if r + s < nefc && island_efc_to_global(data, iefcadr, r + s) == k + s {
                ns = s + 1;
            } else {
                while ns <= s
                    && r + ns < nefc
                    && island_efc_to_global(data, iefcadr, r + ns) == k + ns
                {
                    ns += 1;
                }
            }
        }

        for t in 0..ns {
            ctx.isl_j_rownnz[r + t] = to_i32(nnz);
            ctx.isl_j_rowadr[r + t] = to_i32(j_adr + t * nnz);
            ctx.isl_j_rowsuper[r + t] = 1;
        }

        if nnz > 0 {
            let src_adr0 = idx(data.efc_J_rowadr[k]);
            let src_col = &data.efc_J_colind[src_adr0..src_adr0 + nnz];

            if contiguous_dof {
                for j in 0..nnz {
                    ctx.isl_j_colind[j_adr + j] = src_col[j] - dof0;
                }
            } else {
                for j in 0..nnz {
                    ctx.isl_j_colind[j_adr + j] = dof2idof[idx(src_col[j])] - idofadr_i32;
                }
            }

            let mut c_prev = idx(ctx.isl_j_colind[j_adr]);
            ctx.jt_rownnz[c_prev] += to_i32(ns);
            if c_prev > 0 {
                ctx.jt_rowsuper[c_prev - 1] = 0;
            }
            for j in 1..nnz {
                let c = idx(ctx.isl_j_colind[j_adr + j]);
                ctx.jt_rownnz[c] += to_i32(ns);
                if c != c_prev + 1 {
                    ctx.jt_rowsuper[c - 1] = 0;
                }
                c_prev = c;
            }

            for t in 1..ns {
                let (head, tail) = ctx.isl_j_colind.split_at_mut(j_adr + t * nnz);
                tail[..nnz].copy_from_slice(&head[j_adr..j_adr + nnz]);
            }

            if ns == 1 || idx(data.efc_J_rowadr[k + ns - 1]) == src_adr0 + (ns - 1) * nnz {
                ctx.isl_j[j_adr..j_adr + ns * nnz]
                    .copy_from_slice(&data.efc_J[src_adr0..src_adr0 + ns * nnz]);
            } else {
                for t in 0..ns {
                    let src_t = idx(data.efc_J_rowadr[k + t]);
                    ctx.isl_j[j_adr + t * nnz..j_adr + (t + 1) * nnz]
                        .copy_from_slice(&data.efc_J[src_t..src_t + nnz]);
                }
            }
        }

        if r > 0 {
            let same = prev_nnz == Some(nnz)
                && (nnz == 0
                    || ctx.isl_j_colind[prev_col_start..prev_col_start + nnz]
                        == ctx.isl_j_colind[j_adr..j_adr + nnz]);
            ctx.isl_j_rowsuper[r - 1] = i32::from(same);
        }
        prev_nnz = Some(nnz);
        prev_col_start = j_adr;
        j_adr += ns * nnz;
        r += ns;
    }

    ctx.isl_j_rowsuper[nefc - 1] = 0;
    if nefc >= 2 {
        for i in (0..nefc - 1).rev() {
            if ctx.isl_j_rowsuper[i] != 0 {
                ctx.isl_j_rowsuper[i] += ctx.isl_j_rowsuper[i + 1];
            }
        }
    }

    if nv >= 2 {
        for i in 0..(nv - 1) {
            ctx.jt_rowsuper[i] &= i32::from(ctx.jt_rownnz[i] == ctx.jt_rownnz[i + 1]);
        }
        for i in (0..(nv - 1)).rev() {
            if ctx.jt_rowsuper[i] != 0 {
                ctx.jt_rowsuper[i] += ctx.jt_rowsuper[i + 1];
            }
        }
    }
    if nv > 0 {
        ctx.jt_rowadr[0] = 0;
        for i in 1..nv {
            ctx.jt_rowadr[i] = ctx.jt_rowadr[i - 1] + ctx.jt_rownnz[i - 1];
        }
    }

    transpose_sparse(
        Some(&mut ctx.jt),
        &ctx.isl_j,
        nefc,
        nv,
        None,
        &mut ctx.jt_rowadr,
        &mut ctx.jt_colind,
        None,
        &ctx.isl_j_rownnz,
        &ctx.isl_j_rowadr,
        &ctx.isl_j_colind,
        Some(&ctx.isl_j_rowsuper),
    );
}

fn primal_allocate(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    flg_newton: bool,
    tmp: &mut PrimalTmpScratch,
) {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    let sparse = ctx.is_sparse;
    let elliptic = ctx.is_elliptic;
    let mut n_j = if sparse { ctx.n_j } else { 0 };
    let copy_island = ctx.copy_island;

    let mut n_c = 0_usize;
    if copy_island {
        let isl = idx(ctx.island);
        for i in 0..nv {
            let dof = island_dof_to_global(model, data, isl, i);
            n_c += idx(model.M_rownnz[dof]);
        }

        if sparse {
            n_j = 0;
            for i in 0..nefc {
                let efc = island_efc_to_global(data, ctx.iefcadr, i);
                n_j += idx(data.efc_J_rownnz[efc]);
            }
        } else {
            n_j = nefc * nv;
        }
        ctx.n_j = n_j;
    }

    let mut n_s_cap = 0_usize;
    if data.efm_active != 0 && flg_newton {
        n_s_cap = crate::metric::eff_lower_cap(
            model,
            data,
            ctx.island,
            false,
            &mut ctx.s_nr1,
            &mut ctx.s_n_r,
            &mut ctx.s_con_k,
        );
    }

    let mut nep = if !flg_newton && data.efm_active != 0 {
        crate::metric::eff_fold_diag_size(model, data, ctx.island)
    } else {
        0
    };

    // Exact C stack-budget calculation (`nNum` and `nInt`).
    let mut n_num = 0_usize;
    let mut n_int = 0_usize;

    if copy_island {
        n_int += 2 * nv + n_c;
        n_num += 2 * n_c + nv + n_j;
        if sparse {
            n_int += 3 * nefc + n_j;
        }
    }

    n_num += 2 * nefc + 5 * nv;
    if elliptic {
        // Keep exact C `3 * nefc` stack byte accounting while sizing `ctx.quad` at `4 * nefc + 8`.
        n_num += 3 * nefc;
    }
    if sparse {
        n_num += n_j;
    }

    if flg_newton {
        n_num += nefc + nv;
        if elliptic {
            n_num += 5 * nv;
        }
        if sparse {
            n_num += nv;
        } else {
            ctx.n_l = nv * nv;
            n_num += ctx.n_l;
            if elliptic {
                ctx.n_h = nv * nv;
                n_num += ctx.n_h + ctx.n_l;
                n_int += nv;
            }
        }
    } else {
        n_num += 2 * nv;
    }

    n_int += nefc;
    if sparse {
        n_int += 3 * nv + n_j;
    }
    if flg_newton && sparse {
        n_int += 8 * nv;
    }
    if data.efm_active != 0 {
        if flg_newton {
            n_int += 2 * nv + n_s_cap;
            n_num += n_s_cap;
        }
        n_num += nv + nep;
    }

    if nep != 0 {
        let scratch = crate::metric::eff_prec_scratch(model, data)
            .max(crate::metric::eff_mul_add_scratch(model, data));
        let mut need = stack_bytes(n_num * size_of::<Real>(), align_of::<Real>())
            + stack_bytes(n_int * size_of::<i32>(), align_of::<i32>())
            + scratch;
        if need > data.arena.bytes_available() && nep > nv + 1 {
            n_num -= nep - (nv + 1);
            nep = nv + 1;
            need = stack_bytes(n_num * size_of::<Real>(), align_of::<Real>())
                + stack_bytes(n_int * size_of::<i32>(), align_of::<i32>())
                + scratch;
        }
        if need > data.arena.bytes_available() {
            n_num -= nep;
            nep = 0;
            let info = i32::try_from(data.narena.max(0)).unwrap_or(i32::MAX);
            warning(data, WarningType::CnstrFull, info);
        }
    }

    record_stack_alloc::<Real>(data, n_num);
    record_stack_alloc::<i32>(data, n_int);

    // Reuse typed Rust buffers without steady-state heap allocation.
    if copy_island {
        reuse_zero(&mut ctx.isl_m_rownnz, nv);
        reuse_zero(&mut ctx.isl_m_rowadr, nv);
        reuse_zero(&mut ctx.isl_m_colind, n_c);
        reuse_zero(&mut ctx.isl_m, n_c);
        reuse_zero(&mut ctx.isl_qld, n_c);
        reuse_zero(&mut ctx.isl_qldiag_inv, nv);
        reuse_zero(&mut ctx.isl_j, n_j);
        if sparse {
            reuse_zero(&mut ctx.isl_j_rownnz, nefc);
            reuse_zero(&mut ctx.isl_j_rowadr, nefc);
            reuse_zero(&mut ctx.isl_j_rowsuper, nefc);
            reuse_zero(&mut ctx.isl_j_colind, n_j);
        }
    }

    reuse_zero(&mut ctx.jaref, nefc);
    reuse_zero(&mut ctx.jv, nefc);
    reuse_zero(&mut ctx.ma, nv);
    reuse_zero(&mut ctx.mv, nv);
    reuse_zero(&mut ctx.grad, nv);
    reuse_zero(&mut ctx.mgrad, nv);
    reuse_zero(&mut ctx.search, nv);
    if elliptic {
        reuse_zero(&mut ctx.quad, QUAD_STRIDE * nefc + 8);
    }
    if sparse {
        reuse_zero(&mut ctx.jt, n_j);
        reuse_zero(&mut ctx.jt_rownnz, nv);
        reuse_zero(&mut ctx.jt_rowadr, nv);
        reuse_zero(&mut ctx.jt_rowsuper, nv);
        reuse_zero(&mut ctx.jt_colind, n_j);
    }
    reuse_zero(&mut ctx.oldstate, nefc);

    if flg_newton {
        reuse_zero(&mut ctx.d_vec, nefc);
        reuse_zero(&mut ctx.cholupd, nv);
        if elliptic {
            reuse_zero(&mut ctx.ltj, 5 * nv);
            ctx.has_ltj = true;
        }
        if sparse {
            reuse_zero(&mut ctx.cholscratch, nv);
            reuse_zero(&mut ctx.chol_pos_map, nv);
            reuse_zero(&mut ctx.h_rowadr, nv);
            reuse_zero(&mut ctx.h_rownnz, nv);
            reuse_zero(&mut ctx.ht_rownnz, nv);
            reuse_zero(&mut ctx.ht_rowadr, nv);
            reuse_zero(&mut ctx.l_rownnz, nv);
            reuse_zero(&mut ctx.l_rowadr, nv);
            reuse_zero(&mut ctx.lt_rownnz, nv);
            reuse_zero(&mut ctx.lt_rowadr, nv);
        } else {
            reuse_zero(&mut ctx.l_mat, ctx.n_l);
            if elliptic {
                reuse_zero(&mut ctx.h_mat, ctx.n_h);
                ctx.has_h = true;
                reuse_zero(&mut ctx.lcone, ctx.n_l);
                ctx.has_lcone = true;
                reuse_zero(&mut ctx.dense_cols, nv);
            }
        }
    } else {
        reuse_zero(&mut ctx.gradold, nv);
        reuse_zero(&mut ctx.mgradold, nv);
        ctx.has_cg_vecs = true;
    }

    if data.efm_active != 0 {
        if flg_newton {
            reuse_zero(&mut ctx.s_rownnz, nv);
            reuse_zero(&mut ctx.s_rowadr, nv);
            reuse_zero(&mut ctx.s_colind, n_s_cap);
            reuse_zero(&mut ctx.s_val, n_s_cap);
        }
        reuse_zero(&mut ctx.qfrc_eff, nv);
        ctx.nep = nep;
        if nep > 0 {
            reuse_zero(&mut ctx.ep_l, nep);
            ctx.has_ep_l = true;
        } else {
            ctx.has_ep_l = false;
        }
    }

    // Populate island matrices or monolithic sparse Jacobian transpose.
    if copy_island {
        primal_extract_island_m(model, data, ctx);
        if !sparse {
            let model_nv = mjsize_usize(model.nv);
            reuse_zero(&mut tmp.perm_r, nefc);
            for r in 0..nefc {
                tmp.perm_r[r] = to_i32(island_efc_to_global(data, ctx.iefcadr, r));
            }
            let perm_c = &data.map_idof2dof[ctx.idofadr..ctx.idofadr + nv];
            extract_dense_subblock(
                &mut ctx.isl_j,
                &data.efc_J,
                model_nv,
                nv,
                nefc,
                &tmp.perm_r,
                perm_c,
            );
        } else if nefc > 0 {
            primal_extract_island_j_and_transpose(data, ctx);
        } else {
            ctx.jt_rownnz.fill(0);
            ctx.jt_rowadr.fill(0);
            ctx.jt_rowsuper.fill(0);
        }
    } else if sparse {
        if nefc > 0 {
            let offset = idx(data.efc_J_rowadr[0]);
            transpose_sparse(
                Some(&mut ctx.jt),
                &data.efc_J[offset..],
                nefc,
                nv,
                Some(&mut ctx.jt_rownnz),
                &mut ctx.jt_rowadr,
                &mut ctx.jt_colind,
                Some(&mut ctx.jt_rowsuper),
                &data.efc_J_rownnz[..nefc],
                &data.efc_J_rowadr[..nefc],
                &data.efc_J_colind[offset..],
                Some(&data.efc_J_rowsuper[..nefc]),
            );
        } else {
            ctx.jt_rownnz.fill(0);
            ctx.jt_rowadr.fill(0);
            ctx.jt_rowsuper.fill(0);
        }
    }

    if data.efm_active != 0 {
        ctx.flg_metric = true;
        if ctx.island < 0 {
            add(
                &mut ctx.qfrc_eff[..nv],
                &data.qfrc_smooth[..nv],
                &data.efm_c[..nv],
            );
            if !data.efm_ca.is_empty() {
                add_to(&mut ctx.qfrc_eff[..nv], &data.efm_ca[..nv]);
            }
        } else {
            let isl = idx(ctx.island);
            for k in 0..nv {
                let gdof = island_dof_to_global(model, data, isl, k);
                let ca = data.efm_ca.get(gdof).copied().unwrap_or(0.0);
                ctx.qfrc_eff[k] = data.ifrc_smooth[ctx.idofadr + k] + data.efm_c[gdof] + ca;
            }
        }
    }
}

// ------------------------------ Primal Constraint & Gradient Updates ------------------------------

fn primal_update_constraint(data: &mut MjData, ctx: &mut PrimalContext) {
    let nefc = ctx.nefc;
    let nv = ctx.nv;
    let contact_opt = if ctx.is_elliptic {
        Some(data.contact.as_slice())
    } else {
        None
    };

    let mut cost: Real = 0.0;
    if ctx.island < 0 {
        crate::constraint::constraint_update_impl(
            ctx.ne,
            ctx.nf,
            nefc,
            &data.efc_D[..nefc],
            &data.efc_R[..nefc],
            &data.efc_frictionloss[..nefc],
            &ctx.jaref[..nefc],
            &data.efc_type[..nefc],
            &data.efc_id[..nefc],
            contact_opt,
            &mut data.efc_state[..nefc],
            &mut data.efc_force[..nefc],
            Some(&mut cost),
        );

        if ctx.is_sparse {
            mul_mat_vec_sparse(
                &mut data.qfrc_constraint[..nv],
                &ctx.jt,
                &data.efc_force[..nefc],
                nv,
                &ctx.jt_rownnz,
                &ctx.jt_rowadr,
                &ctx.jt_colind,
                Some(&ctx.jt_rowsuper),
            );
        } else {
            mul_mat_t_vec(
                &mut data.qfrc_constraint[..nv],
                &data.efc_J,
                &data.efc_force[..nefc],
                nefc,
                nv,
            );
        }
    } else {
        let e0 = ctx.iefcadr;
        let e1 = e0 + nefc;
        crate::constraint::constraint_update_impl(
            ctx.ne,
            ctx.nf,
            nefc,
            &data.iefc_D[e0..e1],
            &data.iefc_R[e0..e1],
            &data.iefc_frictionloss[e0..e1],
            &ctx.jaref[..nefc],
            &data.iefc_type[e0..e1],
            &data.iefc_id[e0..e1],
            contact_opt,
            &mut data.iefc_state[e0..e1],
            &mut data.iefc_force[e0..e1],
            Some(&mut cost),
        );

        let d0 = ctx.idofadr;
        let d1 = d0 + nv;
        if ctx.is_sparse {
            mul_mat_vec_sparse(
                &mut data.ifrc_constraint[d0..d1],
                &ctx.jt,
                &data.iefc_force[e0..e1],
                nv,
                &ctx.jt_rownnz,
                &ctx.jt_rowadr,
                &ctx.jt_colind,
                Some(&ctx.jt_rowsuper),
            );
        } else {
            let j_mat = if ctx.copy_island {
                ctx.isl_j.as_slice()
            } else {
                data.efc_J.as_slice()
            };
            mul_mat_t_vec(
                &mut data.ifrc_constraint[d0..d1],
                j_mat,
                &data.iefc_force[e0..e1],
                nefc,
                nv,
            );
        }
    }
    ctx.cost = cost;

    let sat_i32 = ConstraintState::Satisfied as i32;
    let cone_i32 = ConstraintState::Cone as i32;
    let state_slice = ctx_efc_state(data, ctx);
    ctx.nactive = 0;
    ctx.ncone = 0;
    if ctx.is_elliptic {
        for &st in state_slice {
            ctx.nactive += i32::from(st != sat_i32);
            ctx.ncone += i32::from(st == cone_i32);
        }
    } else {
        for &st in state_slice {
            ctx.nactive += i32::from(st != sat_i32);
        }
    }

    let mut gauss: Real = 0.0;
    if let Some(qacc_smooth) = ctx_qacc_smooth(data, ctx) {
        let smooth = ctx_qfrc_smooth(data, ctx);
        let qacc = ctx_qacc(data, ctx);
        for i in 0..nv {
            gauss += (ctx.ma[i] - smooth[i]) * (qacc[i] - qacc_smooth[i]) / 2.0;
        }
    }
    ctx.quad_gauss[0] = gauss;
    ctx.cost += gauss;
}

fn primal_update_grad(data: &MjData, ctx: &mut PrimalContext) {
    let nv = ctx.nv;
    let smooth: &[Real] = if ctx.flg_metric {
        &ctx.qfrc_eff[..nv]
    } else if ctx.island < 0 {
        &data.qfrc_smooth[..nv]
    } else {
        &data.ifrc_smooth[ctx.idofadr..ctx.idofadr + nv]
    };
    let constraint: &[Real] = if ctx.island < 0 {
        &data.qfrc_constraint[..nv]
    } else {
        &data.ifrc_constraint[ctx.idofadr..ctx.idofadr + nv]
    };

    let mut i = 0_usize;
    while i + 4 <= nv {
        let diff = v4_sub(
            v4_sub(v4_load(&ctx.ma[i..]), v4_load(&smooth[i..])),
            v4_load(&constraint[i..]),
        );
        v4_store(&mut ctx.grad[i..], diff);
        i += 4;
    }
    while i < nv {
        ctx.grad[i] = ctx.ma[i] - smooth[i] - constraint[i];
        i += 1;
    }
}

fn primal_update_mgrad(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    flg_newton: bool,
) {
    let nv = ctx.nv;

    if flg_newton {
        let l_factor = if ctx.ncone != 0 {
            &ctx.lcone
        } else {
            &ctx.l_mat
        };
        if ctx.is_sparse {
            if ctx.has_perm {
                for i in 0..nv {
                    ctx.cholscratch[idx(ctx.perm[i])] = ctx.grad[i];
                }
                chol_solve_sparse_in_place(
                    &mut ctx.cholscratch[..nv],
                    l_factor,
                    nv,
                    &ctx.l_rownnz,
                    &ctx.l_rowadr,
                    &ctx.l_colind,
                );
                for i in 0..nv {
                    ctx.mgrad[i] = ctx.cholscratch[idx(ctx.perm[i])];
                }
            } else {
                chol_solve_sparse(
                    &mut ctx.mgrad[..nv],
                    l_factor,
                    &ctx.grad[..nv],
                    nv,
                    &ctx.l_rownnz,
                    &ctx.l_rowadr,
                    &ctx.l_colind,
                );
            }
        } else {
            chol_solve(&mut ctx.mgrad[..nv], l_factor, &ctx.grad[..nv], nv);
        }
    } else if ctx.flg_metric && ctx.island < 0 {
        if ctx.has_ep_l {
            crate::metric::eff_prec_blocks(
                model,
                data,
                &mut ctx.mgrad[..nv],
                &ctx.grad[..nv],
                &ctx.ep_l[..ctx.nep],
            );
        } else {
            crate::metric::eff_prec(model, data, &mut ctx.mgrad[..nv], &ctx.grad[..nv]);
        }
    } else if ctx.flg_metric {
        let isl = idx(ctx.island);
        let l_opt = if ctx.has_ep_l {
            Some(&ctx.ep_l[..ctx.nep])
        } else {
            None
        };
        if ctx.copy_island {
            crate::metric::eff_prec_island(
                model,
                data,
                &mut ctx.mgrad[..nv],
                &ctx.grad[..nv],
                isl,
                l_opt,
                &ctx.isl_qld,
                &ctx.isl_qldiag_inv,
                &ctx.isl_m_rownnz,
                &ctx.isl_m_rowadr,
                &ctx.isl_m_colind,
            );
        } else if ctx.use_qh_monolithic_island {
            let qh = core::mem::take(&mut data.qH);
            let qh_inv = core::mem::take(&mut data.qHDiagInv);
            crate::metric::eff_prec_island(
                model,
                data,
                &mut ctx.mgrad[..nv],
                &ctx.grad[..nv],
                isl,
                l_opt,
                &qh,
                &qh_inv[..nv],
                &model.M_rownnz[..nv],
                &model.M_rowadr[..nv],
                &model.M_colind,
            );
            data.qH = qh;
            data.qHDiagInv = qh_inv;
        } else {
            let qld = core::mem::take(&mut data.qLD);
            let qld_inv = core::mem::take(&mut data.qLDiagInv);
            crate::metric::eff_prec_island(
                model,
                data,
                &mut ctx.mgrad[..nv],
                &ctx.grad[..nv],
                isl,
                l_opt,
                &qld,
                &qld_inv[..nv],
                &model.M_rownnz[..nv],
                &model.M_rowadr[..nv],
                &model.M_colind,
            );
            data.qLD = qld;
            data.qLDiagInv = qld_inv;
        }
    } else {
        copy(&mut ctx.mgrad[..nv], &ctx.grad[..nv]);
        if ctx.copy_island {
            solve_ld(
                &mut ctx.mgrad[..nv],
                &ctx.isl_qld,
                &ctx.isl_qldiag_inv,
                nv,
                1,
                &ctx.isl_m_rownnz,
                &ctx.isl_m_rowadr,
                &ctx.isl_m_colind,
                None,
            );
        } else {
            let (qld, qld_inv): (&[Real], &[Real]) = if ctx.use_qh_monolithic_island {
                (&data.qH, &data.qHDiagInv[..nv])
            } else {
                (&data.qLD, &data.qLDiagInv[..nv])
            };
            solve_ld(
                &mut ctx.mgrad[..nv],
                qld,
                qld_inv,
                nv,
                1,
                &model.M_rownnz[..nv],
                &model.M_rowadr[..nv],
                &model.M_colind,
                None,
            );
        }
    }
}

#[inline]
fn primal_update_gradient(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    flg_newton: bool,
) {
    primal_update_grad(data, ctx);
    primal_update_mgrad(model, data, ctx, flg_newton);
}

// ------------------------------ Primal Linesearch Preparation & Evaluation ------------------------------

#[inline]
fn load4x4(src: &[Real]) -> [V4; 4] {
    let mut dst = [
        v4_load(&src[0..]),
        v4_load(&src[4..]),
        v4_load(&src[8..]),
        v4_load(&src[12..]),
    ];
    let (r01, r23) = dst.split_at_mut(2);
    let (r0, r1) = r01.split_at_mut(1);
    let (r2, r3) = r23.split_at_mut(1);
    v4_transpose(&mut r0[0], &mut r1[0], &mut r2[0], &mut r3[0]);
    dst
}

#[inline]
fn load4x6(src: &[Real]) -> [V4; 6] {
    let mut r0 = v4_load(&src[0..]);
    let mut r1 = v4_load(&src[6..]);
    let mut r2 = v4_load(&src[12..]);
    let mut r3 = v4_load(&src[18..]);
    v4_transpose(&mut r0, &mut r1, &mut r2, &mut r3);
    [
        r0,
        r1,
        r2,
        r3,
        v4_set(src[4], src[10], src[16], src[22]),
        v4_set(src[5], src[11], src[17], src[23]),
    ]
}

#[inline]
fn store_cone4_header(
    w: &mut [Real],
    vq0: V4,
    vq1: V4,
    vq2: V4,
    j0: V4,
    d0: V4,
    v_uu: V4,
    vmu: V4,
) {
    let vhalf = v4_splat(0.5);
    let vone = v4_splat(1.0);
    let v_u0 = v4_mul(j0, vmu);
    let v_t0 = v4_sqrt(v_uu);
    let mu2 = v4_mul(vmu, vmu);
    let v_dm = v4_div(d0, v4_mul(mu2, v4_add(vone, mu2)));
    v4_store(&mut w[CONE4_Q0..], v4_mul(vhalf, vq0));
    v4_store(&mut w[CONE4_Q1..], vq1);
    v4_store(&mut w[CONE4_Q2..], v4_mul(vhalf, vq2));
    v4_store(&mut w[CONE4_U0..], v_u0);
    v4_store(&mut w[CONE4_T0..], v_t0);
    v4_store(&mut w[CONE4_DM..], v_dm);
    v4_store(&mut w[CONE4_MU..], vmu);
}

#[inline]
fn prepare_cone_quad4(
    w: &mut [Real],
    j_arr: &[V4],
    k_arr: &[V4],
    d_arr: &[V4],
    vf: &[V4],
    vmu: V4,
    dim: usize,
) {
    let dj0 = v4_mul(d_arr[0], j_arr[0]);
    let mut vq0 = v4_mul(j_arr[0], dj0);
    let mut vq1 = v4_mul(k_arr[0], dj0);
    let mut vq2 = v4_mul(v4_mul(k_arr[0], d_arr[0]), k_arr[0]);
    let mut v_uu = v4_splat(0.0);
    for j in 1..dim {
        let djj = v4_mul(d_arr[j], j_arr[j]);
        vq0 = v4_add(vq0, v4_mul(j_arr[j], djj));
        vq1 = v4_add(vq1, v4_mul(k_arr[j], djj));
        vq2 = v4_add(vq2, v4_mul(v4_mul(k_arr[j], d_arr[j]), k_arr[j]));
        let v_uj = v4_mul(j_arr[j], vf[j - 1]);
        v_uu = v4_add(v_uu, v4_mul(v_uj, v_uj));
    }
    store_cone4_header(w, vq0, vq1, vq2, j_arr[0], d_arr[0], v_uu, vmu);
    for j in 0..(dim - 1) {
        v4_store(&mut w[CONE4_F0 + 4 * j..], vf[j]);
    }
}

fn primal_prepare_elliptic3(data: &MjData, ctx: &mut PrimalContext, start: usize, end: usize) {
    let efc_d = ctx_efc_d(data, ctx);
    let efc_id = ctx_efc_id(data, ctx);
    let mut i = start;
    while i < end {
        let (j0, j1, j2) = v4_load4x3(&ctx.jaref[i..]);
        let (k0, k1, k2) = v4_load4x3(&ctx.jv[i..]);
        let (d0, d1, d2) = v4_load4x3(&efc_d[i..]);

        let c0 = &data.contact[idx(efc_id[i])];
        let c1 = &data.contact[idx(efc_id[i + 3])];
        let c2 = &data.contact[idx(efc_id[i + 6])];
        let c3 = &data.contact[idx(efc_id[i + 9])];

        let vmu = v4_set(c0.mu, c1.mu, c2.mu, c3.mu);
        let vf0 = v4_set(
            c0.friction[0],
            c1.friction[0],
            c2.friction[0],
            c3.friction[0],
        );
        let vf1 = v4_set(
            c0.friction[1],
            c1.friction[1],
            c2.friction[1],
            c3.friction[1],
        );

        let dj0 = v4_mul(d0, j0);
        let dj1 = v4_mul(d1, j1);
        let dj2 = v4_mul(d2, j2);
        let vq0 = v4_add(v4_add(v4_mul(j0, dj0), v4_mul(j1, dj1)), v4_mul(j2, dj2));
        let vq1 = v4_add(v4_add(v4_mul(k0, dj0), v4_mul(k1, dj1)), v4_mul(k2, dj2));
        let vq2 = v4_add(
            v4_add(v4_mul(v4_mul(k0, d0), k0), v4_mul(v4_mul(k1, d1), k1)),
            v4_mul(v4_mul(k2, d2), k2),
        );

        let v_u1 = v4_mul(j1, vf0);
        let v_u2 = v4_mul(j2, vf1);
        let v_uu = v4_add(v4_mul(v_u1, v_u1), v4_mul(v_u2, v_u2));

        let w = &mut ctx.quad[QUAD_STRIDE * i..];
        store_cone4_header(w, vq0, vq1, vq2, j0, d0, v_uu, vmu);
        v4_store(&mut w[CONE4_F0..], vf0);
        v4_store(&mut w[CONE4_F1..], vf1);

        i += 12;
    }
}

fn primal_prepare_elliptic4(data: &MjData, ctx: &mut PrimalContext, start: usize, end: usize) {
    let efc_d = ctx_efc_d(data, ctx);
    let efc_id = ctx_efc_id(data, ctx);
    let mut i = start;
    while i < end {
        let j_arr = load4x4(&ctx.jaref[i..]);
        let k_arr = load4x4(&ctx.jv[i..]);
        let d_arr = load4x4(&efc_d[i..]);

        let c0 = &data.contact[idx(efc_id[i])];
        let c1 = &data.contact[idx(efc_id[i + 4])];
        let c2 = &data.contact[idx(efc_id[i + 8])];
        let c3 = &data.contact[idx(efc_id[i + 12])];

        let vmu = v4_set(c0.mu, c1.mu, c2.mu, c3.mu);
        let mut f0 = v4_load3(&c0.friction);
        let mut f1 = v4_load3(&c1.friction);
        let mut f2 = v4_load3(&c2.friction);
        let mut f3 = v4_load3(&c3.friction);
        v4_transpose(&mut f0, &mut f1, &mut f2, &mut f3);
        let vf = [f0, f1, f2, f3];
        prepare_cone_quad4(
            &mut ctx.quad[QUAD_STRIDE * i..],
            &j_arr,
            &k_arr,
            &d_arr,
            &vf,
            vmu,
            4,
        );

        i += 16;
    }
}

fn primal_prepare_elliptic6(data: &MjData, ctx: &mut PrimalContext, start: usize, end: usize) {
    let efc_d = ctx_efc_d(data, ctx);
    let efc_id = ctx_efc_id(data, ctx);
    let mut i = start;
    while i < end {
        let j_arr = load4x6(&ctx.jaref[i..]);
        let k_arr = load4x6(&ctx.jv[i..]);
        let d_arr = load4x6(&efc_d[i..]);

        let c0 = &data.contact[idx(efc_id[i])];
        let c1 = &data.contact[idx(efc_id[i + 6])];
        let c2 = &data.contact[idx(efc_id[i + 12])];
        let c3 = &data.contact[idx(efc_id[i + 18])];

        let vmu = v4_set(c0.mu, c1.mu, c2.mu, c3.mu);
        let mut f0 = v4_load(&c0.friction);
        let mut f1 = v4_load(&c1.friction);
        let mut f2 = v4_load(&c2.friction);
        let mut f3 = v4_load(&c3.friction);
        v4_transpose(&mut f0, &mut f1, &mut f2, &mut f3);
        let f4 = v4_set(
            c0.friction[4],
            c1.friction[4],
            c2.friction[4],
            c3.friction[4],
        );
        let vf = [f0, f1, f2, f3, f4];
        prepare_cone_quad4(
            &mut ctx.quad[QUAD_STRIDE * i..],
            &j_arr,
            &k_arr,
            &d_arr,
            &vf,
            vmu,
            6,
        );

        i += 24;
    }
}

fn primal_prepare_elliptic_scalar(
    data: &MjData,
    ctx: &mut PrimalContext,
    start: usize,
    end: usize,
) {
    let efc_type = ctx_efc_type(data, ctx);
    let efc_id = ctx_efc_id(data, ctx);
    let efc_d = ctx_efc_d(data, ctx);
    let ell_type = ConstraintType::ContactElliptic as i32;

    let mut i = start;
    while i < end {
        if efc_type[i] != ell_type {
            i += 1;
            continue;
        }

        let jv = &ctx.jv[i..];
        let jaref = &ctx.jaref[i..];
        let d_slice = &efc_d[i..];
        let quad = &mut ctx.quad[QUAD_STRIDE * i..QUAD_STRIDE * i + 7];

        let dj0 = d_slice[0] * jaref[0];
        quad[0] = jaref[0] * dj0;
        quad[1] = jv[0] * dj0;
        quad[2] = jv[0] * d_slice[0] * jv[0];

        let con = &data.contact[idx(efc_id[i])];
        let dim = idx(con.dim).max(1);
        let mut uu: Real = 0.0;
        let mu = con.mu;
        let friction = &con.friction;

        for j in 1..dim {
            let djj = d_slice[j] * jaref[j];
            quad[0] += jaref[j] * djj;
            quad[1] += jv[j] * djj;
            quad[2] += jv[j] * d_slice[j] * jv[j];
            let uj = jaref[j] * friction[j - 1];
            uu += uj * uj;
        }

        quad[3] = jaref[0] * mu;
        quad[4] = jv[0] * mu;
        quad[5] = uu.sqrt();
        quad[6] = d_slice[0] / ((mu * mu) * (1.0 + (mu * mu)));
        quad[0] /= 2.0;
        quad[2] /= 2.0;

        i += dim;
    }
}

fn primal_prepare(data: &MjData, ctx: &mut PrimalContext) {
    let nv = ctx.nv;
    let ne = ctx.ne;
    let smooth = ctx_qfrc_smooth(data, ctx);
    let mut qg1 = dot(&ctx.search[..nv], &ctx.ma[..nv]) - dot(smooth, &ctx.search[..nv]);
    let mut qg2 = dot(&ctx.search[..nv], &ctx.mv[..nv]) / 2.0;

    if ne > 0 {
        let efc_d = ctx_efc_d(data, ctx);
        let vhalf = v4_splat(0.5);
        let mut eq1_v = v4_splat(0.0);
        let mut eq2_v = v4_splat(0.0);
        let mut i = 0_usize;
        while i + 4 <= ne {
            let vj0 = v4_load(&ctx.jaref[i..]);
            let vjv = v4_load(&ctx.jv[i..]);
            let vd = v4_load(&efc_d[i..]);
            eq1_v = v4_add(eq1_v, v4_mul(vjv, v4_mul(vd, vj0)));
            eq2_v = v4_add(eq2_v, v4_mul(vhalf, v4_mul(v4_mul(vjv, vd), vjv)));
            i += 4;
        }
        qg1 += v4_sum(eq1_v);
        qg2 += v4_sum(eq2_v);
        while i < ne {
            let jv_i = ctx.jv[i];
            let d_i = efc_d[i];
            qg1 += jv_i * (d_i * ctx.jaref[i]);
            qg2 += (jv_i * d_i * jv_i) / 2.0;
            i += 1;
        }
    }
    ctx.quad_gauss[1] = qg1;
    ctx.quad_gauss[2] = qg2;

    if !ctx.is_elliptic {
        return;
    }

    let nruns = ctx.ncone_runs;
    for r in 0..nruns {
        let run = ctx.cone_runs[r];
        match run.dim {
            3 => primal_prepare_elliptic3(data, ctx, run.start, run.end),
            4 => primal_prepare_elliptic4(data, ctx, run.start, run.end),
            6 => primal_prepare_elliptic6(data, ctx, run.start, run.end),
            _ => primal_prepare_elliptic_scalar(data, ctx, run.start, run.end),
        }
    }
}

#[inline]
fn friction_cost(x: Real, f: Real, rf: Real, d: Real) -> Real {
    if -rf < x && x < rf {
        d * x * x / 2.0
    } else if x <= -rf {
        f * (-rf / 2.0 - x)
    } else {
        f * (-rf / 2.0 + x)
    }
}

#[inline]
fn friction_cost_dif(start: Real, x: Real, f: Real, rf: Real, d: Real) -> Real {
    let state_start = if -rf < start && start < rf {
        0
    } else if start <= -rf {
        -1
    } else {
        1
    };
    let state_x = if -rf < x && x < rf {
        0
    } else if x <= -rf {
        -1
    } else {
        1
    };

    if state_start == 0 && state_x == 0 {
        return d * (x - start) * (x + start) / 2.0;
    }
    if state_start == -1 && state_x == -1 {
        return f * (start - x);
    }
    if state_start == 1 && state_x == 1 {
        return f * (x - start);
    }
    friction_cost(x, f, rf, d) - friction_cost(start, f, rf, d)
}

#[inline]
fn elliptic_zone(n_val: Real, t_val: Real, mu: Real) -> i32 {
    if t_val <= 0.0 {
        return if n_val < 0.0 { 2 } else { 1 };
    }
    if n_val >= mu * t_val {
        return 1;
    }
    if mu * n_val + t_val <= 0.0 {
        return 2;
    }
    3
}

fn elliptic_cost_dif(
    quad: &[Real],
    alpha: Real,
    mu: Real,
    n_val: Real,
    t_val: Real,
    tsqr_delta: Real,
) -> Real {
    let u0 = quad[3];
    let v0 = quad[4];
    let t0 = quad[5];
    let dm = quad[6];

    let zone0 = elliptic_zone(u0, t0, mu);
    let zone_alpha = elliptic_zone(n_val, t_val, mu);

    if zone0 == 1 && zone_alpha == 1 {
        return 0.0;
    }
    if zone0 == 2 && zone_alpha == 2 {
        return alpha * alpha * quad[2] + alpha * quad[1];
    }
    if zone0 == 3 && zone_alpha == 3 {
        let t_delta = tsqr_delta / (t_val + t0);
        let r_delta = alpha * v0 - mu * t_delta;
        let r0 = u0 - mu * t0;
        return dm * r_delta * (2.0 * r0 + r_delta) / 2.0;
    }
    if zone0 == 3 && zone_alpha == 2 {
        let dq = alpha * (alpha * quad[2] + quad[1]);
        let boundary0 = mu * u0 + t0;
        let gap0 = dm * boundary0 * boundary0 / 2.0;
        return dq + gap0;
    }
    if zone0 == 2 && zone_alpha == 3 {
        let dq = alpha * (alpha * quad[2] + quad[1]);
        let boundary = mu * n_val + t_val;
        let gap = dm * boundary * boundary / 2.0;
        return dq - gap;
    }
    if zone0 == 1 && zone_alpha == 2 {
        return alpha * alpha * quad[2] + alpha * quad[1] + quad[0];
    }
    if zone0 == 1 && zone_alpha == 3 {
        let r = n_val - mu * t_val;
        return dm * r * r / 2.0;
    }
    if zone0 == 3 && zone_alpha == 1 {
        let r0 = u0 - mu * t0;
        return -dm * r0 * r0 / 2.0;
    }
    if zone0 == 2 && zone_alpha == 1 {
        return -quad[0];
    }
    0.0
}

#[inline]
fn friction_cost4(vx: V4, m_q: Mask4, m_n: Mask4, vf: V4, vh_d: V4, vh_rf: V4) -> V4 {
    let vlin = v4_mul(vf, v4_select(m_n, v4_sub(vh_rf, vx), v4_add(vh_rf, vx)));
    v4_select(m_q, v4_mul(v4_mul(vh_d, vx), vx), vlin)
}

fn primal_eval_friction(
    data: &MjData,
    ctx: &PrimalContext,
    alpha: Real,
    cost: &mut Real,
    deriv: &mut [Real; 2],
) {
    let ne = ctx.ne;
    let nf = ctx.nf;
    let jaref_f = &ctx.jaref[ne..ne + nf];
    let jv_f = &ctx.jv[ne..ne + nf];
    let floss_f = &ctx_efc_frictionloss(data, ctx)[ne..ne + nf];
    let d_f = &ctx_efc_d(data, ctx)[ne..ne + nf];
    let r_f = &ctx_efc_r(data, ctx)[ne..ne + nf];

    let mut c_acc = *cost;
    let mut d0_acc = deriv[0];
    let mut d1_acc = deriv[1];
    let mut k = 0_usize;

    if nf >= 4 {
        let valpha = v4_splat(alpha);
        let vhalf = v4_splat(0.5);
        let vnhalf = v4_splat(-0.5);
        let vzero = v4_splat(0.0);

        while k + 4 <= nf {
            let vstart = v4_load(&jaref_f[k..]);
            let vdir = v4_load(&jv_f[k..]);
            let vx = v4_add(vstart, v4_mul(valpha, vdir));
            let vf = v4_load(&floss_f[k..]);
            let vd = v4_load(&d_f[k..]);
            let v_rf = v4_mul(v4_load(&r_f[k..]), vf);
            let vn_rf = v4_xorsign(v_rf, true, true, true, true);

            let ms_q = v4_and(v4_cmplt(vn_rf, vstart), v4_cmplt(vstart, v_rf));
            let ms_n = v4_cmple(vstart, vn_rf);
            let ms_p = v4_not(v4_or(ms_q, ms_n));

            let mx_q = v4_and(v4_cmplt(vn_rf, vx), v4_cmplt(vx, v_rf));
            let mx_n = v4_cmple(vx, vn_rf);
            let mx_p = v4_not(v4_or(mx_q, mx_n));

            let vfdir = v4_mul(vf, vdir);
            let vnfdir = v4_xorsign(vfdir, true, true, true, true);
            let vd0 = v4_select(
                mx_q,
                v4_mul(v4_mul(vd, vx), vdir),
                v4_select(mx_n, vnfdir, vfdir),
            );
            let vd1 = v4_select(mx_q, v4_mul(v4_mul(vd, vdir), vdir), vzero);

            let m_qq = v4_and(ms_q, mx_q);
            let m_nn = v4_and(ms_n, mx_n);
            let m_pp = v4_and(ms_p, mx_p);
            let vdx = v4_sub(vx, vstart);
            let vc_qq = v4_mul(v4_mul(v4_mul(vhalf, vd), vdx), v4_add(vx, vstart));
            let vc_ln = v4_mul(vf, v4_select(mx_n, v4_sub(vstart, vx), vdx));
            let mut vc = v4_select(m_qq, vc_qq, vc_ln);

            let m_diff = v4_not(v4_or(m_qq, v4_or(m_nn, m_pp)));
            if v4_any(m_diff) {
                let vh_d = v4_mul(vhalf, vd);
                let vh_rf = v4_mul(vnhalf, v_rf);
                let vcx = friction_cost4(vx, mx_q, mx_n, vf, vh_d, vh_rf);
                let vcs = friction_cost4(vstart, ms_q, ms_n, vf, vh_d, vh_rf);
                vc = v4_select(m_diff, v4_sub(vcx, vcs), vc);
            }

            c_acc = v4_addseq(c_acc, vc);
            d0_acc = v4_addseq(d0_acc, vd0);
            d1_acc = v4_addseq(d1_acc, vd1);
            k += 4;
        }
    }

    while k < nf {
        let start = jaref_f[k];
        let dir = jv_f[k];
        let x = start + alpha * dir;
        let f = floss_f[k];
        let d = d_f[k];
        let rf = r_f[k] * f;

        c_acc += friction_cost_dif(start, x, f, rf, d);
        if -rf < x && x < rf {
            d0_acc += d * x * dir;
            d1_acc += d * dir * dir;
        } else if x <= -rf {
            d0_acc += -f * dir;
        } else {
            d0_acc += f * dir;
        }
        k += 1;
    }

    *cost = c_acc;
    deriv[0] = d0_acc;
    deriv[1] = d1_acc;
}

fn primal_eval_unilateral(
    data: &MjData,
    ctx: &PrimalContext,
    alpha: Real,
    qg1: &mut Real,
    qg2: &mut Real,
    cost: &mut Real,
    deriv: &mut [Real; 2],
) {
    let u0 = ctx.ne + ctx.nf;
    if ctx.efc_cone_start <= u0 {
        return;
    }
    let nuni = ctx.efc_cone_start - u0;

    let jaref_u = &ctx.jaref[u0..u0 + nuni];
    let jv_u = &ctx.jv[u0..u0 + nuni];
    let d_u = &ctx_efc_d(data, ctx)[u0..u0 + nuni];
    let mut k = 0_usize;

    if nuni >= 4 {
        let qg_d0 = (2.0 * alpha * (*qg2) + (*qg1)) / 4.0;
        let valpha = v4_splat(alpha);
        let vhalf = v4_splat(0.5);
        let vzero = v4_splat(0.0);
        let mut acc_c = vzero;
        let mut acc_d0 = v4_splat(qg_d0);
        let mut acc_d1 = vzero;

        while k + 4 <= nuni {
            let vstart = v4_load(&jaref_u[k..]);
            let vjv = v4_load(&jv_u[k..]);
            let vd = v4_load(&d_u[k..]);
            let vstep = v4_mul(valpha, vjv);
            let vx = v4_add(vstart, vstep);
            let m_s = v4_cmplt(vstart, vzero);
            let m_x = v4_cmplt(vx, vzero);

            let vdjv = v4_mul(vd, vjv);
            acc_d0 = v4_add(acc_d0, v4_select(m_x, v4_mul(vx, vdjv), vzero));
            acc_d1 = v4_add(acc_d1, v4_select(m_x, v4_mul(vjv, vdjv), vzero));

            let va = v4_select(m_x, v4_select(m_s, vstep, vx), v4_sub(vzero, vstart));
            let vb = v4_select(m_x, v4_select(m_s, v4_add(vstart, vx), vx), vstart);
            let m_any = v4_or(m_s, m_x);
            acc_c = v4_add(
                acc_c,
                v4_select(m_any, v4_mul(vhalf, v4_mul(vd, v4_mul(va, vb))), vzero),
            );
            k += 4;
        }

        *cost += v4_sum(acc_c) + alpha * (alpha * (*qg2) + (*qg1));
        deriv[0] += v4_sum(acc_d0);
        deriv[1] += v4_sum(acc_d1) + 2.0 * (*qg2);
        *qg1 = 0.0;
        *qg2 = 0.0;
    }

    while k < nuni {
        let start = jaref_u[k];
        let jv = jv_u[k];
        let d = d_u[k];
        let step = alpha * jv;
        let x = start + step;
        if x < 0.0 {
            let djv = d * jv;
            deriv[0] += x * djv;
            deriv[1] += jv * djv;
            *cost += if start < 0.0 {
                d * step * (start + x) / 2.0
            } else {
                d * x * x / 2.0
            };
        } else if start < 0.0 {
            *cost -= d * start * start / 2.0;
        }
        k += 1;
    }
}

#[inline]
fn load_cone_state4(w: &[Real], k0: V4, valpha: V4, v_tsqr: V4) -> ConeState4 {
    let mu = v4_load(&w[CONE4_MU..]);
    let dm = v4_load(&w[CONE4_DM..]);
    let u0 = v4_load(&w[CONE4_U0..]);
    let v0 = v4_mul(k0, mu);
    let t0 = v4_load(&w[CONE4_T0..]);
    let n_val = v4_add(u0, v4_mul(valpha, v0));
    let t_val = v4_sqrt(v_tsqr);
    ConeState4 {
        mu,
        dm,
        u0,
        v0,
        t0,
        n_val,
        t_val,
    }
}

#[inline]
fn cross_sq4(a0: V4, a1: V4, b0: V4, b1: V4) -> V4 {
    let d = v4_sub(v4_mul(a0, b1), v4_mul(a1, b0));
    v4_mul(d, d)
}

#[inline]
fn half_dm_sq4(v_dm: V4, vx: V4, exact_scalar: bool) -> V4 {
    let vhalf = v4_splat(0.5);
    if exact_scalar {
        v4_mul(v4_mul(v4_mul(vhalf, v_dm), vx), vx)
    } else {
        v4_mul(vhalf, v4_mul(v_dm, v4_mul(vx, vx)))
    }
}

#[inline]
fn elliptic_zones4(s: &ConeState4, v_tsqr: V4) -> ConeZones4 {
    let vzero = v4_splat(0.0);
    let top0 = v4_cmpge(s.u0, v4_mul(s.mu, s.t0));
    let bot0 = v4_andnot(
        top0,
        v4_or(
            v4_cmple(s.t0, vzero),
            v4_cmple(v4_add(v4_mul(s.mu, s.u0), s.t0), vzero),
        ),
    );
    let mid0 = v4_not(v4_or(top0, bot0));

    let top = v4_cmpge(s.n_val, v4_mul(s.mu, s.t_val));
    let bot = v4_andnot(
        top,
        v4_or(
            v4_cmple(v_tsqr, vzero),
            v4_cmple(v4_add(v4_mul(s.mu, s.n_val), s.t_val), vzero),
        ),
    );
    let mid = v4_not(v4_or(top, bot));

    ConeZones4 {
        top0,
        bot0,
        mid0,
        top,
        bot,
        mid,
    }
}

#[inline]
fn elliptic_base_and_cross4(
    w: &[Real],
    valpha: V4,
    s: &ConeState4,
    z: &ConeZones4,
    exact_scalar: bool,
) -> (V4, V4, V4) {
    let vzero = v4_splat(0.0);
    let vq1 = v4_load(&w[CONE4_Q1..]);
    let vq2 = v4_load(&w[CONE4_Q2..]);
    let vdq = v4_mul(valpha, v4_add(v4_mul(valpha, vq2), vq1));
    let vdqbb = if exact_scalar {
        v4_add(v4_mul(v4_mul(valpha, valpha), vq2), v4_mul(valpha, vq1))
    } else {
        vdq
    };
    let mut c = v4_select(v4_and(z.bot0, z.bot), vdqbb, vzero);
    let v2q2 = v4_add(vq2, vq2);
    let vd0 = v4_select(
        z.bot,
        if exact_scalar {
            v4_add(v4_mul(v4_mul(v4_splat(2.0), valpha), vq2), vq1)
        } else {
            v4_add(v4_mul(valpha, v2q2), vq1)
        },
        vzero,
    );
    let vd1 = v4_select(z.bot, v2q2, vzero);

    let m_cross = v4_or(v4_xor(z.top0, z.top), v4_xor(z.bot0, z.bot));
    if v4_any(m_cross) {
        let vq0 = v4_load(&w[CONE4_Q0..]);
        let gap0 = half_dm_sq4(s.dm, v4_add(v4_mul(s.mu, s.u0), s.t0), exact_scalar);
        let gap = half_dm_sq4(s.dm, v4_add(v4_mul(s.mu, s.n_val), s.t_val), exact_scalar);
        let cm0 = half_dm_sq4(s.dm, v4_sub(s.u0, v4_mul(s.mu, s.t0)), exact_scalar);
        let cm = half_dm_sq4(s.dm, v4_sub(s.n_val, v4_mul(s.mu, s.t_val)), exact_scalar);

        c = v4_add(
            c,
            v4_select(v4_and(z.mid0, z.bot), v4_add(vdq, gap0), vzero),
        );
        c = v4_add(c, v4_select(v4_and(z.bot0, z.mid), v4_sub(vdq, gap), vzero));
        c = v4_add(
            c,
            v4_select(v4_and(z.top0, z.bot), v4_add(vdqbb, vq0), vzero),
        );
        c = v4_add(c, v4_select(v4_and(z.top0, z.mid), cm, vzero));
        c = v4_sub(c, v4_select(v4_and(z.mid0, z.top), cm0, vzero));
        c = v4_sub(c, v4_select(v4_and(z.bot0, z.top), vq0, vzero));
    }
    (c, vd0, vd1)
}

#[inline]
fn elliptic_mid_cost4(
    s: &ConeState4,
    valpha: V4,
    v_tsqr_delta: V4,
    m_mid0_mid: Mask4,
    exact_scalar: bool,
) -> V4 {
    let vzero = v4_splat(0.0);
    let safe_sum = v4_select(m_mid0_mid, v4_add(s.t_val, s.t0), v4_splat(1.0));
    let v_t_delta = v4_div(v4_select(m_mid0_mid, v_tsqr_delta, vzero), safe_sum);
    let vr_delta = v4_sub(v4_mul(valpha, s.v0), v4_mul(s.mu, v_t_delta));
    let vr0 = v4_sub(s.u0, v4_mul(s.mu, s.t0));
    let v2r0p = v4_add(v4_add(vr0, vr0), vr_delta);
    let vc_mid = if exact_scalar {
        v4_mul(v4_mul(v4_mul(v4_splat(0.5), s.dm), vr_delta), v2r0p)
    } else {
        v4_mul(v4_splat(0.5), v4_mul(s.dm, v4_mul(vr_delta, v2r0p)))
    };
    v4_select(m_mid0_mid, vc_mid, vzero)
}

#[inline]
fn elliptic_mid_deriv4(
    vd0: &mut V4,
    vd1: &mut V4,
    s: &ConeState4,
    v_t1: V4,
    v_nt: V4,
    vdet: V4,
    m_mid: Mask4,
    exact_scalar: bool,
) {
    let vzero = v4_splat(0.0);
    let d_nm_t = v4_sub(s.v0, v4_mul(s.mu, v_t1));
    let v_nm_t = v4_sub(s.n_val, v4_mul(s.mu, s.t_val));
    let mid_d0 = if exact_scalar {
        v4_mul(v4_mul(s.dm, v_nm_t), d_nm_t)
    } else {
        v4_mul(s.dm, v4_mul(v_nm_t, d_nm_t))
    };
    let mid_d1 = v4_mul(
        s.dm,
        v4_sub(
            v4_mul(d_nm_t, d_nm_t),
            v4_mul(v4_sub(v_nt, s.mu), v4_mul(s.mu, vdet)),
        ),
    );
    *vd0 = v4_add(*vd0, v4_select(m_mid, mid_d0, vzero));
    *vd1 = v4_add(*vd1, v4_select(m_mid, mid_d1, vzero));
}

fn primal_eval_elliptic3(
    ctx: &PrimalContext,
    start: usize,
    end: usize,
    alpha: Real,
    cost: &mut Real,
    deriv: &mut [Real; 2],
) {
    let valpha = v4_splat(alpha);
    let vzero = v4_splat(0.0);
    let mut acc_cost = vzero;
    let mut acc_d0 = vzero;
    let mut acc_d1 = vzero;

    let mut i = start;
    while i < end {
        let w = &ctx.quad[QUAD_STRIDE * i..];
        let (_j0, j1, j2) = v4_load4x3(&ctx.jaref[i..]);
        let (k0, k1, k2) = v4_load4x3(&ctx.jv[i..]);

        let vf0 = v4_load(&w[CONE4_F0..]);
        let vf1 = v4_load(&w[CONE4_F1..]);
        let v_u1 = v4_mul(j1, vf0);
        let v_v1 = v4_mul(k1, vf0);
        let v_w1 = v4_add(v_u1, v4_mul(valpha, v_v1));

        let v_u2 = v4_mul(j2, vf1);
        let v_v2 = v4_mul(k2, vf1);
        let v_w2 = v4_add(v_u2, v4_mul(valpha, v_v2));

        let v_tsqr = v4_add(v4_mul(v_w1, v_w1), v4_mul(v_w2, v_w2));
        let s = load_cone_state4(w, k0, valpha, v_tsqr);
        let z = elliptic_zones4(&s, v_tsqr);
        let (mut vc, mut vd0, mut vd1) = elliptic_base_and_cross4(w, valpha, &s, &z, false);

        let m_mid0_mid = v4_and(z.mid0, z.mid);
        if v4_any(m_mid0_mid) {
            let v_tsqr_delta = v4_add(
                v4_mul(v4_mul(valpha, v_v1), v4_add(v_u1, v_w1)),
                v4_mul(v4_mul(valpha, v_v2), v4_add(v_u2, v_w2)),
            );
            vc = v4_add(
                vc,
                elliptic_mid_cost4(&s, valpha, v_tsqr_delta, m_mid0_mid, false),
            );
        }
        acc_cost = v4_add(acc_cost, vc);

        if v4_any(z.mid) {
            let safe_t = v4_select(z.mid, s.t_val, v4_splat(1.0));
            let v_tinv = v4_select(z.mid, v4_div(v4_splat(1.0), safe_t), vzero);
            let v_wv = v4_add(v4_mul(v_w1, v_v1), v4_mul(v_w2, v_v2));
            let vdet = cross_sq4(v4_mul(v_w1, v_tinv), v4_mul(v_w2, v_tinv), v_v1, v_v2);
            elliptic_mid_deriv4(
                &mut vd0,
                &mut vd1,
                &s,
                v4_mul(v_wv, v_tinv),
                v4_mul(s.n_val, v_tinv),
                vdet,
                z.mid,
                false,
            );
        }
        acc_d0 = v4_add(acc_d0, vd0);
        acc_d1 = v4_add(acc_d1, vd1);

        i += 12;
    }

    *cost += v4_sum(acc_cost);
    deriv[0] += v4_sum(acc_d0);
    deriv[1] += v4_sum(acc_d1);
}

fn eval_elliptic_dim4(
    ctx: &PrimalContext,
    start: usize,
    end: usize,
    alpha: Real,
    cost: &mut Real,
    deriv: &mut [Real; 2],
    dim: usize,
) {
    let nd = dim - 1;
    let valpha = v4_splat(alpha);
    let vzero = v4_splat(0.0);
    let mut c_acc = *cost;
    let mut d0_acc = deriv[0];
    let mut d1_acc = deriv[1];

    let mut i = start;
    while i < end {
        let w = &ctx.quad[QUAD_STRIDE * i..];
        let mut j_arr = [[0.0 as Real; 4]; 6];
        let mut k_arr = [[0.0 as Real; 4]; 6];
        if dim == 4 {
            let j4 = load4x4(&ctx.jaref[i..]);
            let k4 = load4x4(&ctx.jv[i..]);
            j_arr[..4].copy_from_slice(&j4);
            k_arr[..4].copy_from_slice(&k4);
        } else {
            j_arr = load4x6(&ctx.jaref[i..]);
            k_arr = load4x6(&ctx.jv[i..]);
        }

        let mut u_arr = [[0.0 as Real; 4]; 5];
        let mut v_arr = [[0.0 as Real; 4]; 5];
        let mut w_arr = [[0.0 as Real; 4]; 5];
        let mut v_tsqr = vzero;
        for j in 0..nd {
            let vfj = v4_load(&w[CONE4_F0 + 4 * j..]);
            u_arr[j] = v4_mul(j_arr[j + 1], vfj);
            v_arr[j] = v4_mul(k_arr[j + 1], vfj);
            w_arr[j] = v4_add(u_arr[j], v4_mul(valpha, v_arr[j]));
            v_tsqr = v4_add(v_tsqr, v4_mul(w_arr[j], w_arr[j]));
        }
        let s = load_cone_state4(w, k_arr[0], valpha, v_tsqr);
        let z = elliptic_zones4(&s, v_tsqr);
        let (mut vc, mut vd0, mut vd1) = elliptic_base_and_cross4(w, valpha, &s, &z, true);

        let m_mid0_mid = v4_and(z.mid0, z.mid);
        if v4_any(m_mid0_mid) {
            let mut v_tsqr_delta = vzero;
            for j in 0..nd {
                v_tsqr_delta = v4_add(
                    v_tsqr_delta,
                    v4_mul(v4_mul(valpha, v_arr[j]), v4_add(u_arr[j], w_arr[j])),
                );
            }
            vc = v4_add(
                vc,
                elliptic_mid_cost4(&s, valpha, v_tsqr_delta, m_mid0_mid, true),
            );
        }

        if v4_any(z.mid) {
            let safe_t = v4_select(z.mid, s.t_val, v4_splat(1.0));
            let mut v_wv = vzero;
            let mut what = [[0.0 as Real; 4]; 5];
            for j in 0..nd {
                v_wv = v4_add(v_wv, v4_mul(w_arr[j], v_arr[j]));
                what[j] = v4_div(w_arr[j], safe_t);
            }
            let mut vdet = vzero;
            for j in 0..nd {
                for k in (j + 1)..nd {
                    vdet = v4_add(vdet, cross_sq4(what[j], what[k], v_arr[j], v_arr[k]));
                }
            }
            elliptic_mid_deriv4(
                &mut vd0,
                &mut vd1,
                &s,
                v4_div(v_wv, safe_t),
                v4_div(s.n_val, safe_t),
                vdet,
                z.mid,
                true,
            );
        }

        c_acc = v4_addseq(c_acc, vc);
        d0_acc = v4_addseq(d0_acc, vd0);
        d1_acc = v4_addseq(d1_acc, vd1);
        i += 4 * dim;
    }

    *cost = c_acc;
    deriv[0] = d0_acc;
    deriv[1] = d1_acc;
}

fn primal_eval_elliptic_scalar(
    data: &MjData,
    ctx: &PrimalContext,
    start: usize,
    end: usize,
    alpha: Real,
    cost: &mut Real,
    deriv: &mut [Real; 2],
) {
    let efc_type = ctx_efc_type(data, ctx);
    let efc_id = ctx_efc_id(data, ctx);
    let efc_d = ctx_efc_d(data, ctx);
    let ell_type = ConstraintType::ContactElliptic as i32;

    let mut i = start;
    while i < end {
        if efc_type[i] == ell_type {
            let con = &data.contact[idx(efc_id[i])];
            let jaref = &ctx.jaref[i..];
            let jv = &ctx.jv[i..];
            let friction = &con.friction;
            let quad = &ctx.quad[QUAD_STRIDE * i..QUAD_STRIDE * i + 7];
            let dim = idx(con.dim).max(1);
            let mu = con.mu;

            let u0 = quad[3];
            let v0 = quad[4];
            let dm = quad[6];

            let n_val = u0 + alpha * v0;
            let mut v_tan = [0.0 as Real; 5];
            let mut w_tan = [0.0 as Real; 5];
            let mut tsqr: Real = 0.0;
            let mut wv: Real = 0.0;
            let mut tsqr_delta: Real = 0.0;
            let m_tan = dim.saturating_sub(1);
            for j in 0..m_tan {
                let uj = jaref[j + 1] * friction[j];
                let vj = jv[j + 1] * friction[j];
                let wj = uj + alpha * vj;
                v_tan[j] = vj;
                w_tan[j] = wj;
                tsqr += wj * wj;
                wv += wj * vj;
                tsqr_delta += alpha * vj * (uj + wj);
            }
            let t_val = tsqr.sqrt();

            *cost += elliptic_cost_dif(quad, alpha, mu, n_val, t_val, tsqr_delta);

            if tsqr <= 0.0 {
                if n_val < 0.0 {
                    deriv[0] += 2.0 * alpha * quad[2] + quad[1];
                    deriv[1] += 2.0 * quad[2];
                }
            } else if n_val >= mu * t_val {
                // Top zone: zero force and derivatives.
            } else if mu * n_val + t_val <= 0.0 {
                deriv[0] += 2.0 * alpha * quad[2] + quad[1];
                deriv[1] += 2.0 * quad[2];
            } else {
                let mut what = [0.0 as Real; 5];
                for j in 0..m_tan {
                    what[j] = w_tan[j] / t_val;
                }
                let mut det: Real = 0.0;
                for j in 0..m_tan {
                    for k in (j + 1)..m_tan {
                        let djk = what[j] * v_tan[k] - what[k] * v_tan[j];
                        det += djk * djk;
                    }
                }
                let n1 = v0;
                let t1 = wv / t_val;
                deriv[0] += dm * (n_val - mu * t_val) * (n1 - mu * t1);
                deriv[1] +=
                    dm * ((n1 - mu * t1) * (n1 - mu * t1) + (n_val / t_val - mu) * (-mu * det));
            }

            i += dim;
        } else {
            let start_j = ctx.jaref[i];
            let jv = ctx.jv[i];
            let d = efc_d[i];
            let step = alpha * jv;
            let x = start_j + step;

            if x < 0.0 {
                let djv = d * jv;
                deriv[0] += x * djv;
                deriv[1] += jv * djv;
                *cost += if start_j < 0.0 {
                    d * step * (start_j + x) / 2.0
                } else {
                    d * x * x / 2.0
                };
            } else if start_j < 0.0 {
                *cost -= d * start_j * start_j / 2.0;
            }
            i += 1;
        }
    }
}

fn primal_eval(data: &MjData, ctx: &mut PrimalContext, p: &mut PrimalPnt) {
    let mut cost: Real = 0.0;
    let alpha = p.alpha;
    let mut deriv = [0.0 as Real; 2];

    let mut qg1 = ctx.quad_gauss[1];
    let mut qg2 = ctx.quad_gauss[2];

    if ctx.nf > 0 {
        primal_eval_friction(data, ctx, alpha, &mut cost, &mut deriv);
    }

    primal_eval_unilateral(data, ctx, alpha, &mut qg1, &mut qg2, &mut cost, &mut deriv);

    if ctx.is_elliptic {
        let nruns = ctx.ncone_runs;
        for r in 0..nruns {
            let run = ctx.cone_runs[r];
            match run.dim {
                3 => primal_eval_elliptic3(ctx, run.start, run.end, alpha, &mut cost, &mut deriv),
                4 => eval_elliptic_dim4(ctx, run.start, run.end, alpha, &mut cost, &mut deriv, 4),
                6 => eval_elliptic_dim4(ctx, run.start, run.end, alpha, &mut cost, &mut deriv, 6),
                _ => primal_eval_elliptic_scalar(
                    data, ctx, run.start, run.end, alpha, &mut cost, &mut deriv,
                ),
            }
        }
    }

    cost += alpha * alpha * qg2 + alpha * qg1;
    deriv[0] += 2.0 * alpha * qg2 + qg1;
    deriv[1] += 2.0 * qg2;

    if deriv[1] <= 0.0 {
        deriv[1] = MJ_MINVAL;
    }

    p.cost = cost;
    p.deriv = deriv;
    ctx.ls_iter += 1;
}

// ------------------------------ Primal Linesearch & Matrix-Vector Products ------------------------------

#[inline]
#[allow(clippy::float_cmp)]
fn primal_better_pnt(a: PrimalPnt, b: PrimalPnt) -> PrimalPnt {
    if a.cost < b.cost || (a.cost == b.cost && a.deriv[0].abs() <= b.deriv[0].abs()) {
        a
    } else {
        b
    }
}

fn primal_secant_alpha(
    pl: &PrimalPnt,
    pr: &PrimalPnt,
    wl: Real,
    wr: Real,
    used_mid: &mut bool,
) -> Real {
    let lo = pl.alpha;
    let hi = pr.alpha;

    let gl = wl * pl.deriv[0];
    let gr = wr * pr.deriv[0];
    let denom = gr - gl;

    if denom > MJ_MINVAL {
        let t = mju_clip(-gl / denom, 0.1, 0.9);
        let cand = lo + t * (hi - lo);
        if cand > lo && cand < hi {
            *used_mid = false;
            return cand;
        }
    }

    *used_mid = true;
    (lo + hi) / 2.0
}

#[allow(clippy::float_cmp)]
fn primal_search_bracket(
    data: &MjData,
    ctx: &mut PrimalContext,
    p1: &PrimalPnt,
    p2: &PrimalPnt,
    gtol: Real,
    slopescl: Real,
    ls_iterations: i32,
    improvement: &mut Real,
) -> Real {
    const TIER_NEWTON: i32 = 0;
    const TIER_SECANT: i32 = 1;
    const TIER_MIDPOINT: i32 = 2;

    let opposite_sign =
        (p1.deriv[0] < 0.0 && p2.deriv[0] > 0.0) || (p1.deriv[0] > 0.0 && p2.deriv[0] < 0.0);
    if !opposite_sign {
        let best = primal_better_pnt(*p1, *p2);
        if best.cost < 0.0 {
            ctx.ls_result = 4;
            ctx.ls_slope = best.deriv[0].abs() * slopescl;
            *improvement = -best.cost;
            return best.alpha;
        }
        ctx.ls_result = 5;
        return 0.0;
    }

    let (mut pl, mut pr, mut tried_l, mut tried_r) = if p1.alpha < p2.alpha {
        (*p1, *p2, false, true)
    } else {
        (*p2, *p1, true, false)
    };

    let mut weight_l: Real = 1.0;
    let mut weight_r: Real = 1.0;
    let mut tier = TIER_NEWTON;
    let mut newton_streak = 0_i32;

    while ctx.ls_iter < ls_iterations {
        let lo = pl.alpha;
        let hi = pr.alpha;
        let width = hi - lo;
        let mid = (lo + hi) / 2.0;

        if width <= 0.0 || mid <= lo || mid >= hi {
            let best = primal_better_pnt(pl, pr);
            if best.cost < 0.0 {
                ctx.ls_result = 0;
                ctx.ls_slope = best.deriv[0].abs() * slopescl;
                *improvement = -best.cost;
                return best.alpha;
            }
            ctx.ls_result = 7;
            return 0.0;
        }

        let mut alpha = mid;
        let mut used_mid = false;
        let mut used_newton = false;
        let mut newton_from_left = false;
        let mut prev_slope: Real = 0.0;

        if tier == TIER_NEWTON {
            let mut alpha_l: Real = 0.0;
            let mut valid_l = false;
            if !tried_l {
                alpha_l = pl.alpha - pl.deriv[0] / pl.deriv[1];
                valid_l = alpha_l > lo && alpha_l < hi;
            }

            let mut alpha_r: Real = 0.0;
            let mut valid_r = false;
            if !tried_r {
                alpha_r = pr.alpha - pr.deriv[0] / pr.deriv[1];
                valid_r = alpha_r > lo && alpha_r < hi;
            }

            if valid_l && (!valid_r || -pl.deriv[0] <= pr.deriv[0]) {
                alpha = alpha_l;
                tried_l = true;
                used_newton = true;
                newton_from_left = true;
                prev_slope = -pl.deriv[0];
            } else if valid_r {
                alpha = alpha_r;
                tried_r = true;
                used_newton = true;
                newton_from_left = false;
                prev_slope = pr.deriv[0];
            } else {
                tier = TIER_SECANT;
            }
        }

        if tier == TIER_SECANT {
            alpha = primal_secant_alpha(&pl, &pr, weight_l, weight_r, &mut used_mid);
        } else if tier == TIER_MIDPOINT {
            alpha = mid;
            used_mid = true;
        }

        let mut pnew = PrimalPnt {
            alpha,
            cost: 0.0,
            deriv: [0.0, 0.0],
        };
        primal_eval(data, ctx, &mut pnew);

        if pnew.deriv[0].abs() < gtol || pnew.deriv[0] == 0.0 {
            if pnew.cost < 0.0 {
                ctx.ls_slope = pnew.deriv[0].abs() * slopescl;
                *improvement = -pnew.cost;
                return pnew.alpha;
            }
            ctx.ls_result = 7;
            return 0.0;
        }

        if pnew.deriv[0] <= pl.deriv[0] || pnew.deriv[0] >= pr.deriv[0] {
            if used_mid || alpha == mid {
                if pnew.cost < 0.0 {
                    ctx.ls_result = 0;
                    ctx.ls_slope = pnew.deriv[0].abs() * slopescl;
                    *improvement = -pnew.cost;
                    return pnew.alpha;
                }
                ctx.ls_result = 7;
                return 0.0;
            }
            tier = TIER_MIDPOINT;
            continue;
        }

        if pnew.deriv[0] < 0.0 {
            pl = pnew;
            tried_l = false;
            weight_l = 1.0;
            if weight_r > MJ_MINVAL {
                weight_r /= 2.0;
            }
        } else {
            pr = pnew;
            tried_r = false;
            weight_r = 1.0;
            if weight_l > MJ_MINVAL {
                weight_l /= 2.0;
            }
        }

        let new_width = pr.alpha - pl.alpha;
        if used_mid || new_width <= width / 2.0 {
            tier = TIER_NEWTON;
            newton_streak = 0;
        } else if used_newton {
            newton_streak += 1;
            let flipped = if newton_from_left {
                pnew.deriv[0] > 0.0
            } else {
                pnew.deriv[0] < 0.0
            };
            let fast_drop = flipped || (pnew.deriv[0].abs() <= prev_slope / 2.0);
            if !fast_drop || newton_streak >= 3 {
                tier = TIER_SECANT;
            }
        } else {
            tier = TIER_MIDPOINT;
        }
    }

    let best = primal_better_pnt(pl, pr);
    if best.cost < 0.0 {
        ctx.ls_result = 4;
        ctx.ls_slope = best.deriv[0].abs() * slopescl;
        *improvement = -best.cost;
        return best.alpha;
    }
    ctx.ls_result = 5;
    0.0
}

fn primal_mul_mtilde(
    model: &MjModel,
    data: &mut MjData,
    ctx: &PrimalContext,
    res: &mut [Real],
    vec: &[Real],
) {
    let nv = ctx.nv;
    mul_sym_vec_sparse(
        &mut res[..nv],
        ctx_m_val(data, ctx),
        &vec[..nv],
        nv,
        ctx_m_rownnz(model, ctx),
        ctx_m_rowadr(model, ctx),
        ctx_m_colind(model, ctx),
    );
    if ctx.flg_metric {
        if ctx.island < 0 {
            crate::metric::eff_mul_add(model, data, &mut res[..nv], &vec[..nv], true);
        } else {
            crate::metric::eff_mul_add_island(
                model,
                data,
                &mut res[..nv],
                &vec[..nv],
                idx(ctx.island),
            );
        }
    }
}

fn primal_mul_j(data: &MjData, ctx: &PrimalContext, res: &mut [Real], vec: &[Real]) {
    let nefc = ctx.nefc;
    let nv = ctx.nv;
    if ctx.is_sparse {
        mul_mat_vec_sparse(
            &mut res[..nefc],
            ctx_j_val(data, ctx),
            &vec[..nv],
            nefc,
            ctx_j_rownnz(data, ctx),
            ctx_j_rowadr(data, ctx),
            ctx_j_colind(data, ctx),
            Some(ctx_j_rowsuper(data, ctx)),
        );
    } else {
        mul_mat_vec(&mut res[..nefc], ctx_j_val(data, ctx), &vec[..nv], nefc, nv);
    }
}

#[allow(clippy::float_cmp)]
fn primal_search(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    tolerance: Real,
    ls_iterations: i32,
    improvement: &mut Real,
) -> Real {
    let nv = ctx.nv;

    ctx.ls_iter = 0;
    ctx.ls_result = 0;
    ctx.ls_slope = 1.0;
    *improvement = 0.0;

    let snorm = norm(&ctx.search[..nv]);
    ctx.snorm = snorm;
    if snorm < MJ_MINVAL {
        ctx.ls_result = 1;
        return 0.0;
    }

    let gtol = tolerance * snorm / ctx.scale;
    let slopescl = ctx.scale / snorm;

    // Compute `Mv = Mtilde * search` and `Jv = J * search`.
    let mut mv_buf = core::mem::take(&mut ctx.mv);
    let search_buf = core::mem::take(&mut ctx.search);
    primal_mul_mtilde(model, data, ctx, &mut mv_buf[..nv], &search_buf[..nv]);
    let mut jv_buf = core::mem::take(&mut ctx.jv);
    primal_mul_j(data, ctx, &mut jv_buf[..ctx.nefc], &search_buf[..nv]);
    ctx.mv = mv_buf;
    ctx.jv = jv_buf;
    ctx.search = search_buf;

    primal_prepare(data, ctx);

    let mut p0 = PrimalPnt {
        alpha: 0.0,
        cost: 0.0,
        deriv: [0.0, 0.0],
    };
    primal_eval(data, ctx, &mut p0);

    let mut p1 = PrimalPnt {
        alpha: p0.alpha - p0.deriv[0] / p0.deriv[1],
        cost: 0.0,
        deriv: [0.0, 0.0],
    };
    primal_eval(data, ctx, &mut p1);

    if p1.deriv[0].abs() < gtol && (p1.alpha == 0.0 || p1.cost < 0.0) {
        ctx.ls_result = if p1.alpha == 0.0 { 2 } else { 0 };
        ctx.ls_slope = p1.deriv[0].abs() * slopescl;
        *improvement = -p1.cost;
        return p1.alpha;
    }

    let dir: Real = if p1.deriv[0] < 0.0 { 1.0 } else { -1.0 };
    let bracketed =
        (p0.deriv[0] < 0.0 && p1.deriv[0] > 0.0) || (p0.deriv[0] > 0.0 && p1.deriv[0] < 0.0);

    let mut p2 = p0;
    let mut nstep = 0_i32;
    while p1.deriv[0] * dir <= -gtol && ctx.ls_iter < ls_iterations {
        let next = p1.alpha - p1.deriv[0] / p1.deriv[1];
        if bracketed {
            let in_bracket = if p1.alpha > 0.0 {
                next > 0.0 && next < p1.alpha
            } else {
                next < 0.0 && next > p1.alpha
            };
            if !in_bracket || nstep >= 2 {
                break;
            }
        }

        p2 = p1;
        nstep += 1;
        p1.alpha = next;
        primal_eval(data, ctx, &mut p1);

        if p1.deriv[0].abs() < gtol && p1.cost < 0.0 {
            ctx.ls_slope = p1.deriv[0].abs() * slopescl;
            *improvement = -p1.cost;
            return p1.alpha;
        }
    }

    if bracketed && p1.deriv[0] * dir < 0.0 {
        p2 = p0;
    }

    if !bracketed && p1.deriv[0] * dir < 0.0 && ctx.ls_iter >= ls_iterations {
        ctx.ls_result = 3;
        ctx.ls_slope = p1.deriv[0].abs() * slopescl;
        *improvement = -p1.cost;
        return p1.alpha;
    }

    primal_search_bracket(
        data,
        ctx,
        &p1,
        &p2,
        gtol,
        slopescl,
        ls_iterations,
        improvement,
    )
}

// ------------------------------ Primal Hessian Assembly & Supernode MD Ordering ------------------------------

const PRIMAL_MD_MINNV: usize = 64;
const PRIMAL_MD_MAXBLK: usize = 8192;
const PRIMAL_MD_MINFLOP: usize = 50_000;
const PRIMAL_MD_MINSAVE: usize = 25_000;

#[inline]
const fn primal_sqr_scratch_bytes(nv: usize, nefc: usize) -> usize {
    let sym_bytes = stack_frame_bytes()
        + 2 * stack_bytes(nv * size_of::<i32>(), align_of::<i32>())
        + stack_bytes(nefc * size_of::<i32>(), align_of::<i32>());
    let num_bytes =
        stack_frame_bytes() + stack_bytes(8 * nv * size_of::<Real>(), align_of::<Real>());
    if sym_bytes >= num_bytes {
        sym_bytes
    } else {
        num_bytes
    }
}

#[inline]
fn primal_loop_scratch_bytes(model: &MjModel, data: &MjData, ctx: &PrimalContext) -> usize {
    let sqr_bytes = if ctx.is_sparse {
        primal_sqr_scratch_bytes(ctx.nv, ctx.nefc)
    } else {
        0
    };
    let mul_bytes = if ctx.flg_metric {
        crate::metric::eff_mul_add_scratch(model, data)
    } else {
        0
    };
    let prec_bytes = if ctx.flg_metric {
        crate::metric::eff_prec_scratch(model, data)
    } else {
        0
    };
    sqr_bytes.max(mul_bytes.max(prec_bytes))
}

/// Group contiguous `DoFs` belonging to the same body into supernode blocks of size `<= 3` (`primalDofBlocks`).
fn primal_dof_blocks(
    model: &MjModel,
    data: &MjData,
    ctx: &PrimalContext,
    mut out: Option<(&mut [i32], &mut [i32], &mut [i32])>,
) -> usize {
    let nv = ctx.nv;
    let idof2dof = if ctx.island >= 0 {
        let start = idx(data.island_idofadr[idx(ctx.island)]);
        Some(&data.map_idof2dof[start..start + nv])
    } else {
        None
    };

    let mut nb = 0_usize;
    let mut i = 0_usize;
    while i < nv {
        let gdof = idof2dof.map_or(i, |m| idx(m[i]));
        let body = model.dof_bodyid[gdof];
        let mut s = 1_usize;
        while s < 3 && i + s < nv {
            let gdof_s = idof2dof.map_or(i + s, |m| idx(m[i + s]));
            if model.dof_bodyid[gdof_s] != body {
                break;
            }
            s += 1;
        }
        if let Some((ref mut bstart, ref mut bsz, ref mut dof2blk)) = out {
            bstart[nb] = to_i32(i);
            bsz[nb] = to_i32(s);
            for a in 0..s {
                dof2blk[i + a] = to_i32(nb);
            }
        }
        nb += 1;
        i += s;
    }
    nb
}

/// Count reverse-Cholesky `nL` and `flops` on block graph `adj` under `bperm` (or natural order
/// when `None`) via the block elimination tree (`primalBlockElimFlops`).
fn primal_block_elim_flops(
    nb: usize,
    words: usize,
    adj: &[u64],
    bsz: &[i32],
    bperm_and_order: Option<(&[i32], &mut [i32])>,
    parent: &mut [i32],
    flag: &mut [i32],
    wsum: &mut [i32],
    n_h_upper_out: Option<&mut usize>,
    n_l_out: Option<&mut usize>,
    fill_out: Option<&mut i32>,
) -> usize {
    let bperm_opt: Option<(&[i32], &[i32])> = if let Some((bperm, order)) = bperm_and_order {
        for b in 0..nb {
            order[idx(bperm[b])] = to_i32(b);
        }
        Some((bperm, &*order))
    } else {
        None
    };

    let mut n_h_upper = 0_usize;
    let mut n_l = 0_usize;
    let mut fill_blks = 0_i32;

    for q in (0..nb).rev() {
        let bq = bperm_opt.map_or(q, |(_, order)| idx(order[q]));
        let q_i32 = to_i32(q);
        parent[q] = -1;
        flag[q] = q_i32;
        wsum[q] = 0;
        let sq = idx(bsz[bq]);
        n_h_upper += sq * (sq + 1) / 2;
        let aq = &adj[bq * words..(bq + 1) * words];
        let w0 = if bperm_opt.is_some() { 0 } else { q >> 6 };
        for w in w0..words {
            let mut bits = aq[w];
            if bperm_opt.is_none() && w == w0 {
                bits &= ((!0_u64) << (q & 63)) << 1;
            }
            while bits != 0 {
                let bu = (w << 6) + (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                let mut p = bperm_opt.map_or(bu, |(bperm, _)| idx(bperm[bu]));
                if p <= q {
                    continue;
                }
                n_h_upper += sq * idx(bsz[bu]);
                let mut hop = 0_i32;
                while flag[p] != q_i32 {
                    flag[p] = q_i32;
                    wsum[p] += to_i32(sq);
                    fill_blks += hop;
                    hop = 1;
                    let par = parent[p];
                    if par == -1 {
                        parent[p] = q_i32;
                        break;
                    }
                    p = idx(par);
                }
            }
        }
    }

    let mut flops = 0_usize;
    for p in 0..nb {
        let bp = bperm_opt.map_or(p, |(_, order)| idx(order[p]));
        let w = idx(wsum[p]);
        let s = idx(bsz[bp]);
        for a in 1..=s {
            let lnnz = w + a;
            n_l += lnnz;
            flops += lnnz * lnnz;
        }
    }

    if let Some(out) = n_h_upper_out {
        *out = n_h_upper;
    }
    if let Some(out) = n_l_out {
        *out = n_l;
    }
    if let Some(out) = fill_out {
        *out = fill_blks;
    }
    flops
}

/// Try seeding block permutation from model-level static ordering `model.efmC_perm` (`primalSeedModelPerm`).
fn primal_seed_model_perm(
    model: &MjModel,
    data: &MjData,
    ctx: &PrimalContext,
    nb: usize,
    bstart: &[i32],
    bsz: &[i32],
    dof2blk: &[i32],
    bperm: &mut [i32],
) -> bool {
    let nefm_c_vert = mjsize_usize(model.nefmCvert);
    if nefm_c_vert == 0 || model.efmC_perm.is_empty() || model.efmC_perm[0] < 0 {
        return false;
    }
    let nv = ctx.nv;
    let nv_i32 = to_i32(nv);
    let model_nv = mjsize_usize(model.nv);
    let island = ctx.island;
    let idofadr = if island >= 0 {
        data.island_idofadr[idx(island)]
    } else {
        0
    };

    bperm[..nb].fill(-1);
    let mut nseeded = 0_usize;
    for t in 0..nefm_c_vert.min(model.efmC_perm.len()) {
        let gdof_raw = model.efmC_perm[t];
        if gdof_raw < 0 {
            break;
        }
        let gdof = idx(gdof_raw);
        if gdof >= model_nv {
            continue;
        }
        if island >= 0 && data.tree_island[idx(model.dof_treeid[gdof])] != island {
            continue;
        }
        let ldof_raw = if island >= 0 {
            data.map_dof2idof[gdof] - idofadr
        } else {
            gdof_raw
        };
        if ldof_raw >= 0 && ldof_raw < nv_i32 {
            let ldof = idx(ldof_raw);
            let b = idx(dof2blk[ldof]);
            if bstart[b] == ldof_raw && bsz[b] == 3 && bperm[b] < 0 {
                bperm[b] = to_i32(nseeded);
                nseeded += 1;
            }
        }
    }
    if nseeded < 4 {
        return false;
    }
    let unseeded = nb - nseeded;
    if unseeded > 0 {
        let unseeded_i32 = to_i32(unseeded);
        let mut u = 0_i32;
        for slot in &mut bperm[..nb] {
            if *slot >= 0 {
                *slot += unseeded_i32;
            } else {
                *slot = u;
                u += 1;
            }
        }
    }
    true
}

/// Set symmetric block adjacency bits for strict lower-triangle entries of a `CSR` matrix (`addLowerBlockEdges`).
fn add_lower_block_edges(
    adj: &mut [u64],
    words: usize,
    nv: usize,
    dof2blk: &[i32],
    rowadr: &[i32],
    rownnz: &[i32],
    colind: &[i32],
) {
    for r in 0..nv {
        let br = idx(dof2blk[r]);
        let start = idx(rowadr[r]);
        let end = start + idx(rownnz[r]);
        let r_i32 = to_i32(r);
        for &c_raw in &colind[start..end] {
            if c_raw >= r_i32 {
                break;
            }
            let bc = idx(dof2blk[idx(c_raw)]);
            if bc != br {
                adj[br * words + (bc >> 6)] |= 1_u64 << (bc & 63);
                adj[bc * words + (br >> 6)] |= 1_u64 << (br & 63);
            }
        }
    }
}

/// Compute minimum-degree `DoF` ordering on supernode blocks and adopt it if Cholesky flops drop (`primalTryReorder`).
fn primal_try_reorder(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    cg_bytes: usize,
    loop_bytes: usize,
    reorder: &mut ReorderScratch,
) {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    if model.nflex <= 0
        || !(PRIMAL_MD_MINNV..=3 * PRIMAL_MD_MAXBLK).contains(&nv)
        || (ctx.n_s == 0 && nefc < 16)
    {
        return;
    }
    let nb = primal_dof_blocks(model, data, ctx, None);
    if nb <= 4 || nb > PRIMAL_MD_MAXBLK {
        return;
    }

    let words = nb.div_ceil(64);
    let perm_bytes = stack_bytes(nv * size_of::<i32>(), align_of::<i32>());
    let md_int_cnt = 10 * nb + words + nv;
    let md_bit_cnt = (nb + 2) * words;
    let md_scratch = stack_frame_bytes()
        + stack_bytes(md_int_cnt * size_of::<i32>(), align_of::<i32>())
        + stack_bytes(md_bit_cnt * size_of::<u64>(), align_of::<u64>());
    if data.arena.bytes_available() < perm_bytes + md_scratch.max(cg_bytes + loop_bytes) {
        return;
    }

    record_stack_alloc::<i32>(data, nv);
    reuse_zero(&mut reorder.perm, nv);
    let mut n_h_blk_upper = 0_usize;
    let mut n_l_perm = 0_usize;
    let lflops_nat: usize;
    let mut lflops_perm = 0_usize;
    let mut md_ok = false;

    // Build supernode block graph, count natural Cholesky flops, and compute block ordering.
    let mark = data.arena.mark_stack();
    record_stack_alloc::<i32>(data, md_int_cnt);
    record_stack_alloc::<u64>(data, md_bit_cnt);
    {
        reuse_zero(&mut reorder.bstart, nb);
        reuse_zero(&mut reorder.bsz, nb);
        reuse_zero(&mut reorder.bperm, nb);
        reuse_zero(&mut reorder.order, nb);
        reuse_zero(&mut reorder.row_blks, nb);
        reuse_zero(&mut reorder.deg_scratch, 5 * nb + words);
        reuse_zero(&mut reorder.dof2blk, nv);
        reuse_zero(&mut reorder.adj, nb * words);
        reuse_zero(&mut reorder.row_bits, words);
        reuse_zero(&mut reorder.nz_bits, words);

        primal_dof_blocks(
            model,
            data,
            ctx,
            Some((
                reorder.bstart.as_mut_slice(),
                reorder.bsz.as_mut_slice(),
                reorder.dof2blk.as_mut_slice(),
            )),
        );

        let perm = reorder.perm.as_mut_slice();
        let bstart = reorder.bstart.as_slice();
        let bsz = reorder.bsz.as_slice();
        let dof2blk = reorder.dof2blk.as_slice();
        let row_blks = reorder.row_blks.as_mut_slice();
        let deg_scratch = reorder.deg_scratch.as_mut_slice();
        let adj = reorder.adj.as_mut_slice();
        let row_bits = reorder.row_bits.as_mut_slice();
        let nz_bits = reorder.nz_bits.as_mut_slice();

        add_lower_block_edges(
            adj,
            words,
            nv,
            dof2blk,
            ctx_m_rowadr(model, ctx),
            ctx_m_rownnz(model, ctx),
            ctx_m_colind(model, ctx),
        );
        if ctx.n_s > 0 {
            add_lower_block_edges(
                adj,
                words,
                nv,
                dof2blk,
                &ctx.s_rowadr,
                &ctx.s_rownnz,
                &ctx.s_colind,
            );
        }

        let mut has_dyn_edges = false;
        let j_rowadr = ctx_j_rowadr(data, ctx);
        let j_rownnz = ctx_j_rownnz(data, ctx);
        let j_colind = ctx_j_colind(data, ctx);
        let j_rowsuper = ctx_j_rowsuper(data, ctx);
        let mut i = 0_usize;
        while i < nefc {
            let adr = idx(j_rowadr[i]);
            let nnz = idx(j_rownnz[i]);
            let mut k = 0_usize;
            let mut prev = -1_i32;
            for j in 0..nnz {
                let b_raw = dof2blk[idx(j_colind[adr + j])];
                if b_raw != prev {
                    row_blks[k] = idx(b_raw);
                    k += 1;
                    prev = b_raw;
                }
            }
            if k > 1 {
                let check_new = i >= ctx.ne || k > 2;
                if k <= 16 {
                    for a in 0..k {
                        let ba = row_blks[a];
                        for &bc in &row_blks[(a + 1)..k] {
                            let mask = 1_u64 << (bc & 63);
                            if check_new && (adj[ba * words + (bc >> 6)] & mask) == 0 {
                                has_dyn_edges = true;
                            }
                            adj[ba * words + (bc >> 6)] |= mask;
                            adj[bc * words + (ba >> 6)] |= 1_u64 << (ba & 63);
                        }
                    }
                } else {
                    if check_new {
                        has_dyn_edges = true;
                    }
                    row_bits.fill(0);
                    for &ba in &row_blks[..k] {
                        row_bits[ba >> 6] |= 1_u64 << (ba & 63);
                    }
                    for &ba in &row_blks[..k] {
                        let aa = &mut adj[ba * words..(ba + 1) * words];
                        for w in 0..words {
                            aa[w] |= row_bits[w];
                        }
                        aa[ba >> 6] &= !(1_u64 << (ba & 63));
                    }
                }
            }
            let step = if j_rowsuper.is_empty() {
                1
            } else {
                1 + idx(j_rowsuper[i])
            };
            i += step;
        }

        let mut fill_blks = 0_i32;
        {
            let (parent, rest) = deg_scratch.split_at_mut(nb);
            let (flag, wsum) = rest.split_at_mut(nb);
            lflops_nat = primal_block_elim_flops(
                nb,
                words,
                adj,
                bsz,
                None,
                parent,
                flag,
                &mut wsum[..nb],
                Some(&mut n_h_blk_upper),
                None,
                Some(&mut fill_blks),
            );
        }

        if fill_blks != 0 && lflops_nat >= PRIMAL_MD_MINFLOP {
            if !has_dyn_edges
                && primal_seed_model_perm(
                    model,
                    data,
                    ctx,
                    nb,
                    bstart,
                    bsz,
                    dof2blk,
                    reorder.bperm.as_mut_slice(),
                )
            {
                let (parent, rest) = deg_scratch.split_at_mut(nb);
                let (flag, wsum) = rest.split_at_mut(nb);
                lflops_perm = primal_block_elim_flops(
                    nb,
                    words,
                    adj,
                    bsz,
                    Some((reorder.bperm.as_slice(), reorder.order.as_mut_slice())),
                    parent,
                    flag,
                    &mut wsum[..nb],
                    None,
                    Some(&mut n_l_perm),
                    None,
                );
                md_ok = 5 * lflops_perm < 4 * lflops_nat;
            }
            if !md_ok {
                md_ok = min_degree(
                    reorder.bperm.as_mut_slice(),
                    adj,
                    nb,
                    Some(bsz),
                    &mut n_l_perm,
                    &mut lflops_perm,
                    lflops_nat,
                    deg_scratch,
                    nz_bits,
                );
            }
            if md_ok {
                for b in 0..nb {
                    reorder.order[idx(reorder.bperm[b])] = to_i32(b);
                }
                let mut cursor = 0_i32;
                for pos in 0..nb {
                    let b = idx(reorder.order[pos]);
                    let s0 = idx(bstart[b]);
                    let sv = idx(bsz[b]);
                    for a in 0..sv {
                        perm[s0 + a] = cursor;
                        cursor += 1;
                    }
                }
            }
        }
    }
    let _ = data.arena.free_stack(mark);

    let n_m = idx(ctx_m_rowadr(model, ctx)[nv - 1] + ctx_m_rownnz(model, ctx)[nv - 1]);
    let n_j = ctx.n_j;
    let saved = lflops_nat.saturating_sub(lflops_perm);
    if !md_ok || saved < PRIMAL_MD_MINSAVE || saved <= 16 * (n_j + n_m + ctx.n_s) {
        return;
    }

    let n_p_int = 2 * n_j + 5 * nv + n_m;
    let n_p_num = 2 * n_j + n_m;
    let p_bytes = stack_bytes(n_p_int * size_of::<i32>(), align_of::<i32>())
        + stack_bytes(n_p_num * size_of::<Real>(), align_of::<Real>());
    let s_scratch = if ctx.n_s > 0 {
        stack_frame_bytes()
            + stack_bytes((3 * nv + 1 + ctx.n_s) * size_of::<i32>(), align_of::<i32>())
            + stack_bytes(ctx.n_s * size_of::<Real>(), align_of::<Real>())
    } else {
        0
    };
    let j_scratch = if nefc > 0 {
        stack_frame_bytes() + stack_bytes((nv + nefc) * size_of::<i32>(), align_of::<i32>())
    } else {
        0
    };
    let n_h_cap = n_h_blk_upper + n_m + ctx.n_s;
    let h_cap_bytes = stack_bytes(n_h_cap * size_of::<Real>(), align_of::<Real>())
        + stack_bytes(2 * n_h_cap * size_of::<i32>(), align_of::<i32>());
    let n_lp_int = 3 * n_l_perm + 2 * nv;
    let n_lp_num = if ctx.is_elliptic {
        2 * n_l_perm
    } else {
        n_l_perm
    };
    let lp_bytes = stack_bytes(n_lp_int * size_of::<i32>(), align_of::<i32>())
        + stack_bytes(n_lp_num * size_of::<Real>(), align_of::<Real>());
    let chol_count_bytes =
        stack_frame_bytes() + 2 * stack_bytes(nv * size_of::<i32>(), align_of::<i32>());
    let chol_fill_bytes =
        stack_frame_bytes() + 3 * stack_bytes(nv * size_of::<i32>(), align_of::<i32>());
    let after_h = (cg_bytes + chol_count_bytes.max(loop_bytes))
        .max(lp_bytes + chol_fill_bytes.max(loop_bytes));
    let after_p = s_scratch.max(j_scratch).max(h_cap_bytes + after_h);
    if data.arena.bytes_available() < p_bytes + after_p.max(cg_bytes + loop_bytes) {
        return;
    }

    record_stack_alloc::<i32>(data, n_p_int);
    record_stack_alloc::<Real>(data, n_p_num);
    ctx.has_perm = true;
    reuse_slice(&mut ctx.perm, &reorder.perm[..nv]);
    reuse_zero(&mut ctx.hj_colind, n_j);
    reuse_zero(&mut ctx.hj, n_j);
    reuse_zero(&mut ctx.hjt_rownnz, nv);
    reuse_zero(&mut ctx.hjt_rowadr, nv);
    reuse_zero(&mut ctx.hjt_rowsuper, nv);
    reuse_zero(&mut ctx.hjt_colind, n_j);
    reuse_zero(&mut ctx.hjt, n_j);
    reuse_zero(&mut ctx.hm_rownnz, nv);
    reuse_zero(&mut ctx.hm_rowadr, nv);
    reuse_zero(&mut ctx.hm_colind, n_m);
    reuse_zero(&mut ctx.hm, n_m);

    // Permute rows of `JT` into `HJT` and scatter into sorted `HJ` in a single pass.
    if nefc > 0 {
        let j_mark = data.arena.mark_stack();
        record_stack_alloc::<i32>(data, nv + nefc);
        reuse_zero(&mut reorder.invperm, nv);
        let invperm = reorder.invperm.as_mut_slice();
        for r in 0..nv {
            invperm[idx(ctx.perm[r])] = r;
        }
        let j_rowadr_src = if ctx.copy_island {
            &ctx.isl_j_rowadr[..nefc]
        } else {
            &data.efc_J_rowadr[..nefc]
        };
        reuse_zero(&mut reorder.hj_pos, nefc);
        let hj_pos = reorder.hj_pos.as_mut_slice();
        for (dst, &a) in hj_pos.iter_mut().zip(j_rowadr_src) {
            *dst = idx(a);
        }

        let mut hjt_adr = 0_usize;
        for r in 0..nv {
            let r_old = invperm[r];
            let nnz = idx(ctx.jt_rownnz[r_old]);
            let src_adr = idx(ctx.jt_rowadr[r_old]);
            ctx.hjt_rownnz[r] = to_i32(nnz);
            ctx.hjt_rowadr[r] = to_i32(hjt_adr);
            let r_i32 = to_i32(r);
            for k in 0..nnz {
                let row_i = ctx.jt_colind[src_adr + k];
                let v = ctx.jt[src_adr + k];
                ctx.hjt_colind[hjt_adr + k] = row_i;
                ctx.hjt[hjt_adr + k] = v;
                let w = hj_pos[idx(row_i)];
                hj_pos[idx(row_i)] = w + 1;
                ctx.hj_colind[w] = r_i32;
                ctx.hj[w] = v;
            }
            hjt_adr += nnz;
        }

        ctx.hjt_rowsuper[nv - 1] = 0;
        for r in (0..(nv - 1)).rev() {
            let r_old = invperm[r];
            let matched = if invperm[r + 1] == r_old + 1 {
                ctx.jt_rowsuper[r_old] > 0
            } else if ctx.hjt_rownnz[r] == ctx.hjt_rownnz[r + 1] {
                let nnz = idx(ctx.hjt_rownnz[r]);
                let a0 = idx(ctx.hjt_rowadr[r]);
                let a1 = idx(ctx.hjt_rowadr[r + 1]);
                nnz == 0 || ctx.hjt_colind[a0..a0 + nnz] == ctx.hjt_colind[a1..a1 + nnz]
            } else {
                false
            };
            ctx.hjt_rowsuper[r] = if matched {
                ctx.hjt_rowsuper[r + 1] + 1
            } else {
                0
            };
        }
        let _ = data.arena.free_stack(j_mark);
    } else {
        ctx.hjt_rownnz.fill(0);
        ctx.hjt_rowadr.fill(0);
        ctx.hjt_rowsuper.fill(0);
    }

    // Permute lower-triangular `M` and discrete metric `S`.
    let (m_rownnz_src, m_rowadr_src, m_colind_src, m_val_src) = if ctx.copy_island {
        (
            ctx.isl_m_rownnz.as_slice(),
            ctx.isl_m_rowadr.as_slice(),
            ctx.isl_m_colind.as_slice(),
            ctx.isl_m.as_slice(),
        )
    } else {
        (
            &model.M_rownnz[..nv],
            &model.M_rowadr[..nv],
            model.M_colind.as_slice(),
            data.M.as_slice(),
        )
    };
    permute_lower_csr(
        nv,
        &ctx.perm,
        &mut ctx.hm_rownnz,
        &mut ctx.hm_rowadr,
        &mut ctx.hm_colind,
        &mut ctx.hm,
        m_rownnz_src,
        m_rowadr_src,
        m_colind_src,
        m_val_src,
    );

    if ctx.n_s > 0 {
        let s_mark = data.arena.mark_stack();
        let n_sp_int = 3 * nv + 1 + ctx.n_s;
        record_stack_alloc::<i32>(data, n_sp_int);
        record_stack_alloc::<Real>(data, ctx.n_s);

        reuse_zero(&mut reorder.col_adr, nv + 1);
        reuse_zero(&mut reorder.col_pos, nv);
        reuse_zero(&mut reorder.row_cnt, nv);
        reuse_zero(&mut reorder.tmp_row, ctx.n_s);
        reuse_zero(&mut reorder.tmp_val, ctx.n_s);
        let col_adr = reorder.col_adr.as_mut_slice();
        let col_pos = reorder.col_pos.as_mut_slice();
        let row_cnt = reorder.row_cnt.as_mut_slice();
        let tmp_row = reorder.tmp_row.as_mut_slice();
        let tmp_val = reorder.tmp_val.as_mut_slice();

        for r in 0..nv {
            let pr = idx(ctx.perm[r]);
            let start = idx(ctx.s_rowadr[r]);
            let end = start + idx(ctx.s_rownnz[r]);
            for j in start..end {
                let pc = idx(ctx.perm[idx(ctx.s_colind[j])]);
                let (u, w) = if pr < pc { (pr, pc) } else { (pc, pr) };
                col_pos[u] += 1;
                row_cnt[w] += 1;
            }
        }
        let mut cadr = 0_usize;
        for u in 0..nv {
            col_adr[u] = cadr;
            let cn = col_pos[u];
            col_pos[u] = cadr;
            cadr += cn;
        }
        col_adr[nv] = cadr;

        for r in 0..nv {
            let pr = idx(ctx.perm[r]);
            let start = idx(ctx.s_rowadr[r]);
            let end = start + idx(ctx.s_rownnz[r]);
            for j in start..end {
                let pc = idx(ctx.perm[idx(ctx.s_colind[j])]);
                let (u, w) = if pr < pc { (pr, pc) } else { (pc, pr) };
                let slot = col_pos[u];
                col_pos[u] = slot + 1;
                tmp_row[slot] = w;
                tmp_val[slot] = ctx.s_val[j];
            }
        }

        let mut radr = 0_usize;
        for w in 0..nv {
            let rn = row_cnt[w];
            ctx.s_rownnz[w] = to_i32(rn);
            ctx.s_rowadr[w] = to_i32(radr);
            col_pos[w] = radr;
            radr += rn;
        }
        for u in 0..nv {
            let u_i32 = to_i32(u);
            for j in col_adr[u]..col_adr[u + 1] {
                let w = tmp_row[j];
                let slot = col_pos[w];
                col_pos[w] = slot + 1;
                ctx.s_colind[slot] = u_i32;
                ctx.s_val[slot] = tmp_val[j];
            }
        }
        let _ = data.arena.free_stack(s_mark);
    }
}

/// Allocate and compute the primal `Hessian` (`H = Mtilde + J^T * D * J`) and symbolic
/// reverse-Cholesky structure; returns `false` if `data.arena` is exhausted (`MakeHessian`).
fn make_hessian(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    hess: &mut HessianScratch,
) -> bool {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    let arena_info = i32::try_from(data.narena.max(0)).unwrap_or(i32::MAX);

    ctx.has_perm = false;

    let cg_bytes = if ctx.has_ltj {
        0
    } else {
        stack_bytes(2 * nv * size_of::<Real>(), align_of::<Real>())
    };
    let loop_bytes = primal_loop_scratch_bytes(model, data, ctx);

    let quad_i32 = ConstraintState::Quadratic as i32;
    {
        let efc_state = ctx_efc_state(data, ctx);
        let efc_d = ctx_efc_d(data, ctx);
        for i in 0..nefc {
            ctx.d_vec[i] = if efc_state[i] == quad_i32 {
                efc_d[i]
            } else {
                0.0
            };
        }
    }

    ctx.n_s = 0;
    if ctx.flg_metric {
        let metric_bytes = crate::metric::eff_lower_scratch(nv, ctx.s_nr1, ctx.s_n_r);
        if data.arena.bytes_available() < metric_bytes.max(cg_bytes + loop_bytes) {
            warning(data, WarningType::CnstrFull, arena_info);
            return false;
        }
        ctx.n_s = crate::metric::eff_lower(
            model,
            data,
            ctx.island,
            false,
            ctx.s_nr1,
            ctx.s_n_r,
            ctx.s_con_k,
            &mut ctx.s_rownnz,
            &mut ctx.s_rowadr,
            &mut ctx.s_colind,
            &mut ctx.s_val,
        );
    }

    if ctx.is_sparse {
        if data.arena.bytes_available() < cg_bytes + loop_bytes {
            warning(data, WarningType::CnstrFull, arena_info);
            return false;
        }

        primal_try_reorder(model, data, ctx, cg_bytes, loop_bytes, &mut hess.reorder);

        {
            let mut h_rownnz = core::mem::take(&mut ctx.h_rownnz);
            let mut h_rowadr = core::mem::take(&mut ctx.h_rowadr);
            let j_rownnz: &[i32] = if ctx.copy_island {
                &ctx.isl_j_rownnz
            } else {
                &data.efc_J_rownnz[..nefc]
            };
            let j_rowadr: &[i32] = if ctx.copy_island {
                &ctx.isl_j_rowadr
            } else {
                &data.efc_J_rowadr[..nefc]
            };
            let hj_colind: &[i32] = if ctx.has_perm {
                &ctx.hj_colind
            } else if ctx.copy_island {
                &ctx.isl_j_colind
            } else {
                &data.efc_J_colind
            };
            let j_rowsuper: &[i32] = if ctx.copy_island {
                &ctx.isl_j_rowsuper
            } else {
                &data.efc_J_rowsuper[..nefc]
            };
            ctx.n_h = sqr_mat_td_sparse_symbolic_impl(
                &mut h_rownnz,
                &mut h_rowadr,
                None,
                None,
                nefc,
                nv,
                j_rownnz,
                j_rowadr,
                hj_colind,
                Some(j_rowsuper),
                ctx_hjt_rownnz(ctx),
                ctx_hjt_rowadr(ctx),
                ctx_hjt_colind(ctx),
                Some(ctx_hjt_rowsuper(ctx)),
                &mut data.arena,
                &mut hess.sqr,
            );
            ctx.h_rownnz = h_rownnz;
            ctx.h_rowadr = h_rowadr;
        }

        if nv > 0 {
            ctx.n_h += idx(ctx_hm_rowadr(model, ctx)[nv - 1] + ctx_hm_rownnz(model, ctx)[nv - 1]);
        }
        ctx.n_h += ctx.n_s;

        let h_bytes = stack_bytes(ctx.n_h * size_of::<Real>(), align_of::<Real>())
            + stack_bytes(2 * ctx.n_h * size_of::<i32>(), align_of::<i32>());
        let chol_count_bytes =
            stack_frame_bytes() + 2 * stack_bytes(nv * size_of::<i32>(), align_of::<i32>());
        if data.arena.bytes_available() < h_bytes + cg_bytes + chol_count_bytes.max(loop_bytes) {
            warning(data, WarningType::CnstrFull, arena_info);
            return false;
        }

        record_stack_alloc::<Real>(data, ctx.n_h);
        record_stack_alloc::<i32>(data, 2 * ctx.n_h);
        reuse_zero(&mut ctx.h_mat, ctx.n_h);
        ctx.has_h = true;
        reuse_zero(&mut ctx.h_colind, ctx.n_h);
        reuse_zero(&mut ctx.ht_colind, ctx.n_h);

        let mut shift = 0_i32;
        for r in 0..nv.saturating_sub(1) {
            let s_nnz = if ctx.n_s > 0 { ctx.s_rownnz[r] } else { 0 };
            shift += ctx_hm_rownnz(model, ctx)[r] + s_nnz;
            ctx.h_rowadr[r + 1] += shift;
        }

        {
            let mut h_rownnz = core::mem::take(&mut ctx.h_rownnz);
            let mut h_rowadr = core::mem::take(&mut ctx.h_rowadr);
            let mut h_colind = core::mem::take(&mut ctx.h_colind);
            let mut h_mat = core::mem::take(&mut ctx.h_mat);
            let d_vec = core::mem::take(&mut ctx.d_vec);

            let j_rownnz: &[i32] = if ctx.copy_island {
                &ctx.isl_j_rownnz
            } else {
                &data.efc_J_rownnz[..nefc]
            };
            let j_rowadr: &[i32] = if ctx.copy_island {
                &ctx.isl_j_rowadr
            } else {
                &data.efc_J_rowadr[..nefc]
            };
            let hj_colind: &[i32] = if ctx.has_perm {
                &ctx.hj_colind
            } else if ctx.copy_island {
                &ctx.isl_j_colind
            } else {
                &data.efc_J_colind
            };
            let j_rowsuper: &[i32] = if ctx.copy_island {
                &ctx.isl_j_rowsuper
            } else {
                &data.efc_J_rowsuper[..nefc]
            };
            let hj_val: &[Real] = if ctx.has_perm {
                &ctx.hj
            } else if ctx.copy_island {
                &ctx.isl_j
            } else {
                &data.efc_J
            };

            let _ = sqr_mat_td_sparse_symbolic_impl(
                &mut h_rownnz,
                &mut h_rowadr,
                Some(&mut h_colind),
                None,
                nefc,
                nv,
                j_rownnz,
                j_rowadr,
                hj_colind,
                Some(j_rowsuper),
                ctx_hjt_rownnz(ctx),
                ctx_hjt_rowadr(ctx),
                ctx_hjt_colind(ctx),
                Some(ctx_hjt_rowsuper(ctx)),
                &mut data.arena,
                &mut hess.sqr,
            );

            sqr_mat_td_sparse_numeric_impl(
                &mut h_mat,
                nv,
                &h_rownnz,
                &h_rowadr,
                &h_colind,
                None,
                hj_val,
                j_rownnz,
                j_rowadr,
                hj_colind,
                ctx_hjt_val(ctx),
                ctx_hjt_rownnz(ctx),
                ctx_hjt_rowadr(ctx),
                ctx_hjt_colind(ctx),
                Some(ctx_hjt_rowsuper(ctx)),
                Some(&d_vec[..nefc]),
                &mut data.arena,
                &mut hess.sqr,
            );

            add_to_mat_sparse(
                &mut h_mat,
                &mut h_rownnz,
                &h_rowadr,
                &mut h_colind,
                nv,
                ctx_hm_val(data, ctx),
                ctx_hm_rownnz(model, ctx),
                ctx_hm_rowadr(model, ctx),
                ctx_hm_colind(model, ctx),
            );

            if ctx.n_s > 0 {
                add_to_mat_sparse(
                    &mut h_mat,
                    &mut h_rownnz,
                    &h_rowadr,
                    &mut h_colind,
                    nv,
                    &ctx.s_val,
                    &ctx.s_rownnz,
                    &ctx.s_rowadr,
                    &ctx.s_colind,
                );
            }

            ctx.h_rownnz = h_rownnz;
            ctx.h_rowadr = h_rowadr;
            ctx.h_colind = h_colind;
            ctx.h_mat = h_mat;
            ctx.d_vec = d_vec;
        }

        transpose_sparse(
            None,
            &[],
            nv,
            nv,
            Some(&mut ctx.ht_rownnz),
            &mut ctx.ht_rowadr,
            &mut ctx.ht_colind,
            None,
            &ctx.h_rownnz,
            &ctx.h_rowadr,
            &ctx.h_colind,
            None,
        );

        ctx.n_l = chol_factor_symbolic(
            None,
            &mut ctx.l_rownnz,
            &mut ctx.l_rowadr,
            None,
            &mut ctx.lt_rownnz,
            &mut ctx.lt_rowadr,
            None,
            None,
            &ctx.ht_rownnz,
            &ctx.ht_rowadr,
            &ctx.ht_colind,
            nv,
            data,
            &mut hess.chol,
        );

        let n_l_int = 3 * ctx.n_l + 2 * nv;
        let n_l_num = if ctx.is_elliptic {
            2 * ctx.n_l
        } else {
            ctx.n_l
        };
        let l_bytes = stack_bytes(n_l_int * size_of::<i32>(), align_of::<i32>())
            + stack_bytes(n_l_num * size_of::<Real>(), align_of::<Real>());
        let chol_fill_bytes =
            stack_frame_bytes() + 3 * stack_bytes(nv * size_of::<i32>(), align_of::<i32>());
        if data.arena.bytes_available() < l_bytes + chol_fill_bytes.max(loop_bytes) {
            warning(data, WarningType::CnstrFull, arena_info);
            return false;
        }

        record_stack_alloc::<i32>(data, n_l_int);
        record_stack_alloc::<Real>(data, n_l_num);
        reuse_zero(&mut ctx.l_colind, ctx.n_l);
        reuse_zero(&mut ctx.lt_colind, ctx.n_l);
        reuse_zero(&mut ctx.lt_map, ctx.n_l);
        reuse_zero(&mut ctx.pathcost, nv);
        reuse_zero(&mut ctx.l_super, nv);
        reuse_zero(&mut ctx.l_mat, ctx.n_l);
        if ctx.is_elliptic {
            reuse_zero(&mut ctx.lcone, ctx.n_l);
            ctx.has_lcone = true;
        } else {
            ctx.has_lcone = false;
        }

        let _ = chol_factor_symbolic(
            Some(&mut ctx.l_colind),
            &mut ctx.l_rownnz,
            &mut ctx.l_rowadr,
            Some(&mut ctx.lt_colind),
            &mut ctx.lt_rownnz,
            &mut ctx.lt_rowadr,
            Some(&mut ctx.lt_map),
            Some(&mut ctx.l_super),
            &ctx.ht_rownnz,
            &ctx.ht_rowadr,
            &ctx.ht_colind,
            nv,
            data,
            &mut hess.chol,
        );

        ctx.l_flops = 0;
        for r in 0..nv {
            let nnz = idx(ctx.l_rownnz[r]);
            let parent = if nnz >= 2 {
                ctx.l_colind[idx(ctx.l_rowadr[r]) + nnz - 2]
            } else {
                -1
            };
            let pcost = if parent >= 0 {
                ctx.pathcost[idx(parent)]
            } else {
                0
            };
            ctx.pathcost[r] = to_i32(nnz) + pcost;
            ctx.l_flops += nnz * nnz;
        }
    } else {
        let mut target = if ctx.has_h {
            core::mem::take(&mut ctx.h_mat)
        } else {
            core::mem::take(&mut ctx.l_mat)
        };
        sqr_mat_td_impl(
            &mut target,
            ctx_j_val(data, ctx),
            Some(&ctx.d_vec[..nefc]),
            nefc,
            nv,
            false,
        );
        add_to_sym_sparse(
            &mut target,
            ctx_m_val(data, ctx),
            nv,
            ctx_m_rownnz(model, ctx),
            ctx_m_rowadr(model, ctx),
            ctx_m_colind(model, ctx),
            false,
        );
        if ctx.n_s > 0 {
            add_to_sym_sparse(
                &mut target,
                &ctx.s_val,
                nv,
                &ctx.s_rownnz,
                &ctx.s_rowadr,
                &ctx.s_colind,
                false,
            );
        }
        if ctx.has_h {
            ctx.h_mat = target;
        } else {
            ctx.l_mat = target;
        }

        ctx.l_flops = nv * (nv + 1) * (2 * nv + 1) / 6;
    }

    true
}

// ------------------------------ Elliptic Cone Hessian & Rank-k Outer-Product Kernels ------------------------------

/// Compute rank-`(dim - 1)` factor `V` of elliptic cone `Hessian` `Hc = V^T * V`; returns active row count (`primalConeFactor`).
fn primal_cone_factor(v: &mut [Real; 30], con: &MjContact, d0: Real, jar: &[Real]) -> usize {
    let dim = idx(con.dim);
    if dim <= 1 {
        return 0;
    }
    let m = dim - 1;
    let mu = con.mu;
    let friction = &con.friction;

    let n_ray = jar[0] * mu;
    let mut u = [0.0 as Real; 5];
    for j in 0..m {
        u[j] = jar[j + 1] * friction[j];
    }

    let t_norm = norm(&u[..m]);
    let dm = d0 / (mu * mu * (1.0 + mu * mu));
    if t_norm <= 0.0 || dm <= 0.0 || !t_norm.is_finite() || !dm.is_finite() {
        return 0;
    }
    let sqrt_dm = dm.sqrt();
    for slot in &mut u[..m] {
        *slot /= t_norm;
    }

    // Row 0: `sqrt(Dm) * mu * (1, -u .* friction)`.
    let w0 = sqrt_dm * mu;
    v[0] = w0;
    for j in 0..m {
        v[j + 1] = -w0 * u[j] * friction[j];
    }

    // Rows `1 .. m - 1`: tangential curvature.
    let s = mu * mu - mu * (n_ray / t_norm);
    if s <= 0.0 || !s.is_finite() {
        return 1;
    }
    let wt = sqrt_dm * s.sqrt();
    if m == 2 {
        v[3] = 0.0;
        v[4] = -wt * u[1] * friction[0];
        v[5] = wt * u[0] * friction[1];
        return 2;
    }
    if m == 1 {
        return 1;
    }

    // `dim == 4` or `6`: Householder reflector `I - 2 * (u * u^T) / (u^T * u)`.
    u[0] += if u[0] >= 0.0 { 1.0 } else { -1.0 };
    let inv_uu = 2.0 / dot(&u[..m], &u[..m]);
    for k in 1..m {
        let scale = inv_uu * u[k];
        let row = &mut v[k * dim..(k + 1) * dim];
        row[0] = 0.0;
        for j in 0..m {
            let kron = if j == k { 1.0 } else { 0.0 };
            row[j + 1] = wt * (kron - scale * u[j]) * friction[j];
        }
    }
    m
}

/// Compute `res` (`nrow x nc`) `= V` (`nrow x dim`) `* J` (`dim x nc`, stride `jstride`),
/// indexing `J` at `cols[k]` when `cols` is `Some` (`primalConeMulJ`).
#[inline]
fn primal_cone_mul_j(
    res: &mut [Real],
    v: &[Real; 30],
    j_mat: &[Real],
    nrow: usize,
    dim: usize,
    nc: usize,
    jstride: usize,
    cols: Option<&[i32]>,
) {
    if dim == 3 && nrow == 2 {
        let j0 = j_mat;
        let j1 = &j_mat[jstride..];
        let j2 = &j_mat[2 * jstride..];
        let (l0, l1_rest) = res.split_at_mut(nc);
        let l1 = &mut l1_rest[..nc];
        let (v00, v01, v02, v11, v12) = (v[0], v[1], v[2], v[4], v[5]);
        for k in 0..nc {
            let col = cols.map_or(k, |c| idx(c[k]));
            let x1 = j1[col];
            let x2 = j2[col];
            l0[k] = v00 * j0[col] + v01 * x1 + v02 * x2;
            l1[k] = v11 * x1 + v12 * x2;
        }
    } else if dim == 6 && nrow == 5 {
        let j0 = j_mat;
        let j1 = &j_mat[jstride..];
        let j2 = &j_mat[2 * jstride..];
        let j3 = &j_mat[3 * jstride..];
        let j4 = &j_mat[4 * jstride..];
        let j5 = &j_mat[5 * jstride..];
        let (l0, rest) = res.split_at_mut(nc);
        let (l1, rest) = rest.split_at_mut(nc);
        let (l2, rest) = rest.split_at_mut(nc);
        let (l3, rest) = rest.split_at_mut(nc);
        let l4 = &mut rest[..nc];
        for k in 0..nc {
            let col = cols.map_or(k, |c| idx(c[k]));
            let (x0, x1, x2, x3, x4, x5) = (j0[col], j1[col], j2[col], j3[col], j4[col], j5[col]);
            l0[k] = v[0] * x0 + v[1] * x1 + v[2] * x2 + v[3] * x3 + v[4] * x4 + v[5] * x5;
            l1[k] = v[7] * x1 + v[8] * x2 + v[9] * x3 + v[10] * x4 + v[11] * x5;
            l2[k] = v[13] * x1 + v[14] * x2 + v[15] * x3 + v[16] * x4 + v[17] * x5;
            l3[k] = v[19] * x1 + v[20] * x2 + v[21] * x3 + v[22] * x4 + v[23] * x5;
            l4[k] = v[25] * x1 + v[26] * x2 + v[27] * x3 + v[28] * x4 + v[29] * x5;
        }
    } else if let Some(cols) = cols {
        for k in 0..nc {
            let col = idx(cols[k]);
            for r in 0..nrow {
                let vr = &v[r * dim..(r + 1) * dim];
                let c0 = usize::from(r > 0);
                let mut s = vr[c0] * j_mat[c0 * jstride + col];
                for c in (c0 + 1)..dim {
                    s += vr[c] * j_mat[c * jstride + col];
                }
                res[r * nc + k] = s;
            }
        }
    } else {
        for r in 0..nrow {
            let vr = &v[r * dim..(r + 1) * dim];
            let c0 = usize::from(r > 0);
            let dst = &mut res[r * nc..(r + 1) * nc];
            scl(dst, &j_mat[c0 * jstride..c0 * jstride + nc], vr[c0]);
            for c in (c0 + 1)..dim {
                add_to_scl(dst, &j_mat[c * jstride..c * jstride + nc], vr[c]);
            }
        }
    }
}

/// Add `scl * val^T * val` (lower triangle) into sparse symmetric `CSR` matrix `H` (`primalAddRowOuterSparse`).
#[allow(clippy::float_cmp)]
fn primal_add_row_outer_sparse(
    h_mat: &mut [Real],
    h_rownnz: &[i32],
    h_rowadr: &[i32],
    h_colind: &[i32],
    nnz: usize,
    cols: &[i32],
    val: &[Real],
    scl_val: Real,
) {
    for a in 0..nnz {
        let va = scl_val * val[a];
        if va == 0.0 {
            continue;
        }
        let r = idx(cols[a]);
        let adr = idx(h_rowadr[r]);
        let hnnz = idx(h_rownnz[r]);
        let hcol = &h_colind[adr..adr + hnnz];
        let hval = &mut h_mat[adr..adr + hnnz];
        let vva = v4_splat(va);
        let mut k = 0_usize;
        let mut b = 0_usize;
        while b <= a {
            let suf = hnnz - 1 - (a - b);
            if hcol[suf] == cols[b] {
                let mut dst_idx = suf;
                while b + 4 <= a + 1 {
                    let cur = v4_load(&hval[dst_idx..]);
                    v4_store(
                        &mut hval[dst_idx..],
                        v4_add(cur, v4_mul(vva, v4_load(&val[b..]))),
                    );
                    b += 4;
                    dst_idx += 4;
                }
                while b <= a {
                    hval[dst_idx] += va * val[b];
                    b += 1;
                    dst_idx += 1;
                }
                break;
            }

            let cb = cols[b];
            while hcol[k] < cb {
                k += 1;
            }

            if b + 3 <= a && hcol[k + 3] == cols[b + 3] {
                loop {
                    let cur = v4_load(&hval[k..]);
                    v4_store(&mut hval[k..], v4_add(cur, v4_mul(vva, v4_load(&val[b..]))));
                    b += 4;
                    k += 4;
                    if !(b + 3 <= a && hcol[k] == cols[b] && hcol[k + 3] == cols[b + 3]) {
                        break;
                    }
                }
            } else {
                hval[k] += va * val[b];
                b += 1;
                k += 1;
            }
        }
    }
}

#[inline]
fn primal_cone_dot4(vla: &[V4; 5], ltj: &[Real], nrow: usize, nnz: usize, b: usize) -> V4 {
    let mut vs = v4_mul(vla[0], v4_load(&ltj[b..]));
    for c in 1..nrow {
        vs = v4_add(vs, v4_mul(vla[c], v4_load(&ltj[c * nnz + b..])));
    }
    vs
}

#[inline]
fn primal_cone_dot1(la: &[Real; 5], ltj: &[Real], nrow: usize, nnz: usize, b: usize) -> Real {
    let mut s = la[0] * ltj[b];
    for c in 1..nrow {
        s += la[c] * ltj[c * nnz + b];
    }
    s
}

#[inline]
fn primal_add_cone_outer_sparse_n(
    h_mat: &mut [Real],
    h_rownnz: &[i32],
    h_rowadr: &[i32],
    h_colind: &[i32],
    nnz: usize,
    cols: &[i32],
    ltj: &[Real],
    nrow: usize,
) {
    for a in 0..nnz {
        let r = idx(cols[a]);
        let adr = idx(h_rowadr[r]);
        let hnnz = idx(h_rownnz[r]);
        let hcol = &h_colind[adr..adr + hnnz];
        let hval = &mut h_mat[adr..adr + hnnz];
        let mut la = [0.0 as Real; 5];
        let mut vla = [[0.0 as Real; 4]; 5];
        for c in 0..nrow {
            la[c] = ltj[c * nnz + a];
            vla[c] = v4_splat(la[c]);
        }
        let mut k = 0_usize;
        let mut b = 0_usize;
        while b <= a {
            let suf = hnnz - 1 - (a - b);
            if hcol[suf] == cols[b] {
                let mut dst_idx = suf;
                while b + 4 <= a + 1 {
                    let cur = v4_load(&hval[dst_idx..]);
                    let dot4 = primal_cone_dot4(&vla, ltj, nrow, nnz, b);
                    v4_store(&mut hval[dst_idx..], v4_add(cur, dot4));
                    b += 4;
                    dst_idx += 4;
                }
                while b <= a {
                    hval[dst_idx] += primal_cone_dot1(&la, ltj, nrow, nnz, b);
                    b += 1;
                    dst_idx += 1;
                }
                break;
            }

            let cb = cols[b];
            while hcol[k] < cb {
                k += 1;
            }

            if b + 3 <= a && hcol[k + 3] == cols[b + 3] {
                loop {
                    let cur = v4_load(&hval[k..]);
                    let dot4 = primal_cone_dot4(&vla, ltj, nrow, nnz, b);
                    v4_store(&mut hval[k..], v4_add(cur, dot4));
                    b += 4;
                    k += 4;
                    if !(b + 3 <= a && hcol[k] == cols[b] && hcol[k + 3] == cols[b + 3]) {
                        break;
                    }
                }
            } else {
                hval[k] += primal_cone_dot1(&la, ltj, nrow, nnz, b);
                b += 1;
                k += 1;
            }
        }
    }
}

fn primal_add_cone_outer_sparse(
    h_mat: &mut [Real],
    h_rownnz: &[i32],
    h_rowadr: &[i32],
    h_colind: &[i32],
    nrow: usize,
    nnz: usize,
    cols: &[i32],
    ltj: &[Real],
) {
    match nrow {
        2 => primal_add_cone_outer_sparse_n(h_mat, h_rownnz, h_rowadr, h_colind, nnz, cols, ltj, 2),
        5 => primal_add_cone_outer_sparse_n(h_mat, h_rownnz, h_rowadr, h_colind, nnz, cols, ltj, 5),
        3 => primal_add_cone_outer_sparse_n(h_mat, h_rownnz, h_rowadr, h_colind, nnz, cols, ltj, 3),
        _ => primal_add_cone_outer_sparse_n(
            h_mat, h_rownnz, h_rowadr, h_colind, nnz, cols, ltj, nrow,
        ),
    }
}

/// Add `scl * row^T * row` (lower triangle) into dense symmetric `nv x nv` matrix `H` (`primalAddRowOuterDense`).
#[allow(clippy::float_cmp)]
fn primal_add_row_outer_dense(h_mat: &mut [Real], row: &[Real], scl_val: Real, nv: usize) {
    let mut lo: Option<usize> = None;
    for r in 0..nv {
        if row[r] != 0.0 {
            let l = *lo.get_or_insert(r);
            let len = r - l + 1;
            add_to_scl(
                &mut h_mat[r * nv + l..r * nv + l + len],
                &row[l..l + len],
                scl_val * row[r],
            );
        }
    }
}

#[inline]
fn primal_add_cone_outer_dense_n(
    h_mat: &mut [Real],
    ltj: &[Real],
    nnz: usize,
    nv: usize,
    lo: usize,
    cols: Option<&[i32]>,
    nrow: usize,
) {
    for a in 0..nnz {
        let mut la = [0.0 as Real; 5];
        let mut vla = [[0.0 as Real; 4]; 5];
        for c in 0..nrow {
            la[c] = ltj[c * nnz + a];
            vla[c] = v4_splat(la[c]);
        }
        if let Some(cols) = cols {
            let row_start = idx(cols[a]) * nv;
            let dst = &mut h_mat[row_start..row_start + nv];
            let mut b = 0_usize;
            while b <= a {
                let mut cb = idx(cols[b]);
                if b + 3 <= a && idx(cols[b + 3]) == cb + 3 {
                    loop {
                        let cur = v4_load(&dst[cb..]);
                        let dot4 = primal_cone_dot4(&vla, ltj, nrow, nnz, b);
                        v4_store(&mut dst[cb..], v4_add(cur, dot4));
                        b += 4;
                        cb += 4;
                        if !(b + 3 <= a && idx(cols[b]) == cb && idx(cols[b + 3]) == cb + 3) {
                            break;
                        }
                    }
                } else {
                    dst[cb] += primal_cone_dot1(&la, ltj, nrow, nnz, b);
                    b += 1;
                }
            }
        } else {
            let row_base = (lo + a) * nv + lo;
            let dst = &mut h_mat[row_base..=row_base + a];
            let mut b = 0_usize;
            while b + 4 <= a + 1 {
                let cur = v4_load(&dst[b..]);
                let dot4 = primal_cone_dot4(&vla, ltj, nrow, nnz, b);
                v4_store(&mut dst[b..], v4_add(cur, dot4));
                b += 4;
            }
            while b <= a {
                dst[b] += primal_cone_dot1(&la, ltj, nrow, nnz, b);
                b += 1;
            }
        }
    }
}

/// Add `(V * J)^T * (V * J)` (lower triangle) into dense symmetric `nv x nv` matrix `H` (`primalAddConeOuterDense`).
#[allow(clippy::float_cmp)]
fn primal_add_cone_outer_dense(
    h_mat: &mut [Real],
    j_mat: &[Real],
    v: &[Real; 30],
    nrow: usize,
    dim: usize,
    nv: usize,
    ltj: &mut [Real],
    cols: &mut [i32],
) {
    let mut nnz = 0_usize;
    if dim == 3 {
        let j0 = &j_mat[..nv];
        let j1 = &j_mat[nv..2 * nv];
        let j2 = &j_mat[2 * nv..3 * nv];
        for k in 0..nv {
            if j0[k] != 0.0 || j1[k] != 0.0 || j2[k] != 0.0 {
                cols[nnz] = to_i32(k);
                nnz += 1;
            }
        }
    } else {
        for k in 0..nv {
            for c in 0..dim {
                if j_mat[c * nv + k] != 0.0 {
                    cols[nnz] = to_i32(k);
                    nnz += 1;
                    break;
                }
            }
        }
    }
    if nnz == 0 {
        return;
    }

    let lo = idx(cols[0]);
    let contiguous = idx(cols[nnz - 1]) - lo + 1 == nnz;
    let scols = if contiguous {
        primal_cone_mul_j(ltj, v, &j_mat[lo..], nrow, dim, nnz, nv, None);
        None
    } else {
        primal_cone_mul_j(ltj, v, j_mat, nrow, dim, nnz, nv, Some(&cols[..nnz]));
        Some(&cols[..nnz])
    };

    match nrow {
        2 => primal_add_cone_outer_dense_n(h_mat, ltj, nnz, nv, lo, scols, 2),
        5 => primal_add_cone_outer_dense_n(h_mat, ltj, nnz, nv, lo, scols, 5),
        3 => primal_add_cone_outer_dense_n(h_mat, ltj, nnz, nv, lo, scols, 3),
        _ => primal_add_cone_outer_dense_n(h_mat, ltj, nnz, nv, lo, scols, nrow),
    }
}

/// Factorize `H` into `l_dst` (when `h_src` is `None` in dense mode, `l_dst` is factored in-place);
/// returns the numerical rank (`primalFactorH`).
fn primal_factor_h(ctx: &mut PrimalContext, l_dst: &mut [Real], h_src: Option<&[Real]>) -> usize {
    if ctx.is_sparse {
        let h = h_src.expect("sparse primal_factor_h requires explicit H source");
        chol_factor_numeric(
            l_dst,
            ctx.nv,
            MJ_MINVAL,
            &ctx.l_rownnz,
            &ctx.l_rowadr,
            &ctx.l_colind,
            &ctx.lt_rownnz,
            &ctx.lt_rowadr,
            &ctx.lt_colind,
            &ctx.lt_map,
            &ctx.l_super,
            h,
            &ctx.h_rownnz,
            &ctx.h_rowadr,
            &ctx.h_colind,
            &mut ctx.chol_pos_map,
        )
    } else {
        if let Some(h) = h_src {
            copy(&mut l_dst[..ctx.n_h], &h[..ctx.n_h]);
        }
        chol_factor(l_dst, ctx.nv, MJ_MINVAL)
    }
}

// ------------------------------ Primal Hessian Factorization, Cone Folding & Incremental Updates ------------------------------

#[cfg(feature = "single-precision")]
const PRIMAL_MAX_DOWNDATE: usize = 8;
#[cfg(not(feature = "single-precision"))]
const PRIMAL_MAX_DOWNDATE: usize = 32;

/// Rank-1 Cholesky update flop estimate for row `i` (or `nrows` consecutive rows in dense mode; `primalRowUpdateCost`).
#[allow(clippy::float_cmp)]
fn primal_row_update_cost(data: &MjData, ctx: &PrimalContext, i: usize, nrows: usize) -> usize {
    if ctx.is_sparse {
        let nnz = idx(ctx_j_rownnz(data, ctx)[i]);
        return if nnz > 0 {
            let adr = idx(ctx_j_rowadr(data, ctx)[i]);
            idx(ctx.pathcost[idx(ctx_hj_colind(data, ctx)[adr + nnz - 1])])
        } else {
            0
        };
    }
    let nv = ctx.nv;
    let j_mat = &ctx_j_val(data, ctx)[i * nv..];
    for k in 0..nv {
        for r in 0..nrows {
            if j_mat[r * nv + k] != 0.0 {
                let rem = nv - k;
                return rem * (rem + 1) / 2;
            }
        }
    }
    0
}

/// Factorize `Hessian` `L = chol(H)`, optionally recomputing `H = Mtilde + J^T * D * J` first (`FactorizeHessian`).
fn factorize_hessian(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    flg_recompute: bool,
    sqr: &mut SqrMatScratch,
) {
    let nv = ctx.nv;
    let nefc = ctx.nefc;

    if flg_recompute {
        let quad_i32 = ConstraintState::Quadratic as i32;
        {
            let efc_state = ctx_efc_state(data, ctx);
            let efc_d = ctx_efc_d(data, ctx);
            for i in 0..nefc {
                ctx.d_vec[i] = if efc_state[i] == quad_i32 {
                    efc_d[i]
                } else {
                    0.0
                };
            }
        }

        if ctx.is_sparse {
            let mut h_rownnz = core::mem::take(&mut ctx.h_rownnz);
            let h_rowadr = core::mem::take(&mut ctx.h_rowadr);
            let mut h_colind = core::mem::take(&mut ctx.h_colind);
            let mut h_mat = core::mem::take(&mut ctx.h_mat);
            let d_vec = core::mem::take(&mut ctx.d_vec);
            let j_rownnz: &[i32] = if ctx.copy_island {
                &ctx.isl_j_rownnz
            } else {
                &data.efc_J_rownnz[..nefc]
            };
            let j_rowadr: &[i32] = if ctx.copy_island {
                &ctx.isl_j_rowadr
            } else {
                &data.efc_J_rowadr[..nefc]
            };
            let hj_colind: &[i32] = if ctx.has_perm {
                &ctx.hj_colind
            } else if ctx.copy_island {
                &ctx.isl_j_colind
            } else {
                &data.efc_J_colind
            };
            let hj_val: &[Real] = if ctx.has_perm {
                &ctx.hj
            } else if ctx.copy_island {
                &ctx.isl_j
            } else {
                &data.efc_J
            };

            sqr_mat_td_sparse_numeric_impl(
                &mut h_mat,
                nv,
                &h_rownnz,
                &h_rowadr,
                &h_colind,
                None,
                hj_val,
                j_rownnz,
                j_rowadr,
                hj_colind,
                ctx_hjt_val(ctx),
                ctx_hjt_rownnz(ctx),
                ctx_hjt_rowadr(ctx),
                ctx_hjt_colind(ctx),
                Some(ctx_hjt_rowsuper(ctx)),
                Some(&d_vec[..nefc]),
                &mut data.arena,
                sqr,
            );

            add_to_mat_sparse(
                &mut h_mat,
                &mut h_rownnz,
                &h_rowadr,
                &mut h_colind,
                nv,
                ctx_hm_val(data, ctx),
                ctx_hm_rownnz(model, ctx),
                ctx_hm_rowadr(model, ctx),
                ctx_hm_colind(model, ctx),
            );

            if ctx.n_s > 0 {
                add_to_mat_sparse(
                    &mut h_mat,
                    &mut h_rownnz,
                    &h_rowadr,
                    &mut h_colind,
                    nv,
                    &ctx.s_val,
                    &ctx.s_rownnz,
                    &ctx.s_rowadr,
                    &ctx.s_colind,
                );
            }

            ctx.h_rownnz = h_rownnz;
            ctx.h_rowadr = h_rowadr;
            ctx.h_colind = h_colind;
            ctx.h_mat = h_mat;
            ctx.d_vec = d_vec;
        } else {
            let mut target = if ctx.has_h {
                core::mem::take(&mut ctx.h_mat)
            } else {
                core::mem::take(&mut ctx.l_mat)
            };
            sqr_mat_td_impl(
                &mut target,
                ctx_j_val(data, ctx),
                Some(&ctx.d_vec[..nefc]),
                nefc,
                nv,
                false,
            );
            add_to_sym_sparse(
                &mut target,
                ctx_m_val(data, ctx),
                nv,
                ctx_m_rownnz(model, ctx),
                ctx_m_rowadr(model, ctx),
                ctx_m_colind(model, ctx),
                false,
            );
            if ctx.n_s > 0 {
                add_to_sym_sparse(
                    &mut target,
                    &ctx.s_val,
                    nv,
                    &ctx.s_rownnz,
                    &ctx.s_rowadr,
                    &ctx.s_colind,
                    false,
                );
            }
            if ctx.has_h {
                ctx.h_mat = target;
            } else {
                ctx.l_mat = target;
            }
        }
        ctx.flg_hdirty = false;
        ctx.ndowndate = 0;
    }

    ctx.cone_fold = -1;
    ctx.flg_lvalid = false;
    if !hessian_cone_fold(model, data, ctx, 0) {
        let mut l_mat = core::mem::take(&mut ctx.l_mat);
        if ctx.has_h {
            let h_mat = core::mem::take(&mut ctx.h_mat);
            let _ = primal_factor_h(ctx, &mut l_mat, Some(&h_mat));
            ctx.h_mat = h_mat;
        } else {
            let _ = primal_factor_h(ctx, &mut l_mat, None);
        }
        ctx.l_mat = l_mat;
        ctx.flg_lvalid = true;
    }

    if ctx.ncone != 0 {
        hessian_cone(model, data, ctx, sqr);
    }

    ctx.nupdate = to_i32(nefc);
}

/// Elliptic case with many cones: rebuild `Lcone` via a single `Hcone` factorization (`HessianConeFolded`).
fn hessian_cone_folded(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    sqr: &mut SqrMatScratch,
) {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    let cone_i32 = ConstraintState::Cone as i32;

    let mut hcone = if ctx.is_sparse {
        core::mem::take(&mut ctx.hcone)
    } else {
        core::mem::take(&mut ctx.lcone)
    };
    copy(&mut hcone[..ctx.n_h], &ctx.h_mat[..ctx.n_h]);

    let mut ltj = core::mem::take(&mut ctx.ltj);
    let mut dense_cols = core::mem::take(&mut ctx.dense_cols);

    let mut i = 0_usize;
    while i < nefc {
        if ctx_efc_state(data, ctx)[i] == cone_i32 {
            let cid = idx(ctx_efc_id(data, ctx)[i]);
            let con = &data.contact[cid];
            let dim = idx(con.dim);
            let mut v = [0.0 as Real; 30];
            let nrow = primal_cone_factor(&mut v, con, ctx_efc_d(data, ctx)[i], &ctx.jaref[i..]);
            if nrow > 0 {
                if ctx.is_sparse {
                    let nnz = idx(ctx_j_rownnz(data, ctx)[i]);
                    if nnz > 0 {
                        let adr = idx(ctx_j_rowadr(data, ctx)[i]);
                        primal_cone_mul_j(
                            &mut ltj,
                            &v,
                            &ctx_hj_val(data, ctx)[adr..],
                            nrow,
                            dim,
                            nnz,
                            nnz,
                            None,
                        );
                        primal_add_cone_outer_sparse(
                            &mut hcone,
                            &ctx.h_rownnz,
                            &ctx.h_rowadr,
                            &ctx.h_colind,
                            nrow,
                            nnz,
                            &ctx_hj_colind(data, ctx)[adr..adr + nnz],
                            &ltj,
                        );
                        ctx.nupdate += to_i32(nrow);
                    }
                } else {
                    primal_add_cone_outer_dense(
                        &mut hcone,
                        &ctx_j_val(data, ctx)[i * nv..],
                        &v,
                        nrow,
                        dim,
                        nv,
                        &mut ltj,
                        &mut dense_cols,
                    );
                    ctx.nupdate += to_i32(nrow);
                }
            }
            i += dim;
        } else {
            i += 1;
        }
    }

    ctx.ltj = ltj;
    ctx.dense_cols = dense_cols;

    let rank = if ctx.is_sparse {
        let mut lcone = core::mem::take(&mut ctx.lcone);
        let r = primal_factor_h(ctx, &mut lcone, Some(&hcone));
        ctx.lcone = lcone;
        ctx.hcone = hcone;
        r
    } else {
        let r = primal_factor_h(ctx, &mut hcone, None);
        ctx.lcone = hcone;
        r
    };

    if rank < nv && ctx.flg_hdirty {
        factorize_hessian(model, data, ctx, true, sqr);
    }
}

/// Elliptic case, update path: `Lcone = L`, followed by `(dim - 1)` rank-1 updates per cone contact (`HessianConeUpdate`).
fn hessian_cone_update(data: &MjData, ctx: &mut PrimalContext) {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    let cone_i32 = ConstraintState::Cone as i32;

    copy(&mut ctx.lcone[..ctx.n_l], &ctx.l_mat[..ctx.n_l]);

    let mut lcone = core::mem::take(&mut ctx.lcone);
    let mut ltj = core::mem::take(&mut ctx.ltj);
    let mut cholscratch = core::mem::take(&mut ctx.cholscratch);

    let mut i = 0_usize;
    while i < nefc {
        if ctx_efc_state(data, ctx)[i] == cone_i32 {
            let cid = idx(ctx_efc_id(data, ctx)[i]);
            let con = &data.contact[cid];
            let dim = idx(con.dim);
            let mut v = [0.0 as Real; 30];
            let nrow = primal_cone_factor(&mut v, con, ctx_efc_d(data, ctx)[i], &ctx.jaref[i..]);

            if ctx.is_sparse {
                let nnz = idx(ctx_j_rownnz(data, ctx)[i]);
                if nrow > 0 && nnz > 0 {
                    let adr = idx(ctx_j_rowadr(data, ctx)[i]);
                    let hj_val = ctx_hj_val(data, ctx);
                    let hj_colind = ctx_hj_colind(data, ctx);
                    primal_cone_mul_j(&mut ltj, &v, &hj_val[adr..], nrow, dim, nnz, nnz, None);
                    for r in 0..nrow {
                        let _ = chol_update_sparse(
                            &mut lcone,
                            &ltj[r * nnz..(r + 1) * nnz],
                            nv,
                            true,
                            &ctx.l_rownnz,
                            &ctx.l_rowadr,
                            &ctx.l_colind,
                            nnz,
                            &hj_colind[adr..adr + nnz],
                            &mut cholscratch,
                        );
                    }
                    ctx.nupdate += to_i32(nrow);
                }
            } else if nrow > 0 {
                primal_cone_mul_j(
                    &mut ltj,
                    &v,
                    &ctx_j_val(data, ctx)[i * nv..],
                    nrow,
                    dim,
                    nv,
                    nv,
                    None,
                );
                for r in 0..nrow {
                    let _ = chol_update(&mut lcone, &mut ltj[r * nv..(r + 1) * nv], nv, true);
                }
                ctx.nupdate += to_i32(nrow);
            }

            i += dim;
        } else {
            i += 1;
        }
    }

    ctx.lcone = lcone;
    ctx.ltj = ltj;
    ctx.cholscratch = cholscratch;
}

/// Predict whether cone folding beats rank-1 `Cholesky` updates for the active cone set (`HessianConeFoldFaster`).
fn hessian_cone_fold_faster(data: &MjData, ctx: &PrimalContext, cost_l: usize) -> bool {
    let nefc = ctx.nefc;
    let cone_i32 = ConstraintState::Cone as i32;
    let mut u_cost = 0_usize;
    let mut s_cost = 0_usize;

    let mut i = 0_usize;
    while i < nefc {
        if ctx_efc_state(data, ctx)[i] == cone_i32 {
            let cid = idx(ctx_efc_id(data, ctx)[i]);
            let dim = idx(data.contact[cid].dim);
            if ctx.is_sparse {
                let nnz = idx(ctx_j_rownnz(data, ctx)[i]);
                u_cost += (dim - 1) * primal_row_update_cost(data, ctx, i, 1);
                s_cost += (dim - 1) * nnz * nnz;
            } else {
                u_cost += (dim - 1) * primal_row_update_cost(data, ctx, i, dim);
            }
            i += dim;
        } else {
            i += 1;
        }
    }

    if ctx.is_sparse {
        cost_l + 10 * u_cost > ctx.l_flops + 2 * s_cost
    } else {
        10 * u_cost > ctx.l_flops
    }
}

/// Evaluate and cache whether cone folding is faster and fits on the solver stack (`HessianConeFold`).
fn hessian_cone_fold(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    cost_l: usize,
) -> bool {
    if ctx.ncone == 0 {
        return false;
    }
    if ctx.cone_fold < 0 {
        ctx.cone_fold = i32::from(hessian_cone_fold_faster(data, ctx, cost_l));
        if ctx.cone_fold != 0 && ctx.is_sparse && !ctx.has_hcone {
            let fold_bytes = stack_bytes(ctx.n_h * size_of::<Real>(), align_of::<Real>());
            let loop_bytes = primal_loop_scratch_bytes(model, data, ctx);
            if data.arena.bytes_available() < fold_bytes + loop_bytes {
                let info = i32::try_from(data.narena.max(0)).unwrap_or(i32::MAX);
                warning(data, WarningType::CnstrFull, info);
                ctx.cone_fold = 0;
            } else {
                record_stack_alloc::<Real>(data, ctx.n_h);
                reuse_zero(&mut ctx.hcone, ctx.n_h);
                ctx.has_hcone = true;
            }
        }
    }
    ctx.cone_fold != 0
}

/// Elliptic case: compute factor `Lcone` including active `CONE` curvature (`HessianCone`).
fn hessian_cone(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    sqr: &mut SqrMatScratch,
) {
    if hessian_cone_fold(model, data, ctx, 0) {
        hessian_cone_folded(model, data, ctx, sqr);
        return;
    }
    hessian_cone_update(data, ctx);
}

/// Incremental update to `Hessian` `Cholesky` factor due to changes in `efc_state` (`HessianIncremental`).
fn hessian_incremental(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    oldstate: &[i32],
    sqr: &mut SqrMatScratch,
) {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    let quad_i32 = ConstraintState::Quadratic as i32;

    ctx.nupdate = 0;

    let mut u_quad = 0_usize;
    let mut ndowndate_step = 0_usize;
    for i in 0..nefc {
        let cur = ctx_efc_state(data, ctx)[i];
        if oldstate[i] != cur {
            ctx.cone_fold = -1;
            if ctx.has_h && ((oldstate[i] == quad_i32) != (cur == quad_i32)) {
                if oldstate[i] == quad_i32 {
                    ndowndate_step += 1;
                }
                u_quad += primal_row_update_cost(data, ctx, i, 1);
            }
        }
    }

    if ndowndate_step > 0 && ctx.ndowndate + ndowndate_step >= PRIMAL_MAX_DOWNDATE {
        factorize_hessian(model, data, ctx, true, sqr);
        return;
    }

    let factor_cost = ctx.l_flops;
    let refactor_l = ctx.has_h && (!ctx.flg_lvalid || 10 * u_quad > factor_cost);
    let cost_l = if refactor_l { factor_cost } else { 10 * u_quad };
    let use_fold = hessian_cone_fold(model, data, ctx, cost_l);
    if refactor_l || use_fold {
        ctx.flg_lvalid = false;
    }

    let mut cholupd = core::mem::take(&mut ctx.cholupd);
    let mut cholscratch = core::mem::take(&mut ctx.cholscratch);

    for i in 0..nefc {
        let cur = ctx_efc_state(data, ctx)[i];
        let flag_update: Option<bool> = if oldstate[i] != quad_i32 && cur == quad_i32 {
            Some(true)
        } else if oldstate[i] == quad_i32 && cur != quad_i32 {
            Some(false)
        } else {
            None
        };

        if let Some(flg_plus) = flag_update {
            let efc_d_i = ctx_efc_d(data, ctx)[i];
            if ctx.has_h {
                let scl_val = if flg_plus { efc_d_i } else { -efc_d_i };
                if ctx.is_sparse {
                    let nnz = idx(ctx_j_rownnz(data, ctx)[i]);
                    let adr = idx(ctx_j_rowadr(data, ctx)[i]);
                    let mut h_mat = core::mem::take(&mut ctx.h_mat);
                    primal_add_row_outer_sparse(
                        &mut h_mat,
                        &ctx.h_rownnz,
                        &ctx.h_rowadr,
                        &ctx.h_colind,
                        nnz,
                        &ctx_hj_colind(data, ctx)[adr..adr + nnz],
                        &ctx_hj_val(data, ctx)[adr..adr + nnz],
                        scl_val,
                    );
                    ctx.h_mat = h_mat;
                } else {
                    let mut h_mat = core::mem::take(&mut ctx.h_mat);
                    primal_add_row_outer_dense(
                        &mut h_mat,
                        &ctx_j_val(data, ctx)[i * nv..(i + 1) * nv],
                        scl_val,
                        nv,
                    );
                    ctx.h_mat = h_mat;
                }
                if !flg_plus {
                    ctx.flg_hdirty = true;
                    ctx.ndowndate += 1;
                }
                if !ctx.flg_lvalid {
                    ctx.nupdate += 1;
                    continue;
                }
            }

            let rank = if ctx.is_sparse {
                let nnz = idx(ctx_j_rownnz(data, ctx)[i]);
                let adr = idx(ctx_j_rowadr(data, ctx)[i]);
                let mut l_mat = core::mem::take(&mut ctx.l_mat);
                let hj_val = ctx_hj_val(data, ctx);
                let hj_colind = ctx_hj_colind(data, ctx);
                scl(&mut cholupd[..nnz], &hj_val[adr..adr + nnz], efc_d_i.sqrt());
                let r = chol_update_sparse(
                    &mut l_mat,
                    &cholupd[..nnz],
                    nv,
                    flg_plus,
                    &ctx.l_rownnz,
                    &ctx.l_rowadr,
                    &ctx.l_colind,
                    nnz,
                    &hj_colind[adr..adr + nnz],
                    &mut cholscratch,
                );
                ctx.l_mat = l_mat;
                r
            } else {
                scl(
                    &mut cholupd[..nv],
                    &ctx_j_val(data, ctx)[i * nv..(i + 1) * nv],
                    efc_d_i.sqrt(),
                );
                let mut l_mat = core::mem::take(&mut ctx.l_mat);
                let r = chol_update(&mut l_mat, &mut cholupd[..nv], nv, flg_plus);
                ctx.l_mat = l_mat;
                r
            };
            ctx.nupdate += 1;

            if rank < nv {
                ctx.cholupd = cholupd;
                ctx.cholscratch = cholscratch;
                factorize_hessian(model, data, ctx, true, sqr);
                return;
            }
        }
    }

    ctx.cholupd = cholupd;
    ctx.cholscratch = cholscratch;

    if !use_fold && !ctx.flg_lvalid {
        let mut l_mat = core::mem::take(&mut ctx.l_mat);
        let h_mat = core::mem::take(&mut ctx.h_mat);
        let rank = primal_factor_h(ctx, &mut l_mat, Some(&h_mat));
        ctx.l_mat = l_mat;
        ctx.h_mat = h_mat;
        ctx.flg_lvalid = true;
        if rank < nv && ctx.flg_hdirty {
            factorize_hessian(model, data, ctx, true, sqr);
            return;
        }
    }

    if ctx.ncone != 0 {
        hessian_cone(model, data, ctx, sqr);
    }
}

// ------------------------------ Primal CG Beta, Proximal Shift & Driver ------------------------------

/// Compute the Hager-Zhang nonlinear conjugate-gradient `beta` coefficient matching
/// `primalHagerZhangBeta` in `engine_solver.c` (`mju_dot` 4-lane + tail association).
fn primal_hager_zhang_beta(ctx: &PrimalContext, grad_norm: Real) -> Real {
    let nv = ctx.nv;
    let g = &ctx.grad;
    let go = &ctx.gradold;
    let mg = &ctx.mgrad;
    let mgo = &ctx.mgradold;
    let sr = &ctx.search;

    let mut d_dot_y: Real = 0.0;
    let mut y_dot_my: Real = 0.0;
    let mut y_dot_mgrad: Real = 0.0;
    let mut d_dot_grad: Real = 0.0;
    let mut k = 0_usize;

    if nv >= 4 {
        let vg = v4_load(&g[0..]);
        let vmg = v4_load(&mg[0..]);
        let vs = v4_load(&sr[0..]);
        let vy = v4_sub(vg, v4_load(&go[0..]));
        let vmy = v4_sub(vmg, v4_load(&mgo[0..]));
        let mut s_dy = v4_mul(vs, vy);
        let mut s_ymy = v4_mul(vy, vmy);
        let mut s_ymg = v4_mul(vy, vmg);
        let mut s_dg = v4_mul(vs, vg);
        k = 4;
        while k + 4 <= nv {
            let vg_k = v4_load(&g[k..]);
            let vmg_k = v4_load(&mg[k..]);
            let vs_k = v4_load(&sr[k..]);
            let vy_k = v4_sub(vg_k, v4_load(&go[k..]));
            let vmy_k = v4_sub(vmg_k, v4_load(&mgo[k..]));
            s_dy = v4_add(s_dy, v4_mul(vs_k, vy_k));
            s_ymy = v4_add(s_ymy, v4_mul(vy_k, vmy_k));
            s_ymg = v4_add(s_ymg, v4_mul(vy_k, vmg_k));
            s_dg = v4_add(s_dg, v4_mul(vs_k, vg_k));
            k += 4;
        }
        d_dot_y = v4_sum(s_dy);
        y_dot_my = v4_sum(s_ymy);
        y_dot_mgrad = v4_sum(s_ymg);
        d_dot_grad = v4_sum(s_dg);
    }

    if k < nv {
        let mut y = g[k] - go[k];
        let mut my = mg[k] - mgo[k];
        let mut t_dy = sr[k] * y;
        let mut t_ymy = y * my;
        let mut t_ymg = y * mg[k];
        let mut t_dg = sr[k] * g[k];
        k += 1;
        while k < nv {
            y = g[k] - go[k];
            my = mg[k] - mgo[k];
            t_dy += sr[k] * y;
            t_ymy += y * my;
            t_ymg += y * mg[k];
            t_dg += sr[k] * g[k];
            k += 1;
        }
        d_dot_y += t_dy;
        y_dot_my += t_ymy;
        y_dot_mgrad += t_ymg;
        d_dot_grad += t_dg;
    }

    if d_dot_y < MJ_MINVAL {
        return 0.0;
    }

    let eta: Real = 0.01;
    let beta_hz = (y_dot_mgrad - 2.0 * (y_dot_my / d_dot_y) * d_dot_grad) / d_dot_y;
    let eta_k = -1.0 / mju_max(MJ_MINVAL, ctx.snorm * mju_min(eta, grad_norm));
    mju_max(eta_k, beta_hz)
}

/// Return `true` if the primal context contains any frictionloss or frictional contact rows
/// (`primalHasFriction`).
fn primal_has_friction(data: &MjData, ctx: &PrimalContext) -> bool {
    if ctx.nf > 0 {
        return true;
    }
    let efc_type = ctx_efc_type(data, ctx);
    let ell_i32 = ConstraintType::ContactElliptic as i32;
    let pyr_i32 = ConstraintType::ContactPyramidal as i32;
    for &tp in &efc_type[ctx.ne..ctx.nefc] {
        if tp == ell_i32 || tp == pyr_i32 {
            return true;
        }
    }
    false
}

/// Compute the next proximal reference shift on friction rows (`primalProxShift`).
#[allow(clippy::float_cmp)]
fn primal_prox_shift(
    data: &MjData,
    ctx: &PrimalContext,
    prox_shift: &[Real],
    new_shift: &mut [Real],
    max_dshift: &mut Real,
) -> Real {
    let ne = ctx.ne;
    let nf = ctx.nf;
    let nefc = ctx.nefc;
    let r = ctx_efc_r(data, ctx);
    let d = ctx_efc_d(data, ctx);
    let f = ctx_efc_force(data, ctx);
    let state = ctx_efc_state(data, ctx);
    let efc_type = ctx_efc_type(data, ctx);
    let efc_id = ctx_efc_id(data, ctx);

    let quad_i32 = ConstraintState::Quadratic as i32;
    let cone_i32 = ConstraintState::Cone as i32;
    let ell_i32 = ConstraintType::ContactElliptic as i32;
    let pyr_i32 = ConstraintType::ContactPyramidal as i32;

    let mut imp: Real = 0.0;
    let mut md: Real = 0.0;

    zero(&mut new_shift[..nefc]);

    for i in ne..ne + nf {
        new_shift[i] = r[i] * f[i];
        if state[i] == quad_i32 {
            let ds = new_shift[i] - prox_shift[i];
            if ds != 0.0 {
                md = mju_max(md, ds.abs());
                imp += d[i] * ds * ds;
            }
        }
    }

    let mut i = ne + nf;
    while i < nefc {
        let tp = efc_type[i];
        if tp == ell_i32 {
            let dim = idx(data.contact[idx(efc_id[i])].dim);
            let active = state[i] == quad_i32 || state[i] == cone_i32;
            for j in 1..dim {
                new_shift[i + j] = r[i + j] * f[i + j];
                if active {
                    let ds = new_shift[i + j] - prox_shift[i + j];
                    if ds != 0.0 {
                        md = mju_max(md, ds.abs());
                        imp += d[i + j] * ds * ds;
                    }
                }
            }
            i += dim.max(1);
        } else if tp == pyr_i32 {
            let dim = idx(data.contact[idx(efc_id[i])].dim);
            let pairs = dim.saturating_sub(1);
            for k in 0..pairs {
                let row = i + 2 * k;
                let diff = r[row] * (f[row] - f[row + 1]) / 2.0;
                new_shift[row] = diff;
                new_shift[row + 1] = -diff;
                if state[row] == quad_i32 || state[row + 1] == quad_i32 {
                    for j in 0..2 {
                        let ds = new_shift[row + j] - prox_shift[row + j];
                        if ds != 0.0 {
                            md = mju_max(md, ds.abs());
                            imp += d[row + j] * ds * ds;
                        }
                    }
                }
            }
            i += (2 * pairs).max(1);
        } else {
            i += 1;
        }
    }

    *max_dshift = md;
    ctx.scale * imp / 2.0
}

/// Initialize the Newton Hessian (or fall back to CG if arena space is exhausted)
/// (`primalInitNewton`).
fn primal_init_newton(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    hess: &mut HessianScratch,
    flg_newton: &mut bool,
    flg_hessian_ready: &mut bool,
    flg_done: &mut bool,
    mut flg_gap: bool,
    flg_gradient: bool,
    flg_mgrad_ready: bool,
    tol: Real,
) {
    let nv = ctx.nv;
    if make_hessian(model, data, ctx, hess) {
        factorize_hessian(model, data, ctx, false, &mut hess.sqr);
        *flg_hessian_ready = true;
        primal_update_mgrad(model, data, ctx, true);
        *flg_done = flg_gradient
            && mju_max(
                0.0,
                ctx.scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0,
            ) < tol;
    } else {
        *flg_newton = false;
        if !flg_mgrad_ready {
            primal_update_mgrad(model, data, ctx, false);
            flg_gap = mju_max(
                0.0,
                ctx.scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0,
            ) < tol;
        }
        *flg_done = flg_gap && (!ctx.flg_metric || flg_gradient);
    }
}

/// Linearized Newton predictor after shifting `Jaref` when sticking rows flip out of
/// `QUADRATIC` (`primalProxPredict`).
fn primal_prox_predict(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    oldstate: &[i32],
    old_ncone: i32,
) -> bool {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    let quad_i32 = ConstraintState::Quadratic as i32;
    let mut n_flip_out = 0_usize;

    {
        let efc_state = ctx_efc_state(data, ctx);
        let efc_d = ctx_efc_d(data, ctx);
        let efc_force = ctx_efc_force(data, ctx);
        for i in 0..nefc {
            if oldstate[i] == quad_i32 && efc_state[i] != quad_i32 {
                ctx.jv[i] = -efc_d[i] * ctx.jaref[i] - efc_force[i];
                n_flip_out += 1;
            } else {
                ctx.jv[i] = 0.0;
            }
        }
    }
    if n_flip_out == 0 {
        return false;
    }

    if ctx.is_sparse {
        mul_mat_vec_sparse(
            &mut ctx.mv[..nv],
            &ctx.jt,
            &ctx.jv[..nefc],
            nv,
            &ctx.jt_rownnz,
            &ctx.jt_rowadr,
            &ctx.jt_colind,
            Some(&ctx.jt_rowsuper),
        );
    } else {
        let j_mat: &[Real] = if ctx.copy_island {
            &ctx.isl_j
        } else {
            &data.efc_J
        };
        mul_mat_t_vec(&mut ctx.mv[..nv], j_mat, &ctx.jv[..nefc], nefc, nv);
    }

    for i in 0..nv {
        ctx.grad[i] -= ctx.mv[i];
    }
    let new_ncone = ctx.ncone;
    ctx.ncone = old_ncone;
    primal_update_mgrad(model, data, ctx, true);
    ctx.ncone = new_ncone;
    for i in 0..nv {
        ctx.grad[i] += ctx.mv[i];
    }
    scl(&mut ctx.search[..nv], &ctx.mgrad[..nv], -1.0);

    dot(&ctx.search[..nv], &ctx.grad[..nv]) < 0.0
}

/// Run one inner primal solve pass (Newton or CG) and return the number of accepted iterations
/// (`primalSolvePass`).
#[allow(clippy::float_cmp)]
fn primal_solve_pass(
    model: &MjModel,
    data: &mut MjData,
    ctx: &mut PrimalContext,
    sqr: &mut SqrMatScratch,
    island: i32,
    maxiter: i32,
    flg_newton: bool,
    tol: Real,
    total_iter: &mut i32,
    flg_done: &mut bool,
    used_pred: &mut bool,
) -> i32 {
    let nv = ctx.nv;
    let nefc = ctx.nefc;
    let scale = ctx.scale;
    let mut inner_iter = 0_i32;

    if !flg_newton && !*flg_done && *total_iter < maxiter && !ctx.has_cg_vecs {
        reuse_zero(&mut ctx.gradold, nv);
        reuse_zero(&mut ctx.mgradold, nv);
        ctx.has_cg_vecs = true;
    }

    while !*flg_done && *total_iter < maxiter {
        let mut ls_improvement: Real = 0.0;
        let alpha = primal_search(
            model,
            data,
            ctx,
            tol * model.opt.ls_tolerance,
            model.opt.ls_iterations,
            &mut ls_improvement,
        );

        if alpha == 0.0 {
            if *used_pred {
                *used_pred = false;
                let oldstate = core::mem::take(&mut ctx.oldstate);
                hessian_incremental(model, data, ctx, &oldstate, sqr);
                ctx.oldstate = oldstate;
                primal_update_mgrad(model, data, ctx, true);
                scl(&mut ctx.search[..nv], &ctx.mgrad[..nv], -1.0);
                continue;
            }
            break;
        }

        add_to_scl(ctx_qacc_mut(data, ctx), &ctx.search[..nv], alpha);
        add_to_scl(&mut ctx.ma[..nv], &ctx.mv[..nv], alpha);
        add_to_scl(&mut ctx.jaref[..nefc], &ctx.jv[..nefc], alpha);

        if !flg_newton {
            core::mem::swap(&mut ctx.gradold, &mut ctx.grad);
            core::mem::swap(&mut ctx.mgradold, &mut ctx.mgrad);
        }
        let was_pred = *used_pred;
        if !was_pred {
            let src = ctx_efc_state(data, ctx);
            ctx.oldstate[..nefc].copy_from_slice(src);
        }
        *used_pred = false;

        primal_update_constraint(data, ctx);
        if flg_newton {
            let oldstate = core::mem::take(&mut ctx.oldstate);
            hessian_incremental(model, data, ctx, &oldstate, sqr);
            ctx.oldstate = oldstate;
        }
        primal_update_gradient(model, data, ctx, flg_newton);

        let mut nchange = 0_i32;
        {
            let efc_state = ctx_efc_state(data, ctx);
            for i in 0..nefc {
                nchange += i32::from(efc_state[i] != ctx.oldstate[i]);
            }
        }

        let improvement = scale * ls_improvement;
        let grad_norm = norm(&ctx.grad[..nv]);
        let gradient = scale * grad_norm;
        save_stats(
            data,
            island,
            usize::try_from(*total_iter).unwrap_or(0),
            improvement,
            gradient,
            ctx.ls_slope,
            ctx.nactive,
            nchange,
            ctx.ls_iter,
            ctx.nupdate,
        );

        let decrement = if flg_newton {
            mju_max(0.0, (scale / 2.0) * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]))
        } else {
            0.0
        };

        inner_iter += 1;
        *total_iter += 1;

        if (!was_pred && improvement > 0.0 && improvement < tol)
            || gradient < tol
            || (flg_newton && decrement < tol)
        {
            break;
        }

        if flg_newton {
            scl(&mut ctx.search[..nv], &ctx.mgrad[..nv], -1.0);
        } else {
            let beta = primal_hager_zhang_beta(ctx, grad_norm);
            let mut i = 0_usize;
            if nv >= 4 {
                let vbeta = v4_splat(beta);
                while i + 4 <= nv {
                    let vnmg = v4_xorsign(v4_load(&ctx.mgrad[i..]), true, true, true, true);
                    let next = v4_add(vnmg, v4_mul(vbeta, v4_load(&ctx.search[i..])));
                    v4_store(&mut ctx.search[i..], next);
                    i += 4;
                }
            }
            while i < nv {
                ctx.search[i] = -ctx.mgrad[i] + beta * ctx.search[i];
                i += 1;
            }
        }
    }

    inner_iter
}

/// Core primal solver driver shared by monolithic and per-island `CG` and `Newton` (`mj_solPrimal`).
fn sol_primal(
    model: &MjModel,
    data: &mut MjData,
    island: i32,
    maxiter: i32,
    flg_newton_in: bool,
    flg_skip_smooth: i32,
) {
    with_slot::<SolverScratch, _>(data, SLOT_SOLVER, |data, sc| {
        sol_primal_with_scratch(
            model,
            data,
            sc,
            island,
            maxiter,
            flg_newton_in,
            flg_skip_smooth,
        );
    });
}

#[allow(clippy::float_cmp)]
fn sol_primal_with_scratch(
    model: &MjModel,
    data: &mut MjData,
    sc: &mut SolverScratch,
    island: i32,
    maxiter: i32,
    flg_newton_in: bool,
    flg_skip_smooth: i32,
) {
    let SolverScratch {
        primal: ctx,
        primal_tmp: tmp,
        hess,
        ..
    } = sc;
    ctx.reset();

    let mut flg_newton = flg_newton_in;
    let mut total_iter = 0_i32;
    let mut flg_hessian_ready = false;
    let mark = data.arena.mark_stack();

    primal_pointers(model, data, ctx, island, flg_skip_smooth);

    // Unconstrained metric island fast path: `qacc = qacc_smooth`, `qfrc_constraint = 0`.
    if island >= 0 && ctx.nefc == 0 {
        let nv = ctx.nv;
        let d0 = ctx.idofadr;
        let d1 = d0 + nv;
        for i in d0..d1 {
            data.iacc[i] = data.iacc_smooth[i];
            data.ifrc_constraint[i] = 0.0;
        }
        let isl = idx(island);
        if isl < MJ_NISLAND {
            data.solver_niter[isl] = 0;
        }
        let _ = data.arena.free_stack(mark);
        return;
    }

    // Proximal friction outer loop (`mjENBL_PRIMALNOSLIP` with `noslip_iterations > 0`).
    let prox_maxiter = if model_enabled(model, EnableFlags::PRIMALNOSLIP)
        && model.opt.noslip_iterations > 0
        && primal_has_friction(data, ctx)
    {
        model.opt.noslip_iterations
    } else {
        0
    };
    if prox_maxiter > 0 {
        record_stack_alloc::<Real>(data, 2 * ctx.nefc);
        reuse_zero(&mut tmp.prox_shift, ctx.nefc);
        reuse_zero(&mut tmp.prox_new, ctx.nefc);
    } else {
        tmp.prox_shift.clear();
        tmp.prox_new.clear();
    }

    primal_allocate(model, data, ctx, flg_newton, tmp);

    let nv = ctx.nv;
    let nefc = ctx.nefc;

    // Initial `Ma = Mtilde * qacc` and `Jaref = J * qacc - aref`.
    {
        reuse_slice(&mut tmp.qacc_init, ctx_qacc(data, ctx));
        let mut ma_buf = core::mem::take(&mut ctx.ma);
        primal_mul_mtilde(model, data, ctx, &mut ma_buf[..nv], &tmp.qacc_init[..nv]);
        ctx.ma = ma_buf;
        let mut jaref_buf = core::mem::take(&mut ctx.jaref);
        primal_mul_j(data, ctx, &mut jaref_buf[..nefc], &tmp.qacc_init[..nv]);
        sub_from(&mut jaref_buf[..nefc], ctx_efc_aref(data, ctx));
        ctx.jaref = jaref_buf;
    }

    primal_update_constraint(data, ctx);
    primal_update_grad(data, ctx);

    let scale = inertia_scale(model, data, island);
    ctx.scale = scale;

    // CG: fold constraint rows and rank-1 classes into the solver's copy of the metric blocks.
    if ctx.has_ep_l {
        let mut ep_l = core::mem::take(&mut ctx.ep_l);
        let ok = if ctx.copy_island {
            reuse_slice(
                &mut tmp.efc_d,
                &data.iefc_D[ctx.iefcadr..ctx.iefcadr + nefc],
            );
            crate::metric::eff_prec_fold(
                model,
                data,
                &mut ep_l[..ctx.nep],
                ctx.nep,
                island,
                nefc,
                &tmp.efc_d,
                ctx.is_sparse,
                &ctx.isl_j,
                &ctx.isl_j_rownnz,
                &ctx.isl_j_rowadr,
                &ctx.isl_j_colind,
            )
        } else {
            let efc_d_vec = if ctx.island < 0 {
                core::mem::take(&mut data.efc_D)
            } else {
                core::mem::take(&mut data.iefc_D)
            };
            let efc_j_vec = core::mem::take(&mut data.efc_J);
            let efc_j_rownnz_vec = core::mem::take(&mut data.efc_J_rownnz);
            let efc_j_rowadr_vec = core::mem::take(&mut data.efc_J_rowadr);
            let efc_j_colind_vec = core::mem::take(&mut data.efc_J_colind);

            let efc_d_slice = if ctx.island < 0 {
                &efc_d_vec[..nefc]
            } else {
                &efc_d_vec[ctx.iefcadr..ctx.iefcadr + nefc]
            };
            let j_rownnz_slice = if ctx.is_sparse {
                &efc_j_rownnz_vec[..nefc]
            } else {
                &[][..]
            };
            let j_rowadr_slice = if ctx.is_sparse {
                &efc_j_rowadr_vec[..nefc]
            } else {
                &[][..]
            };
            let j_colind_slice = if ctx.is_sparse {
                efc_j_colind_vec.as_slice()
            } else {
                &[][..]
            };
            let res = crate::metric::eff_prec_fold(
                model,
                data,
                &mut ep_l[..ctx.nep],
                ctx.nep,
                island,
                nefc,
                efc_d_slice,
                ctx.is_sparse,
                &efc_j_vec,
                j_rownnz_slice,
                j_rowadr_slice,
                j_colind_slice,
            );
            if ctx.island < 0 {
                data.efc_D = efc_d_vec;
            } else {
                data.iefc_D = efc_d_vec;
            }
            data.efc_J = efc_j_vec;
            data.efc_J_rownnz = efc_j_rownnz_vec;
            data.efc_J_rowadr = efc_j_rowadr_vec;
            data.efc_J_colind = efc_j_colind_vec;
            res
        };
        ctx.ep_l = ep_l;
        if !ok {
            ctx.has_ep_l = false;
        }
    }

    let mut flg_gradient = scale * norm(&ctx.grad[..nv]) < model.opt.tolerance;
    let mut flg_gap = false;
    let skip_newton_mgrad = flg_newton && flg_skip_smooth != 0;
    let mut flg_mgrad_ready = !flg_newton || flg_gradient;
    if flg_mgrad_ready {
        if skip_newton_mgrad {
            copy(&mut ctx.mgrad[..nv], &ctx.grad[..nv]);
            if ctx.copy_island {
                solve_ld(
                    &mut ctx.mgrad[..nv],
                    &ctx.isl_qld,
                    &ctx.isl_qldiag_inv,
                    nv,
                    1,
                    &ctx.isl_m_rownnz,
                    &ctx.isl_m_rowadr,
                    &ctx.isl_m_colind,
                    None,
                );
            } else {
                let (qld, qld_inv): (&[Real], &[Real]) = if ctx.use_qh_monolithic_island {
                    (&data.qH, &data.qHDiagInv[..nv])
                } else {
                    (&data.qLD, &data.qLDiagInv[..nv])
                };
                solve_ld(
                    &mut ctx.mgrad[..nv],
                    qld,
                    qld_inv,
                    nv,
                    1,
                    &model.M_rownnz[..nv],
                    &model.M_rowadr[..nv],
                    &model.M_colind,
                    None,
                );
            }
            flg_mgrad_ready = false;
        } else {
            primal_update_mgrad(model, data, ctx, false);
        }

        flg_gap = mju_max(0.0, scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0)
            < model.opt.tolerance;
    }
    let flg_certificate = flg_gap && (!(flg_newton || ctx.flg_metric) || flg_gradient);
    let mut flg_done = flg_certificate;

    if !flg_done && flg_newton {
        primal_init_newton(
            model,
            data,
            ctx,
            hess,
            &mut flg_newton,
            &mut flg_hessian_ready,
            &mut flg_done,
            flg_gap,
            flg_gradient,
            flg_mgrad_ready,
            model.opt.tolerance,
        );
    }

    if !flg_done {
        scl(&mut ctx.search[..nv], &ctx.mgrad[..nv], -1.0);
    }

    let mut used_pred = false;
    let mut shift_pending = false;
    let mut inner_tol = if prox_maxiter > 0 {
        mju_max(model.opt.tolerance, 1e-3 as Real)
    } else {
        model.opt.tolerance
    };

    let mut outer = 0_i32;
    loop {
        let inner_iter = primal_solve_pass(
            model,
            data,
            ctx,
            &mut hess.sqr,
            island,
            maxiter,
            flg_newton,
            inner_tol,
            &mut total_iter,
            &mut flg_done,
            &mut used_pred,
        );

        if shift_pending {
            if inner_iter == 0 {
                for i in 0..nefc {
                    ctx.jaref[i] += tmp.prox_new[i] - tmp.prox_shift[i];
                }
                primal_update_constraint(data, ctx);
                break;
            }
            copy(&mut tmp.prox_shift[..nefc], &tmp.prox_new[..nefc]);
            shift_pending = false;
        }

        if outer >= prox_maxiter || total_iter >= maxiter {
            break;
        }

        let mut max_dshift: Real = 0.0;
        let prox_imp = primal_prox_shift(
            data,
            ctx,
            &tmp.prox_shift[..nefc],
            &mut tmp.prox_new[..nefc],
            &mut max_dshift,
        );
        let outer_converged = max_dshift == 0.0
            || (model.opt.noslip_tolerance >= 0.0 && prox_imp < model.opt.noslip_tolerance);
        if outer_converged {
            if inner_tol > model.opt.tolerance {
                inner_tol = model.opt.tolerance;
                flg_gradient = scale * norm(&ctx.grad[..nv]) < inner_tol;
                if flg_newton && flg_hessian_ready {
                    flg_done = flg_gradient
                        && mju_max(0.0, scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0)
                            < inner_tol;
                } else {
                    flg_gap = mju_max(0.0, scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0)
                        < inner_tol;
                    flg_done = flg_gap && (!(flg_newton || ctx.flg_metric) || flg_gradient);
                }
                if !flg_done {
                    if flg_newton && !flg_hessian_ready {
                        primal_init_newton(
                            model,
                            data,
                            ctx,
                            hess,
                            &mut flg_newton,
                            &mut flg_hessian_ready,
                            &mut flg_done,
                            flg_gap,
                            flg_gradient,
                            !skip_newton_mgrad,
                            inner_tol,
                        );
                    }
                    if !flg_done {
                        scl(&mut ctx.search[..nv], &ctx.mgrad[..nv], -1.0);
                        continue;
                    }
                }
            }
            break;
        }

        if outer + 1 >= prox_maxiter
            || (model.opt.noslip_tolerance > 0.0 && prox_imp < 10.0 * model.opt.noslip_tolerance)
        {
            inner_tol = model.opt.tolerance;
        } else {
            inner_tol = mju_max(model.opt.tolerance, mju_min(0.1 * prox_imp, 1e-3 as Real));
        }

        let src_state = ctx_efc_state(data, ctx);
        ctx.oldstate[..nefc].copy_from_slice(src_state);
        let old_ncone = ctx.ncone;
        for i in 0..nefc {
            let ds = tmp.prox_new[i] - tmp.prox_shift[i];
            if ds != 0.0 {
                ctx.jaref[i] -= ds;
            }
        }
        shift_pending = true;

        primal_update_constraint(data, ctx);
        primal_update_grad(data, ctx);
        flg_gradient = scale * norm(&ctx.grad[..nv]) < inner_tol;
        used_pred = false;

        let pred_ok = if flg_newton && flg_hessian_ready && !flg_gradient {
            let oldstate = core::mem::take(&mut ctx.oldstate);
            let ok = primal_prox_predict(model, data, ctx, &oldstate, old_ncone);
            ctx.oldstate = oldstate;
            ok
        } else {
            false
        };

        if pred_ok {
            flg_done = false;
            used_pred = true;
        } else if flg_newton {
            if flg_hessian_ready {
                let oldstate = core::mem::take(&mut ctx.oldstate);
                hessian_incremental(model, data, ctx, &oldstate, &mut hess.sqr);
                ctx.oldstate = oldstate;
                primal_update_mgrad(model, data, ctx, true);
                flg_done = flg_gradient
                    && mju_max(0.0, scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0)
                        < inner_tol;
            } else {
                primal_init_newton(
                    model,
                    data,
                    ctx,
                    hess,
                    &mut flg_newton,
                    &mut flg_hessian_ready,
                    &mut flg_done,
                    false,
                    flg_gradient,
                    false,
                    inner_tol,
                );
            }
            if !flg_done {
                scl(&mut ctx.search[..nv], &ctx.mgrad[..nv], -1.0);
            }
        } else {
            primal_update_mgrad(model, data, ctx, false);
            flg_gap =
                mju_max(0.0, scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0) < inner_tol;
            flg_done = flg_gap && (!ctx.flg_metric || flg_gradient);
            if !flg_done {
                scl(&mut ctx.search[..nv], &ctx.mgrad[..nv], -1.0);
            }
        }

        if flg_done && inner_tol > model.opt.tolerance {
            inner_tol = model.opt.tolerance;
            flg_gradient = scale * norm(&ctx.grad[..nv]) < inner_tol;
            if flg_newton && flg_hessian_ready {
                flg_done = flg_gradient
                    && mju_max(0.0, scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0)
                        < inner_tol;
            } else {
                flg_gap =
                    mju_max(0.0, scale * dot(&ctx.grad[..nv], &ctx.mgrad[..nv]) / 2.0) < inner_tol;
                flg_done = flg_gap && (!(flg_newton || ctx.flg_metric) || flg_gradient);
                if !flg_done && flg_newton && !flg_hessian_ready {
                    primal_init_newton(
                        model,
                        data,
                        ctx,
                        hess,
                        &mut flg_newton,
                        &mut flg_hessian_ready,
                        &mut flg_done,
                        flg_gap,
                        flg_gradient,
                        true,
                        inner_tol,
                    );
                }
            }
            if !flg_done {
                scl(&mut ctx.search[..nv], &ctx.mgrad[..nv], -1.0);
            }
        }

        outer += 1;
    }

    if island < to_i32(MJ_NISLAND) {
        let island_stat = usize::try_from(island.max(0)).unwrap_or(0);
        data.solver_niter[island_stat] += total_iter;
        if flg_newton && flg_hessian_ready {
            if is_sparse(model) {
                let num_factors = 1 + usize::from(ctx.has_lcone);
                data.solver_nnz[island_stat] = to_i32(num_factors * ctx.n_l + ctx.n_h);
            } else {
                data.solver_nnz[island_stat] = to_i32(nv * nv);
            }
        } else {
            data.solver_nnz[island_stat] = to_i32(ctx.n_j);
        }
    }

    let _ = data.arena.free_stack(mark);
}

// ------------------------------ Public Primal Solver Entry Points ------------------------------

/// Nonlinear conjugate-gradient (`CG`) primal constraint solver (`mj_solCG`).
pub fn sol_cg(model: &MjModel, data: &mut MjData, maxiter: i32, flg_skip_smooth: i32) {
    sol_primal(model, data, -1, maxiter, false, flg_skip_smooth);
}

/// Nonlinear conjugate-gradient (`CG`) primal constraint solver on a single island
/// (`mj_solCG_island`).
pub fn sol_cg_island(
    model: &MjModel,
    data: &mut MjData,
    island: usize,
    maxiter: i32,
    flg_skip_smooth: i32,
) {
    sol_primal(model, data, to_i32(island), maxiter, false, flg_skip_smooth);
}

/// Exact-Hessian primal `Newton` constraint solver (`mj_solNewton`).
pub fn sol_newton(model: &MjModel, data: &mut MjData, maxiter: i32, flg_skip_smooth: i32) {
    sol_primal(model, data, -1, maxiter, true, flg_skip_smooth);
}

/// Exact-Hessian primal `Newton` constraint solver on a single island (`mj_solNewton_island`).
pub fn sol_newton_island(
    model: &MjModel,
    data: &mut MjData,
    island: usize,
    maxiter: i32,
    flg_skip_smooth: i32,
) {
    sol_primal(model, data, to_i32(island), maxiter, true, flg_skip_smooth);
}

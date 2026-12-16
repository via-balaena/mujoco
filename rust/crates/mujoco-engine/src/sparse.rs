// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Compressed Sparse Row (CSR) and kinematic-tree sparsity operations
//! (`src/engine/engine_util_sparse.c` and `src/engine/engine_io.c` port).

use core::cmp::Ordering;
use core::fmt;

use mujoco_types::Real;

use crate::math::{add_to_scl, add_to_scl_scl, scl_in_place, transpose};

/// Error returned when a destination sparse buffer lacks capacity for non-zero entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseOverflowError;

impl fmt::Display for SparseOverflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("sparse output buffer capacity exceeded")
    }
}

impl std::error::Error for SparseOverflowError {}

/// Error returned when kinematic-tree sparse topology construction detects inconsistent indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseTopologyError {
    /// Remaining row slot counter did not reach zero after populating `colind`.
    UnexpectedRemaining,
    /// Total non-zeros differed from the expected model count (`nM`, `nC`, `nD`, or `nB`).
    NnzMismatch,
    /// Diagonal entry `(i, i)` was missing from row `i`.
    MissingDiagonal,
    /// Root body subtree DoF count differed from `nv`.
    RootSubtreeDofMismatch,
    /// Unassigned index remained in `mapM2M`.
    UnassignedMapIndex,
}

impl fmt::Display for SparseTopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnexpectedRemaining => {
                f.write_str("unexpected remaining count in sparse builder")
            }
            Self::NnzMismatch => f.write_str("sum of rownnz differs from expected sparse nnz"),
            Self::MissingDiagonal => f.write_str("diagonal index not found in sparse row"),
            Self::RootSubtreeDofMismatch => f.write_str("B_rownnz[0] differs from nv"),
            Self::UnassignedMapIndex => f.write_str("unassigned index in mapM2M"),
        }
    }
}

impl std::error::Error for SparseTopologyError {}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn to_i32(u: usize) -> i32 {
    i32::try_from(u).expect("sparse index exceeds i32::MAX")
}

// ------------------------------ Sparse dot products ------------------------------

/// Sparse-dense dot product `sum_{k < nnz1} vec1[k] * vec2[ind1[k]]` matching `mju_dotSparse`
/// (`(s0 + s2) + (s1 + s3)` 4-lane reduction followed by left-to-right 1..3 tail).
#[inline]
#[must_use]
pub fn dot_sparse(vec1: &[Real], vec2: &[Real], nnz1: usize, ind1: &[i32]) -> Real {
    let mut i = 0;
    let mut res: Real = 0.0;

    if nnz1 >= 4 {
        let mut s0 = vec1[0] * vec2[idx(ind1[0])];
        let mut s1 = vec1[1] * vec2[idx(ind1[1])];
        let mut s2 = vec1[2] * vec2[idx(ind1[2])];
        let mut s3 = vec1[3] * vec2[idx(ind1[3])];
        i = 4;
        while i + 4 <= nnz1 {
            s0 += vec1[i] * vec2[idx(ind1[i])];
            s1 += vec1[i + 1] * vec2[idx(ind1[i + 1])];
            s2 += vec1[i + 2] * vec2[idx(ind1[i + 2])];
            s3 += vec1[i + 3] * vec2[idx(ind1[i + 3])];
            i += 4;
        }
        res = (s0 + s2) + (s1 + s3);
    }

    let rem = nnz1 - i;
    if rem >= 1 {
        res += vec1[i] * vec2[idx(ind1[i])];
        if rem >= 2 {
            res += vec1[i + 1] * vec2[idx(ind1[i + 1])];
            if rem >= 3 {
                res += vec1[i + 2] * vec2[idx(ind1[i + 2])];
            }
        }
    }

    res
}

/// Supernode 3-row sparse-dense dot product (`mju_dotSparseX3`).
#[inline]
#[must_use]
#[allow(clippy::similar_names)]
pub fn dot_sparse_x3(
    vec10: &[Real],
    vec11: &[Real],
    vec12: &[Real],
    vec2: &[Real],
    nnz1: usize,
    ind1: &[i32],
) -> [Real; 3] {
    let mut i = 0;
    let mut res0: Real = 0.0;
    let mut res1: Real = 0.0;
    let mut res2: Real = 0.0;

    if nnz1 >= 4 {
        let (v0, v1, v2, v3) = (
            vec2[idx(ind1[0])],
            vec2[idx(ind1[1])],
            vec2[idx(ind1[2])],
            vec2[idx(ind1[3])],
        );
        let mut s0 = [vec10[0] * v0, vec10[1] * v1, vec10[2] * v2, vec10[3] * v3];
        let mut s1 = [vec11[0] * v0, vec11[1] * v1, vec11[2] * v2, vec11[3] * v3];
        let mut s2 = [vec12[0] * v0, vec12[1] * v1, vec12[2] * v2, vec12[3] * v3];
        i = 4;
        while i + 4 <= nnz1 {
            let w0 = vec2[idx(ind1[i])];
            let w1 = vec2[idx(ind1[i + 1])];
            let w2 = vec2[idx(ind1[i + 2])];
            let w3 = vec2[idx(ind1[i + 3])];
            s0[0] += vec10[i] * w0;
            s0[1] += vec10[i + 1] * w1;
            s0[2] += vec10[i + 2] * w2;
            s0[3] += vec10[i + 3] * w3;
            s1[0] += vec11[i] * w0;
            s1[1] += vec11[i + 1] * w1;
            s1[2] += vec11[i + 2] * w2;
            s1[3] += vec11[i + 3] * w3;
            s2[0] += vec12[i] * w0;
            s2[1] += vec12[i + 1] * w1;
            s2[2] += vec12[i + 2] * w2;
            s2[3] += vec12[i + 3] * w3;
            i += 4;
        }
        res0 = (s0[0] + s0[2]) + (s0[1] + s0[3]);
        res1 = (s1[0] + s1[2]) + (s1[1] + s1[3]);
        res2 = (s2[0] + s2[2]) + (s2[1] + s2[3]);
    }

    let rem = nnz1 - i;
    if rem >= 1 {
        let v2 = vec2[idx(ind1[i])];
        res0 += vec10[i] * v2;
        res1 += vec11[i] * v2;
        res2 += vec12[i] * v2;
        if rem >= 2 {
            let v2 = vec2[idx(ind1[i + 1])];
            res0 += vec10[i + 1] * v2;
            res1 += vec11[i + 1] * v2;
            res2 += vec12[i + 1] * v2;
            if rem >= 3 {
                let v2 = vec2[idx(ind1[i + 2])];
                res0 += vec10[i + 2] * v2;
                res1 += vec11[i + 2] * v2;
                res2 += vec12[i + 2] * v2;
            }
        }
    }

    [res0, res1, res2]
}

/// Supernode 2-row sparse-dense dot product (`dotSparseX2`).
#[inline]
#[must_use]
pub fn dot_sparse_x2(
    vec10: &[Real],
    vec11: &[Real],
    vec2: &[Real],
    nnz1: usize,
    ind1: &[i32],
) -> [Real; 2] {
    let mut i = 0;
    let mut res0: Real = 0.0;
    let mut res1: Real = 0.0;

    if nnz1 >= 4 {
        let (v0, v1, v2, v3) = (
            vec2[idx(ind1[0])],
            vec2[idx(ind1[1])],
            vec2[idx(ind1[2])],
            vec2[idx(ind1[3])],
        );
        let mut s0 = [vec10[0] * v0, vec10[1] * v1, vec10[2] * v2, vec10[3] * v3];
        let mut s1 = [vec11[0] * v0, vec11[1] * v1, vec11[2] * v2, vec11[3] * v3];
        i = 4;
        while i + 4 <= nnz1 {
            let w0 = vec2[idx(ind1[i])];
            let w1 = vec2[idx(ind1[i + 1])];
            let w2 = vec2[idx(ind1[i + 2])];
            let w3 = vec2[idx(ind1[i + 3])];
            s0[0] += vec10[i] * w0;
            s0[1] += vec10[i + 1] * w1;
            s0[2] += vec10[i + 2] * w2;
            s0[3] += vec10[i + 3] * w3;
            s1[0] += vec11[i] * w0;
            s1[1] += vec11[i + 1] * w1;
            s1[2] += vec11[i + 2] * w2;
            s1[3] += vec11[i + 3] * w3;
            i += 4;
        }
        res0 = (s0[0] + s0[2]) + (s0[1] + s0[3]);
        res1 = (s1[0] + s1[2]) + (s1[1] + s1[3]);
    }

    let rem = nnz1 - i;
    if rem >= 1 {
        let v2 = vec2[idx(ind1[i])];
        res0 += vec10[i] * v2;
        res1 += vec11[i] * v2;
        if rem >= 2 {
            let v2 = vec2[idx(ind1[i + 1])];
            res0 += vec10[i + 1] * v2;
            res1 += vec11[i + 1] * v2;
            if rem >= 3 {
                let v2 = vec2[idx(ind1[i + 2])];
                res0 += vec10[i + 2] * v2;
                res1 += vec11[i + 2] * v2;
            }
        }
    }

    [res0, res1]
}

/// Sparse-sparse dot product of two sorted sparse vectors (`mju_dotSparse2`).
#[must_use]
pub fn dot_sparse2(
    vec1: &[Real],
    ind1: &[i32],
    nnz1: usize,
    vec2: &[Real],
    ind2: &[i32],
    nnz2: usize,
) -> Real {
    if nnz1 == 0 || nnz2 == 0 {
        return 0.0;
    }
    let mut i1 = 0;
    let mut i2 = 0;
    let mut res: Real = 0.0;
    while i1 < nnz1 && i2 < nnz2 {
        match ind1[i1].cmp(&ind2[i2]) {
            Ordering::Equal => {
                res += vec1[i1] * vec2[i2];
                i1 += 1;
                i2 += 1;
            }
            Ordering::Less => i1 += 1,
            Ordering::Greater => i2 += 1,
        }
    }
    res
}

// ------------------------------ Dense <-> CSR conversions ------------------------------

/// Convert an `nr x nc` row-major dense matrix to CSR (`mju_dense2sparse`).
///
/// # Errors
/// Returns [`SparseOverflowError`] when `res` or `colind` has fewer slots than the number of
/// non-zero entries (or `0` capacity when `nr * nc > 0` has non-zeros, matching `nnz <= 0` in C).
pub fn dense2sparse(
    res: &mut [Real],
    mat: &[Real],
    nr: usize,
    nc: usize,
    rownnz: &mut [i32],
    rowadr: &mut [i32],
    colind: &mut [i32],
) -> Result<(), SparseOverflowError> {
    let cap = res.len().min(colind.len());
    if cap == 0 {
        return Err(SparseOverflowError);
    }

    let mut adr = 0_usize;
    for r in 0..nr {
        rownnz[r] = 0;
        rowadr[r] = to_i32(adr);
        for c in 0..nc {
            let val = mat[r * nc + c];
            if val != 0.0 {
                if adr >= cap {
                    return Err(SparseOverflowError);
                }
                colind[adr] = to_i32(c);
                rownnz[r] += 1;
                res[adr] = val;
                adr += 1;
            }
        }
    }
    Ok(())
}

/// Convert an `nr x nc` CSR matrix to row-major dense (`mju_sparse2dense`).
pub fn sparse2dense(
    res: &mut [Real],
    mat: &[Real],
    nr: usize,
    nc: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
) {
    res[..nr * nc].fill(0.0);
    for r in 0..nr {
        let adr = idx(rowadr[r]);
        let nnz = idx(rownnz[r]);
        for i in 0..nnz {
            let col = idx(colind[adr + i]);
            res[r * nc + col] = mat[adr + i];
        }
    }
}

/// Convert a lower-triangular symmetric `n x n` CSR matrix to full dense (`mju_sym2dense`).
pub fn sym2dense(
    res: &mut [Real],
    mat: &[Real],
    n: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
) {
    res[..n * n].fill(0.0);
    for i in 0..n {
        let adr = idx(rowadr[i]);
        let nnz = idx(rownnz[i]);
        for j in 0..nnz {
            let col = idx(colind[adr + j]);
            if col <= i {
                let v = mat[adr + j];
                res[i * n + col] = v;
                res[col * n + i] = v;
            }
        }
    }
}

/// Copy selected CSR rows `rows` from `mat` into `res` (`mju_copySparse`).
pub fn copy_sparse(res: &mut [Real], mat: &[Real], rownnz: &[i32], rowadr: &[i32], rows: &[i32]) {
    for &row in rows {
        let r = idx(row);
        let adr = idx(rowadr[r]);
        let nnz = idx(rownnz[r]);
        res[adr..adr + nnz].copy_from_slice(&mat[adr..adr + nnz]);
    }
}

/// Zero selected CSR rows `rows` in `res` (`mju_zeroSparse`).
pub fn zero_sparse(res: &mut [Real], rownnz: &[i32], rowadr: &[i32], rows: &[i32]) {
    for &row in rows {
        let r = idx(row);
        let adr = idx(rowadr[r]);
        let nnz = idx(rownnz[r]);
        res[adr..adr + nnz].fill(0.0);
    }
}

// ------------------------------ Sparse matrix-vector products ------------------------------

/// Sparse matrix-vector product `res = mat * vec` with optional supernode row batching (`mju_mulMatVecSparse`).
#[allow(clippy::too_many_arguments)]
pub fn mul_mat_vec_sparse(
    res: &mut [Real],
    mat: &[Real],
    vec: &[Real],
    nr: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    rowsuper: Option<&[i32]>,
) {
    let Some(rowsuper) = rowsuper else {
        for r in 0..nr {
            let adr = idx(rowadr[r]);
            let nnz = idx(rownnz[r]);
            res[r] = dot_sparse(&mat[adr..], vec, nnz, &colind[adr..]);
        }
        return;
    };

    let mut r = 0;
    while r < nr {
        let mut rs = idx(rowsuper[r]);
        if rs > 0 {
            rs += 1;
            let nnz = idx(rownnz[r]);
            let ind_adr = idx(rowadr[r]);
            let ind = &colind[ind_adr..ind_adr + nnz];

            while rs >= 3 {
                let a0 = idx(rowadr[r]);
                let a1 = idx(rowadr[r + 1]);
                let a2 = idx(rowadr[r + 2]);
                let [o0, o1, o2] = dot_sparse_x3(
                    &mat[a0..a0 + nnz],
                    &mat[a1..a1 + nnz],
                    &mat[a2..a2 + nnz],
                    vec,
                    nnz,
                    ind,
                );
                res[r] = o0;
                res[r + 1] = o1;
                res[r + 2] = o2;
                r += 3;
                rs -= 3;
            }

            if rs == 2 {
                let a0 = idx(rowadr[r]);
                let a1 = idx(rowadr[r + 1]);
                let [o0, o1] = dot_sparse_x2(&mat[a0..a0 + nnz], &mat[a1..a1 + nnz], vec, nnz, ind);
                res[r] = o0;
                res[r + 1] = o1;
                r += 2;
                continue;
            } else if rs == 0 {
                continue;
            }
        }

        let adr = idx(rowadr[r]);
        let nnz = idx(rownnz[r]);
        res[r] = dot_sparse(&mat[adr..], vec, nnz, &colind[adr..]);
        r += 1;
    }
}

/// Transposed sparse matrix-vector product `res = mat^T * vec` (`mju_mulMatTVecSparse`).
#[allow(clippy::too_many_arguments)]
pub fn mul_mat_t_vec_sparse(
    res: &mut [Real],
    mat: &[Real],
    vec: &[Real],
    nr: usize,
    nc: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
) {
    res[..nc].fill(0.0);
    for (i, &scl) in vec.iter().take(nr).enumerate() {
        if scl == 0.0 {
            continue;
        }
        let nnz = idx(rownnz[i]);
        let adr = idx(rowadr[i]);
        let ind = &colind[adr..adr + nnz];
        let row = &mat[adr..adr + nnz];
        for j in 0..nnz {
            res[idx(ind[j])] += row[j] * scl;
        }
    }
}

/// Multiply lower-triangular symmetric CSR matrix by vector:
/// `res = (mat + strict_upper(mat^T)) * vec` (`mju_mulSymVecSparse`).
pub fn mul_sym_vec_sparse(
    res: &mut [Real],
    mat: &[Real],
    vec: &[Real],
    n: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
) {
    for i in 0..n {
        let adr = idx(rowadr[i]);
        let nnz = idx(rownnz[i]);
        let diag = nnz - 1;
        let row = &mat[adr..adr + nnz];
        let ind = &colind[adr..adr + nnz];

        let vec_i = vec[i];
        let mut res_i = row[diag] * vec_i;

        for k in (0..diag).rev() {
            let j = idx(ind[k]);
            let val = row[k];
            res_i += val * vec[j];
            res[j] += val * vec_i;
        }
        res[i] = res_i;
    }
}

// ------------------------------ Sparse vector & matrix combinations ------------------------------

/// Count non-zero indices in the union of two sorted index arrays (`mju_combineSparseCount`).
#[must_use]
pub fn combine_sparse_count(a_ind: &[i32], b_ind: &[i32]) -> usize {
    let mut a = 0;
    let mut b = 0;
    let mut common = 0;
    while a < a_ind.len() && b < b_ind.len() {
        match a_ind[a].cmp(&b_ind[b]) {
            Ordering::Equal => {
                common += 1;
                a += 1;
                b += 1;
            }
            Ordering::Less => a += 1,
            Ordering::Greater => b += 1,
        }
    }
    a_ind.len() + b_ind.len() - common
}

/// Combine two sparse vectors in place: `dst = a * dst + b * src`, returning the resulting `nnz` (`mju_combineSparse`).
///
/// `dst` and `dst_ind` must have capacity at least `combine_sparse_count(&dst_ind[..dst_nnz], &src_ind[..src_nnz])`.
#[allow(clippy::float_cmp, clippy::too_many_arguments)]
pub fn combine_sparse(
    dst: &mut [Real],
    src: &[Real],
    a: Real,
    b: Real,
    dst_nnz: usize,
    src_nnz: usize,
    dst_ind: &mut [i32],
    src_ind: &[i32],
) -> usize {
    if dst_nnz == src_nnz && dst_ind[..dst_nnz] == src_ind[..src_nnz] {
        add_to_scl_scl(&mut dst[..dst_nnz], &src[..src_nnz], a, b);
        return dst_nnz;
    }

    let nnz = combine_sparse_count(&dst_ind[..dst_nnz], &src_ind[..src_nnz]);
    let mut bi = dst_nnz;
    let mut si = src_nnz;
    let mut w = nnz;

    while bi > 0 && si > 0 {
        let badr = dst_ind[bi - 1];
        let sadr = src_ind[si - 1];
        w -= 1;
        match badr.cmp(&sadr) {
            Ordering::Equal => {
                dst[w] = a * dst[bi - 1] + b * src[si - 1];
                dst_ind[w] = badr;
                bi -= 1;
                si -= 1;
            }
            Ordering::Greater => {
                dst[w] = a * dst[bi - 1];
                dst_ind[w] = badr;
                bi -= 1;
            }
            Ordering::Less => {
                dst[w] = b * src[si - 1];
                dst_ind[w] = sadr;
                si -= 1;
            }
        }
    }

    while si > 0 {
        w -= 1;
        si -= 1;
        dst[w] = b * src[si];
        dst_ind[w] = src_ind[si];
    }

    if a != 1.0 {
        for slot in &mut dst[..bi] {
            *slot *= a;
        }
    }

    nnz
}

/// Accumulate `dst += scl * src` only at indices common to `inddst[..nnzdst]` and `indsrc[..nnzsrc]` (`mju_addToSclSparseInc`).
#[allow(clippy::similar_names)]
pub fn add_to_scl_sparse_inc(
    dst: &mut [Real],
    src: &[Real],
    nnzdst: usize,
    inddst: &[i32],
    nnzsrc: usize,
    indsrc: &[i32],
    scl: Real,
) {
    if nnzdst == 0 || nnzsrc == 0 || scl == 0.0 {
        return;
    }
    let mut adrs = 0;
    let mut adrd = 0;
    while adrs < nnzsrc && adrd < nnzdst {
        match indsrc[adrs].cmp(&inddst[adrd]) {
            Ordering::Equal => {
                dst[adrd] += scl * src[adrs];
                adrs += 1;
                adrd += 1;
            }
            Ordering::Less => adrs += 1,
            Ordering::Greater => adrd += 1,
        }
    }
}

/// Incomplete sparse combination `dst = a * dst + b * src` restricted to `dst_ind`'s sparsity pattern (`mju_combineSparseInc`).
#[allow(clippy::float_cmp, clippy::too_many_arguments)]
pub fn combine_sparse_inc(
    dst: &mut [Real],
    src: &[Real],
    a: Real,
    b: Real,
    dst_nnz: usize,
    src_nnz: usize,
    dst_ind: &[i32],
    src_ind: &[i32],
) {
    if dst_nnz == src_nnz && dst_ind[..dst_nnz] == src_ind[..src_nnz] {
        add_to_scl_scl(&mut dst[..dst_nnz], &src[..src_nnz], a, b);
        return;
    }
    if a != 1.0 {
        scl_in_place(&mut dst[..dst_nnz], a);
    }
    add_to_scl_sparse_inc(dst, src, dst_nnz, dst_ind, src_nnz, src_ind, b);
}

/// Add sparse CSR matrix `m` into preallocated sparse destination `dst` (`mju_addToMatSparse`).
#[allow(clippy::too_many_arguments)]
pub fn add_to_mat_sparse(
    dst: &mut [Real],
    rownnz: &mut [i32],
    rowadr: &[i32],
    colind: &mut [i32],
    nr: usize,
    m_val: &[Real],
    m_rownnz: &[i32],
    m_rowadr: &[i32],
    m_colind: &[i32],
) {
    for i in 0..nr {
        let d_adr = idx(rowadr[i]);
        let s_adr = idx(m_rowadr[i]);
        let d_nnz = idx(rownnz[i]);
        let s_nnz = idx(m_rownnz[i]);
        let new_nnz = combine_sparse(
            &mut dst[d_adr..],
            &m_val[s_adr..s_adr + s_nnz],
            1.0,
            1.0,
            d_nnz,
            s_nnz,
            &mut colind[d_adr..],
            &m_colind[s_adr..s_adr + s_nnz],
        );
        rownnz[i] = to_i32(new_nnz);
    }
}

/// Add lower-triangular symmetric CSR matrix `mat` into dense `n x n` matrix `res`,
/// mirroring into the strict upper triangle when `flg_upper` is true (`mju_addToSymSparse`).
pub fn add_to_sym_sparse(
    res: &mut [Real],
    mat: &[Real],
    n: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    flg_upper: bool,
) {
    for i in 0..n {
        let start = idx(rowadr[i]);
        let end = start + idx(rownnz[i]);
        for adr in start..end {
            let val = mat[adr];
            let j = idx(colind[adr]);
            res[i * n + j] += val;
            if flg_upper && j < i {
                res[j * n + i] += val;
            }
        }
    }
}

/// Compress a CSR matrix in place, removing elements with `|value| <= minval` when `minval >= 0`
/// and packing row storage contiguously (`mju_compressSparse`). Returns total remaining non-zeros.
pub fn compress_sparse(
    mat: &mut [Real],
    nr: usize,
    rownnz: &mut [i32],
    rowadr: &mut [i32],
    colind: &mut [i32],
    minval: Real,
) -> usize {
    if nr == 0 {
        return 0;
    }
    let remove_small = minval >= 0.0;
    let mut adr = 0_usize;
    for r in 0..nr {
        let rowadr_old = idx(rowadr[r]);
        rowadr[r] = to_i32(adr);

        let mut nnz = 0_usize;
        let end = rowadr_old + idx(rownnz[r]);
        for adr_old in rowadr_old..end {
            if remove_small && mat[adr_old].abs() <= minval {
                continue;
            }
            if adr != adr_old {
                mat[adr] = mat[adr_old];
                colind[adr] = colind[adr_old];
            }
            adr += 1;
            if remove_small {
                nnz += 1;
            }
        }
        if remove_small {
            rownnz[r] = to_i32(nnz);
        }
    }
    idx(rowadr[nr - 1]) + idx(rownnz[nr - 1])
}

/// Merge two sorted integer chains without duplicates, returning the merged length (`mj_mergeSorted` / `mju_addChains`).
pub fn merge_sorted(res: &mut [i32], chain1: &[i32], chain2: &[i32]) -> usize {
    let mut i = 0;
    let mut j = 0;
    let mut k = 0;
    while i < chain1.len() && j < chain2.len() {
        let c1 = chain1[i];
        let c2 = chain2[j];
        match c1.cmp(&c2) {
            Ordering::Equal => {
                res[k] = c1;
                i += 1;
                j += 1;
            }
            Ordering::Less => {
                res[k] = c1;
                i += 1;
            }
            Ordering::Greater => {
                res[k] = c2;
                j += 1;
            }
        }
        k += 1;
    }
    if i < chain1.len() {
        let rem = chain1.len() - i;
        res[k..k + rem].copy_from_slice(&chain1[i..]);
        k += rem;
    } else if j < chain2.len() {
        let rem = chain2.len() - j;
        res[k..k + rem].copy_from_slice(&chain2[j..]);
        k += rem;
    }
    k
}

// ------------------------------ Supernodes, transpose, sorting & maps ------------------------------

/// Construct CSR row supernodes (`mju_superSparse`).
///
/// `rowsuper[r]` stores the number of immediately following rows (`r+1 ..= r+rowsuper[r]`) that
/// share identical `rownnz` and `colind` with row `r`.
pub fn super_sparse(
    nr: usize,
    rowsuper: &mut [i32],
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
) {
    if nr == 0 {
        return;
    }
    for r in 0..(nr - 1) {
        if rownnz[r] == rownnz[r + 1] {
            let nnz = idx(rownnz[r]);
            let a0 = idx(rowadr[r]);
            let a1 = idx(rowadr[r + 1]);
            rowsuper[r] = i32::from(colind[a0..a0 + nnz] == colind[a1..a1 + nnz]);
        } else {
            rowsuper[r] = 0;
        }
    }
    rowsuper[nr - 1] = 0;
    for r in (0..(nr - 1)).rev() {
        if rowsuper[r] != 0 {
            rowsuper[r] += rowsuper[r + 1];
        }
    }
}

/// Transpose an `nr x nc` CSR matrix into an `nc x nr` CSR matrix (`mju_transposeSparse`).
///
/// - If `res` is `None`, performs pattern-only scatter into `res_colind`.
/// - If `res_rownnz` is `None`, skips the counting pass and assumes `res_rowadr[..nc]` holds
///   zero-based precomputed row starts on entry (restored on exit).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn transpose_sparse(
    res: Option<&mut [Real]>,
    mat: &[Real],
    nr: usize,
    nc: usize,
    res_rownnz: Option<&mut [i32]>,
    res_rowadr: &mut [i32],
    res_colind: &mut [i32],
    mut res_rowsuper: Option<&mut [i32]>,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    rowsuper: Option<&[i32]>,
) {
    if nr == 0 || nc == 0 {
        return;
    }

    let row_offset = idx(rowadr[0]);

    if let Some(res_rownnz) = res_rownnz {
        res_rownnz[..nc].fill(0);

        if let Some(ref mut out_super) = res_rowsuper {
            out_super[..nc - 1].fill(1);
            out_super[nc - 1] = 0;

            let mut r = 0;
            while r < nr {
                let ns = rowsuper.map_or(1, |rs| idx(rs[r]) + 1);
                let nnz = idx(rownnz[r]);
                if nnz > 0 {
                    let start = idx(rowadr[r]) - row_offset;
                    let col_r = &colind[start..start + nnz];
                    let ns_i32 = to_i32(ns);
                    let mut c_prev = idx(col_r[0]);
                    res_rownnz[c_prev] += ns_i32;
                    if c_prev > 0 {
                        out_super[c_prev - 1] = 0;
                    }
                    for &c_raw in &col_r[1..] {
                        let c = idx(c_raw);
                        res_rownnz[c] += ns_i32;
                        if c != c_prev + 1 {
                            out_super[c - 1] = 0;
                        }
                        c_prev = c;
                    }
                }
                r += ns;
            }

            for i in 0..(nc - 1) {
                out_super[i] &= i32::from(res_rownnz[i] == res_rownnz[i + 1]);
            }
            for i in (0..(nc - 1)).rev() {
                if out_super[i] != 0 {
                    out_super[i] += out_super[i + 1];
                }
            }
        } else {
            let mut r = 0;
            while r < nr {
                let ns = rowsuper.map_or(1, |rs| idx(rs[r]) + 1);
                let nnz = idx(rownnz[r]);
                if nnz > 0 {
                    let start = idx(rowadr[r]) - row_offset;
                    let ns_i32 = to_i32(ns);
                    for &c_raw in &colind[start..start + nnz] {
                        res_rownnz[idx(c_raw)] += ns_i32;
                    }
                }
                r += ns;
            }
        }

        res_rowadr[0] = 0;
        for i in 1..nc {
            res_rowadr[i] = res_rowadr[i - 1] + res_rownnz[i - 1];
        }
    }

    if let Some(res) = res {
        let mut r = 0;
        while r < nr {
            let mut ns = rowsuper.map_or(1, |rs| idx(rs[r]) + 1);
            let nnz = idx(rownnz[r]);
            if nnz == 0 {
                r += ns;
                continue;
            }
            let start0 = idx(rowadr[r]) - row_offset;
            if ns > 1 && idx(rowadr[r + ns - 1]) - row_offset != start0 + (ns - 1) * nnz {
                ns = 1;
            }
            let col_r = &colind[start0..start0 + nnz];
            let mat_r = &mat[start0..start0 + ns * nnz];

            for j in 0..nnz {
                let c = idx(col_r[j]);
                let adr = idx(res_rowadr[c]);
                res_rowadr[c] = to_i32(adr + ns);
                for s in 0..ns {
                    res_colind[adr + s] = to_i32(r + s);
                    res[adr + s] = mat_r[s * nnz + j];
                }
            }
            r += ns;
        }
    } else {
        let mut r = 0;
        while r < nr {
            let ns = rowsuper.map_or(1, |rs| idx(rs[r]) + 1);
            let nnz = idx(rownnz[r]);
            if nnz > 0 {
                let start0 = idx(rowadr[r]) - row_offset;
                let col_r = &colind[start0..start0 + nnz];
                for &c_raw in col_r {
                    let c = idx(c_raw);
                    let adr = idx(res_rowadr[c]);
                    res_rowadr[c] = to_i32(adr + ns);
                    for s in 0..ns {
                        res_colind[adr + s] = to_i32(r + s);
                    }
                }
            }
            r += ns;
        }
    }

    for i in (1..nc).rev() {
        res_rowadr[i] = res_rowadr[i - 1];
    }
    res_rowadr[0] = 0;
}

/// Sort a sparse row `(colind[..nnz], val[..nnz])` ascending by `colind` using Shell/insertion sort (`mju_sortSparseRow`).
pub fn sort_sparse_row(nnz: usize, colind: &mut [i32], val: &mut [Real]) {
    let mut gap = if nnz > 24 { nnz >> 1 } else { 1 };
    while gap > 0 {
        for a in gap..nnz {
            let c = colind[a];
            let v = val[a];
            let mut b = a;
            while b >= gap && colind[b - gap] > c {
                colind[b] = colind[b - gap];
                val[b] = val[b - gap];
                b -= gap;
            }
            colind[b] = c;
            val[b] = v;
        }
        gap >>= 1;
    }
}

/// Sort `list` in ascending order using insertion sort (`mju_insertionSortInt`).
pub fn insertion_sort_int(list: &mut [i32]) {
    for i in 1..list.len() {
        let x = list[i];
        let mut j = i;
        while j > 0 && list[j - 1] > x {
            list[j] = list[j - 1];
            j -= 1;
        }
        list[j] = x;
    }
}

/// Build gather indices `map` mapping `src` CSR slots to `res` CSR slots assuming
/// `pattern(res) \subseteq pattern(src)` (`mju_sparseMap`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_map(
    map: &mut [i32],
    nr: usize,
    res_rowadr: &[i32],
    res_rownnz: &[i32],
    res_colind: &[i32],
    src_rowadr: &[i32],
    src_rownnz: &[i32],
    src_colind: &[i32],
) {
    for i in 0..nr {
        let mut res_cursor = idx(res_rowadr[i]);
        let res_end = res_cursor + idx(res_rownnz[i]);
        let mut src_cursor = idx(src_rowadr[i]);
        let src_end = src_cursor + idx(src_rownnz[i]);

        while res_cursor < res_end {
            let res_col = res_colind[res_cursor];
            while src_cursor < src_end && src_colind[src_cursor] < res_col {
                src_cursor += 1;
            }
            map[res_cursor] = to_i32(src_cursor);
            res_cursor += 1;
            src_cursor += 1;
        }
    }
}

/// Build masked-gather `map` (`-1` where absent) copying lower-triangular `src` CSR into
/// symmetric `res` CSR (`mju_lower2SymMap`). `cursor` is scratch of length `nr`.
#[allow(clippy::too_many_arguments)]
pub fn lower2sym_map(
    map: &mut [i32],
    nr: usize,
    res_rowadr: &[i32],
    res_rownnz: &[i32],
    res_colind: &[i32],
    src_rowadr: &[i32],
    src_rownnz: &[i32],
    src_colind: &[i32],
    cursor: &mut [i32],
) {
    if nr == 0 {
        return;
    }
    let nnz = idx(res_rowadr[nr - 1]) + idx(res_rownnz[nr - 1]);
    map[..nnz].fill(-1);
    cursor[..nr].copy_from_slice(&res_rowadr[..nr]);

    for i in 0..nr {
        let i_i32 = to_i32(i);
        let src_start = idx(src_rowadr[i]);
        let src_end = src_start + idx(src_rownnz[i]);

        for (k, &j_i32) in src_colind.iter().enumerate().take(src_end).skip(src_start) {
            if j_i32 > i_i32 {
                break;
            }
            let j = idx(j_i32);

            let res_end_i = idx(res_rowadr[i]) + idx(res_rownnz[i]);
            let mut c = idx(cursor[i]);
            while c < res_end_i && res_colind[c] < j_i32 {
                c += 1;
            }
            if c < res_end_i && res_colind[c] == j_i32 {
                map[c] = to_i32(k);
                c += 1;
            }
            cursor[i] = to_i32(c);

            if j != i {
                let res_end_j = idx(res_rowadr[j]) + idx(res_rownnz[j]);
                let mut cj = idx(cursor[j]);
                while cj < res_end_j && res_colind[cj] < i_i32 {
                    cj += 1;
                }
                if cj < res_end_j && res_colind[cj] == i_i32 {
                    map[cj] = to_i32(k);
                    cj += 1;
                }
                cursor[j] = to_i32(cj);
            }
        }
    }
}

// ------------------------------ Kinematic-tree system sparsity builders ------------------------------

/// Construct CSR sparsity pattern of a DoF-DoF system matrix (`M`, `C`, or `D`; `mj_makeDofDofSparse`).
///
/// # Errors
/// Returns [`SparseTopologyError`] if `dof_parentid` / `dof_simplenum` produce non-zero remaining
/// slots, mismatch the expected total `nnz` (`nD` if `upper`, else `nC` if `reduced`, else `nM`),
/// or omit a diagonal element.
#[allow(clippy::too_many_arguments)]
pub fn make_dof_dof_sparse(
    nv: usize,
    n_c: usize,
    n_d: usize,
    n_m: usize,
    dof_parentid: &[i32],
    dof_simplenum: &[i32],
    rownnz: &mut [i32],
    rowadr: &mut [i32],
    diag: Option<&mut [i32]>,
    colind: &mut [i32],
    reduced: bool,
    upper: bool,
    remaining: &mut [i32],
) -> Result<(), SparseTopologyError> {
    if nv == 0 {
        return Ok(());
    }

    rownnz[..nv].fill(0);
    for i in (0..nv).rev() {
        rownnz[i] += 1;
        if !(reduced && dof_simplenum[i] != 0) {
            let mut j = dof_parentid[i];
            while j >= 0 {
                let ju = idx(j);
                rownnz[i] += 1;
                if upper {
                    rownnz[ju] += 1;
                }
                j = dof_parentid[ju];
            }
        }
    }

    rowadr[0] = 0;
    for i in 1..nv {
        rowadr[i] = rowadr[i - 1] + rownnz[i - 1];
    }

    remaining[..nv].copy_from_slice(&rownnz[..nv]);
    for i in (0..nv).rev() {
        let i_i32 = to_i32(i);
        remaining[i] -= 1;
        colind[idx(rowadr[i] + remaining[i])] = i_i32;

        if !(reduced && dof_simplenum[i] != 0) {
            let mut j = dof_parentid[i];
            while j >= 0 {
                let ju = idx(j);
                remaining[i] -= 1;
                colind[idx(rowadr[i] + remaining[i])] = j;
                if upper {
                    remaining[ju] -= 1;
                    colind[idx(rowadr[ju] + remaining[ju])] = i_i32;
                }
                j = dof_parentid[ju];
            }
        }
    }

    if remaining[..nv].iter().any(|&r| r != 0) {
        return Err(SparseTopologyError::UnexpectedRemaining);
    }

    let expected_nnz = if upper {
        n_d
    } else if reduced {
        n_c
    } else {
        n_m
    };
    if idx(rowadr[nv - 1]) + idx(rownnz[nv - 1]) != expected_nnz {
        return Err(SparseTopologyError::NnzMismatch);
    }

    if let Some(diag) = diag {
        for i in 0..nv {
            let i_i32 = to_i32(i);
            let adr = idx(rowadr[i]);
            let nnz = idx(rownnz[i]);
            let mut j = 0;
            while j < nnz && colind[adr + j] < i_i32 {
                j += 1;
            }
            if j >= nnz || colind[adr + j] != i_i32 {
                return Err(SparseTopologyError::MissingDiagonal);
            }
            diag[i] = to_i32(j);
        }
    }

    Ok(())
}

/// Construct CSR sparsity pattern of the body-DoF dependency matrix `B` (`mj_makeBSparse`).
///
/// # Errors
/// Returns [`SparseTopologyError`] if `B_rownnz[0] != nv`, total non-zeros differ from `n_b`, or
/// per-row incremental counts disagree with `B_rownnz`.
#[allow(clippy::too_many_arguments)]
pub fn make_b_sparse(
    nv: usize,
    nbody: usize,
    n_b: usize,
    body_dofnum: &[i32],
    body_parentid: &[i32],
    body_dofadr: &[i32],
    b_rownnz: &mut [i32],
    b_rowadr: &mut [i32],
    b_colind: &mut [i32],
    count: &mut [i32],
) -> Result<(), SparseTopologyError> {
    if nbody == 0 {
        return Ok(());
    }

    b_rownnz[..nbody].fill(0);
    for i in (1..nbody).rev() {
        b_rownnz[i] += body_dofnum[i];
        let par = idx(body_parentid[i]);
        b_rownnz[par] += b_rownnz[i];
    }

    if idx(b_rownnz[0]) != nv {
        return Err(SparseTopologyError::RootSubtreeDofMismatch);
    }

    for i in 0..nbody {
        let mut j = body_parentid[i];
        while j > 0 {
            let ju = idx(j);
            b_rownnz[i] += body_dofnum[ju];
            j = body_parentid[ju];
        }
    }

    b_rowadr[0] = 0;
    for i in 1..nbody {
        b_rowadr[i] = b_rowadr[i - 1] + b_rownnz[i - 1];
    }

    if idx(b_rowadr[nbody - 1]) + idx(b_rownnz[nbody - 1]) != n_b {
        return Err(SparseTopologyError::NnzMismatch);
    }

    count[..nbody].fill(0);

    for i in (1..nbody).rev() {
        let dof_num = idx(body_dofnum[i]);
        for n in 0..dof_num {
            let slot = idx(b_rowadr[i] + count[i]);
            b_colind[slot] = body_dofadr[i] + to_i32(n);
            count[i] += 1;
        }
        let par = idx(body_parentid[i]);
        let cnt_i = idx(count[i]);
        for n in 0..cnt_i {
            let val = b_colind[idx(b_rowadr[i]) + n];
            let dst = idx(b_rowadr[par] + count[par]);
            b_colind[dst] = val;
            count[par] += 1;
        }
    }

    for i in 0..nbody {
        let mut par = body_parentid[i];
        while par > 0 {
            let pu = idx(par);
            let dof_num = idx(body_dofnum[pu]);
            for n in 0..dof_num {
                let dst = idx(b_rowadr[i] + count[i]);
                b_colind[dst] = body_dofadr[pu] + to_i32(n);
                count[i] += 1;
            }
            par = body_parentid[pu];
        }
    }

    for i in 0..nbody {
        if b_rownnz[i] != count[i] {
            return Err(SparseTopologyError::UnexpectedRemaining);
        }
        let cnt = idx(count[i]);
        if cnt > 1 {
            let start = idx(b_rowadr[i]);
            insertion_sort_int(&mut b_colind[start..start + cnt]);
        }
    }

    Ok(())
}

/// Construct index mappings `mapM2D`, `mapD2M`, and `mapM2M` between `M` (reduced CSR),
/// `D` (symmetric CSR), and legacy `qM` (`mj_makeDofDofMaps`).
///
/// - `m_idx_scratch` must have length at least `n_m`.
/// - `row_scratch` must have length at least `nv`.
///
/// # Errors
/// Returns [`SparseTopologyError`] if legacy-to-CSR `mapM2M` leaves unassigned slots.
#[allow(clippy::similar_names, clippy::too_many_arguments)]
pub fn make_dof_dof_maps(
    nv: usize,
    n_m: usize,
    n_c: usize,
    dof_madr: &[i32],
    dof_simplenum: &[i32],
    dof_parentid: &[i32],
    d_rownnz: &[i32],
    d_rowadr: &[i32],
    d_colind: &[i32],
    m_rownnz: &[i32],
    m_rowadr: &[i32],
    m_colind: &[i32],
    map_m2d: &mut [i32],
    map_d2m: &mut [i32],
    map_m2m: &mut [i32],
    m_idx_scratch: &mut [i32],
    row_scratch: &mut [i32],
) -> Result<(), SparseTopologyError> {
    lower2sym_map(
        map_m2d,
        nv,
        d_rowadr,
        d_rownnz,
        d_colind,
        m_rowadr,
        m_rownnz,
        m_colind,
        row_scratch,
    );

    sparse_map(
        map_d2m, nv, m_rowadr, m_rownnz, m_colind, d_rowadr, d_rownnz, d_colind,
    );

    for (i, slot) in m_idx_scratch.iter_mut().take(n_m).enumerate() {
        *slot = to_i32(i);
    }
    map_m2m[..n_c].fill(-1);

    row_scratch[..nv].copy_from_slice(&m_rownnz[..nv]);
    for i in (0..nv).rev() {
        let mut adr = idx(dof_madr[i]);
        row_scratch[i] -= 1;
        map_m2m[idx(m_rowadr[i] + row_scratch[i])] = m_idx_scratch[adr];
        adr += 1;

        if dof_simplenum[i] == 0 {
            let mut j = dof_parentid[i];
            while j >= 0 {
                row_scratch[i] -= 1;
                map_m2m[idx(m_rowadr[i] + row_scratch[i])] = m_idx_scratch[adr];
                adr += 1;
                j = dof_parentid[idx(j)];
            }
        }
    }

    if row_scratch[..nv].iter().any(|&r| r != 0) {
        return Err(SparseTopologyError::UnexpectedRemaining);
    }
    if map_m2m[..n_c].iter().any(|&v| v < 0) {
        return Err(SparseTopologyError::UnassignedMapIndex);
    }

    Ok(())
}

/// Accumulate a scaled multi-row sparse matrix block `dst = dst + scl * src`, returning the merged
/// column count (`mju_addToSparseMat`).
///
/// `dst` (`nrow x dst_nnz`) and `src` (`nrow x src_nnz`) are row-major over their shared sorted
/// column index lists `dst_ind[..dst_nnz]` and `src_ind[..src_nnz]`.
#[allow(clippy::too_many_arguments)]
pub fn add_to_sparse_mat(
    dst: &mut [Real],
    src: &[Real],
    n: usize,
    nrow: usize,
    scl: Real,
    dst_nnz: usize,
    src_nnz: usize,
    dst_ind: &mut [i32],
    src_ind: &[i32],
    buf: &mut [Real],
    buf_ind: &mut [i32],
) -> usize {
    if dst_nnz == src_nnz {
        if dst_nnz == 0 {
            return 0;
        }
        if dst_ind[..dst_nnz] == src_ind[..dst_nnz] {
            add_to_scl(&mut dst[..nrow * dst_nnz], &src[..nrow * dst_nnz], scl);
            return dst_nnz;
        }
    }

    let sentinel = to_i32(n) + 1;
    let mut si = 0_usize;
    let mut di = 0_usize;
    let mut nnz = 0_usize;
    let mut sadr = if src_nnz > 0 { src_ind[0] } else { sentinel };
    let mut dadr = if dst_nnz > 0 { dst_ind[0] } else { sentinel };

    while si < src_nnz || di < dst_nnz {
        match sadr.cmp(&dadr) {
            Ordering::Equal => {
                for k in 0..nrow {
                    buf[nrow * nnz + k] = dst[di + k * dst_nnz] + scl * src[si + k * src_nnz];
                }
                buf_ind[nnz] = sadr;
                nnz += 1;
                si += 1;
                di += 1;
                sadr = if si < src_nnz { src_ind[si] } else { sentinel };
                dadr = if di < dst_nnz { dst_ind[di] } else { sentinel };
            }
            Ordering::Greater => {
                for k in 0..nrow {
                    buf[nrow * nnz + k] = dst[di + k * dst_nnz];
                }
                buf_ind[nnz] = dadr;
                nnz += 1;
                di += 1;
                dadr = if di < dst_nnz { dst_ind[di] } else { sentinel };
            }
            Ordering::Less => {
                for k in 0..nrow {
                    buf[nrow * nnz + k] = scl * src[si + k * src_nnz];
                }
                buf_ind[nnz] = sadr;
                nnz += 1;
                si += 1;
                sadr = if si < src_nnz { src_ind[si] } else { sentinel };
            }
        }
    }

    transpose(&mut dst[..nrow * nnz], &buf[..nnz * nrow], nnz, nrow);
    dst_ind[..nnz].copy_from_slice(&buf_ind[..nnz]);
    nnz
}

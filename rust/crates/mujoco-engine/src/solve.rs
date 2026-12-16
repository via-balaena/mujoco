// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Dense, banded, sparse, and kinematic-tree linear & quadratic solvers
//! (`src/engine/engine_util_solve.c` and `src/engine/engine_core_smooth.c` port).

use core::cmp::Ordering;
use core::fmt;

use mujoco_types::{EnableFlags, MJ_MINVAL, MjData, MjModel, Real, WarningType};

use crate::math::{add_to_scl, dot, scl_in_place};
use crate::sparse::{combine_sparse, copy_sparse, dot_sparse};

/// Minimum dimension for 2x4 panel-blocked dense Cholesky (`mjCHOL_PANEL_MIN`).
const MJ_CHOL_PANEL_MIN: usize = 12;

/// Relative convergence tolerance on `||v||^2` for `qcqp*` (`mjQCQP_TOL`).
#[cfg(feature = "single-precision")]
const MJ_QCQP_TOL: Real = 1e-6;
#[cfg(not(feature = "single-precision"))]
const MJ_QCQP_TOL: Real = 1e-10;

/// Error returned by fallible sparse LU or `n`-dimensional QCQP solvers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveError {
    /// Sparse LU encountered a row whose trailing active column was not on the diagonal.
    MissingDiagonal,
    /// Sparse LU encountered non-tree sparsity that would require fill-in.
    FillInRequired,
    /// Sparse LU finished a row pair without consuming all off-diagonal entries.
    IncompleteRow,
    /// Post-factorization remaining cursor did not point at the row diagonal.
    UnexpectedStructure,
    /// `qcqp` was called with dimension `n > 5`.
    DimensionTooLarge(usize),
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MissingDiagonal => f.write_str("missing diagonal element in sparse LU"),
            Self::FillInRequired => f.write_str("sparse LU requires fill-in (non-tree sparsity)"),
            Self::IncompleteRow => f.write_str("incomplete row processing in sparse LU"),
            Self::UnexpectedStructure => f.write_str("unexpected sparse matrix structure in LU"),
            Self::DimensionTooLarge(n) => {
                write!(f, "qcqp dimension {n} exceeds maximum supported size 5")
            }
        }
    }
}

impl std::error::Error for SolveError {}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn mjsize_usize(n: i64) -> usize {
    usize::try_from(n).expect("negative model/data dimension")
}

/// Exact IEEE-754 equivalent to `!(val >= min)` (true when `val < min` or either operand is `NaN`).
#[inline]
fn below_or_nan(val: Real, min: Real) -> bool {
    !matches!(
        val.partial_cmp(&min),
        Some(Ordering::Greater | Ordering::Equal)
    )
}

/// Exact IEEE-754 equivalent to `!(val > threshold)` (true when `val <= threshold` or `NaN`).
#[inline]
fn not_greater(val: Real, threshold: Real) -> bool {
    !matches!(val.partial_cmp(&threshold), Some(Ordering::Greater))
}

// ------------------------------ Dense Cholesky ------------------------------

/// Single-column Cholesky step at column `j`; returns `1` if rank-deficient, `0` if full rank.
#[inline]
fn chol_factor_col(mat: &mut [Real], n: usize, j: usize, mindiag: Real) -> usize {
    let mut tmp = mat[j * n + j];
    if j > 0 {
        let rowj = &mat[j * n..j * n + j];
        tmp -= dot(rowj, rowj);
    }

    // True when `tmp < mindiag` or `tmp` is `NaN`, matching `!(tmp >= mindiag)`.
    let deficient = below_or_nan(tmp, mindiag);
    if deficient {
        tmp = mindiag;
    }

    let diag_val = tmp.sqrt();
    mat[j * n + j] = diag_val;

    if deficient {
        for i in (j + 1)..n {
            mat[i * n + j] = 0.0;
        }
        return 1;
    }

    let inv = 1.0 / diag_val;
    if j > 0 {
        let (top, bottom) = mat.split_at_mut((j + 1) * n);
        let rowj = &top[j * n..j * n + j];
        for i in 0..(n - j - 1) {
            let ri = &mut bottom[i * n..(i + 1) * n];
            let d = dot(&ri[..j], rowj);
            ri[j] = (ri[j] - d) * inv;
        }
    } else {
        for i in 1..n {
            mat[i * n] *= inv;
        }
    }
    0
}

fn chol_factor_small(mat: &mut [Real], n: usize, mindiag: Real) -> usize {
    let mut rank = n;
    for j in 0..n {
        rank -= chol_factor_col(mat, n, j, mindiag);
    }
    rank
}

fn chol_factor_deficient2(mat: &mut [Real], n: usize, j: usize, mindiag: Real) -> usize {
    let mut deficient = chol_factor_col(mat, n, j, mindiag);
    deficient += chol_factor_col(mat, n, j + 1, mindiag);
    deficient
}

#[allow(clippy::too_many_lines)]
fn chol_factor_panel_2x4(mat: &mut [Real], n: usize, mindiag: Real) -> usize {
    let mut rank = n;
    let n2 = n & !1;

    let mut j = 0;
    while j < n2 {
        let j4 = j & !3;
        let rem2 = (j & 2) != 0;

        let (mut t00, mut t10, mut t11): (Real, Real, Real) = (0.0, 0.0, 0.0);
        if j4 > 0 {
            let p0 = &mat[j * n..j * n + j4];
            let p1 = &mat[(j + 1) * n..(j + 1) * n + j4];
            let mut s00 = [p0[0] * p0[0], p0[1] * p0[1], p0[2] * p0[2], p0[3] * p0[3]];
            let mut s10 = [p1[0] * p0[0], p1[1] * p0[1], p1[2] * p0[2], p1[3] * p0[3]];
            let mut s11 = [p1[0] * p1[0], p1[1] * p1[1], p1[2] * p1[2], p1[3] * p1[3]];
            let mut k = 4;
            while k < j4 {
                for lane in 0..4 {
                    let b0 = p0[k + lane];
                    let b1 = p1[k + lane];
                    s00[lane] += b0 * b0;
                    s10[lane] += b1 * b0;
                    s11[lane] += b1 * b1;
                }
                k += 4;
            }
            t00 = (s00[0] + s00[2]) + (s00[1] + s00[3]);
            t10 = (s10[0] + s10[2]) + (s10[1] + s10[3]);
            t11 = (s11[0] + s11[2]) + (s11[1] + s11[3]);
        }

        let (mut p0a, mut p0b, mut p1a, mut p1b): (Real, Real, Real, Real) = (0.0, 0.0, 0.0, 0.0);
        let (diag0, d10) = if rem2 {
            p0a = mat[j * n + j4];
            p0b = mat[j * n + j4 + 1];
            p1a = mat[(j + 1) * n + j4];
            p1b = mat[(j + 1) * n + j4 + 1];
            (
                mat[j * n + j] - (t00 + (p0a * p0a + p0b * p0b)),
                t10 + (p1a * p0a + p1b * p0b),
            )
        } else {
            (mat[j * n + j] - t00, t10)
        };

        if below_or_nan(diag0, mindiag) {
            rank -= chol_factor_deficient2(mat, n, j, mindiag);
            j += 2;
            continue;
        }
        let l00 = diag0.sqrt();
        let inv0 = 1.0 / l00;
        let l10 = (mat[(j + 1) * n + j] - d10) * inv0;
        let tail11 = if rem2 {
            (p1a * p1a + p1b * p1b) + l10 * l10
        } else {
            l10 * l10
        };
        let diag1 = mat[(j + 1) * n + j + 1] - (t11 + tail11);
        if below_or_nan(diag1, mindiag) {
            rank -= chol_factor_deficient2(mat, n, j, mindiag);
            j += 2;
            continue;
        }
        let l11 = diag1.sqrt();
        let inv1 = 1.0 / l11;

        mat[j * n + j] = l00;
        mat[(j + 1) * n + j] = l10;
        mat[(j + 1) * n + j + 1] = l11;

        if j == 0 {
            for i in 2..n {
                let l0 = mat[i * n] * inv0;
                // Add +0.0 to match `mju_dot`'s signed-zero canonicalization (`-0.0 -> +0.0`).
                let l1 = (mat[i * n + 1] - (0.0 + l0 * l10)) * inv1;
                mat[i * n] = l0;
                mat[i * n + 1] = l1;
            }
        } else {
            let (panel_top, trailing) = mat.split_at_mut((j + 2) * n);
            let p0 = &panel_top[j * n..j * n + j];
            let p1 = &panel_top[(j + 1) * n..(j + 1) * n + j];

            let rem_rows = n - (j + 2);
            let mut row_off = 0;

            while row_off + 4 <= rem_rows {
                let mut d0: [Real; 4] = [0.0; 4];
                let mut d1: [Real; 4] = [0.0; 4];

                if j4 > 0 {
                    for r in 0..4 {
                        let row = &trailing[(row_off + r) * n..(row_off + r) * n + j4];
                        let mut s0 = [
                            row[0] * p0[0],
                            row[1] * p0[1],
                            row[2] * p0[2],
                            row[3] * p0[3],
                        ];
                        let mut s1 = [
                            row[0] * p1[0],
                            row[1] * p1[1],
                            row[2] * p1[2],
                            row[3] * p1[3],
                        ];
                        let mut k = 4;
                        while k < j4 {
                            for lane in 0..4 {
                                let a = row[k + lane];
                                s0[lane] += a * p0[k + lane];
                                s1[lane] += a * p1[k + lane];
                            }
                            k += 4;
                        }
                        d0[r] = (s0[0] + s0[2]) + (s0[1] + s0[3]);
                        d1[r] = (s1[0] + s1[2]) + (s1[1] + s1[3]);
                    }
                }

                for r in 0..4 {
                    let row = &mut trailing[(row_off + r) * n..(row_off + r + 1) * n];
                    let (l0, l1) = if rem2 {
                        let x0 = row[j4];
                        let x1 = row[j4 + 1];
                        let t0 = x0 * p0a + x1 * p0b;
                        let l0 = (row[j] - (d0[r] + t0)) * inv0;
                        let t1 = (x0 * p1a + x1 * p1b) + l0 * l10;
                        let l1 = (row[j + 1] - (d1[r] + t1)) * inv1;
                        (l0, l1)
                    } else {
                        let l0 = (row[j] - d0[r]) * inv0;
                        let l1 = (row[j + 1] - (d1[r] + l0 * l10)) * inv1;
                        (l0, l1)
                    };
                    row[j] = l0;
                    row[j + 1] = l1;
                }

                row_off += 4;
            }

            while row_off < rem_rows {
                let row = &mut trailing[row_off * n..(row_off + 1) * n];
                let (mut d0, mut d1): (Real, Real) = (0.0, 0.0);
                if j4 > 0 {
                    let mut s0 = [
                        row[0] * p0[0],
                        row[1] * p0[1],
                        row[2] * p0[2],
                        row[3] * p0[3],
                    ];
                    let mut s1 = [
                        row[0] * p1[0],
                        row[1] * p1[1],
                        row[2] * p1[2],
                        row[3] * p1[3],
                    ];
                    let mut k = 4;
                    while k < j4 {
                        for lane in 0..4 {
                            let a = row[k + lane];
                            s0[lane] += a * p0[k + lane];
                            s1[lane] += a * p1[k + lane];
                        }
                        k += 4;
                    }
                    d0 = (s0[0] + s0[2]) + (s0[1] + s0[3]);
                    d1 = (s1[0] + s1[2]) + (s1[1] + s1[3]);
                }

                let (l0, l1) = if rem2 {
                    let x0 = row[j4];
                    let x1 = row[j4 + 1];
                    let l0 = (row[j] - (d0 + (x0 * p0a + x1 * p0b))) * inv0;
                    let l1 = (row[j + 1] - (d1 + ((x0 * p1a + x1 * p1b) + l0 * l10))) * inv1;
                    (l0, l1)
                } else {
                    let l0 = (row[j] - d0) * inv0;
                    let l1 = (row[j + 1] - (d1 + l0 * l10)) * inv1;
                    (l0, l1)
                };
                row[j] = l0;
                row[j + 1] = l1;
                row_off += 1;
            }
        }

        j += 2;
    }

    if (n & 1) != 0 {
        let last = n - 1;
        let row = &mat[last * n..last * n + last];
        let mut tmp = mat[last * n + last] - dot(row, row);
        if below_or_nan(tmp, mindiag) {
            tmp = mindiag;
            rank -= 1;
        }
        mat[last * n + last] = tmp.sqrt();
    }

    rank
}

/// In-place dense Cholesky factorization `mat = L * L^T`, returning matrix rank (`mju_cholFactor`).
///
/// Diagonal entries `< mindiag` (or `NaN`) are clamped to `mindiag` with their subdiagonal column
/// zeroed, and decrement the returned rank.
pub fn chol_factor(mat: &mut [Real], n: usize, mindiag: Real) -> usize {
    if n >= MJ_CHOL_PANEL_MIN {
        chol_factor_panel_2x4(mat, n, mindiag)
    } else {
        chol_factor_small(mat, n, mindiag)
    }
}

/// Solve `(L * L^T) * res = res` in place given dense Cholesky factor `mat` (`mju_cholSolve`).
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
pub fn chol_solve_in_place(res: &mut [Real], mat: &[Real], n: usize) {
    if n == 0 {
        return;
    }

    let n4 = n & !3;
    let rem = n - n4;
    let mut last_inv: [Real; 4] = [1.0; 4];

    // Forward substitution: L * res = vec (4-row blocked).
    let mut i = 0;
    while i < n4 {
        let r0 = &mat[i * n..(i + 1) * n];
        let r1 = &mat[(i + 1) * n..(i + 2) * n];
        let r2 = &mat[(i + 2) * n..(i + 3) * n];
        let r3 = &mat[(i + 3) * n..(i + 4) * n];

        let inv_d = [
            1.0 / r0[i],
            1.0 / r1[i + 1],
            1.0 / r2[i + 2],
            1.0 / r3[i + 3],
        ];
        last_inv = inv_d;

        let mut b = [res[i], res[i + 1], res[i + 2], res[i + 3]];
        if i > 0 {
            let mut s0: [Real; 4] = [0.0; 4];
            let mut s1: [Real; 4] = [0.0; 4];
            let mut s2: [Real; 4] = [0.0; 4];
            let mut s3: [Real; 4] = [0.0; 4];
            let mut k = 0;
            while k < i {
                for lane in 0..4 {
                    let v = res[k + lane];
                    s0[lane] += r0[k + lane] * v;
                    s1[lane] += r1[k + lane] * v;
                    s2[lane] += r2[k + lane] * v;
                    s3[lane] += r3[k + lane] * v;
                }
                k += 4;
            }
            b[0] -= (s0[0] + s0[2]) + (s0[1] + s0[3]);
            b[1] -= (s1[0] + s1[2]) + (s1[1] + s1[3]);
            b[2] -= (s2[0] + s2[2]) + (s2[1] + s2[3]);
            b[3] -= (s3[0] + s3[2]) + (s3[1] + s3[3]);
        }

        let x0 = b[0] * inv_d[0];
        let x1 = (b[1] - r1[i] * x0) * inv_d[1];
        let x2 = (b[2] - r2[i] * x0 - r2[i + 1] * x1) * inv_d[2];
        let x3 = (b[3] - r3[i] * x0 - r3[i + 1] * x1 - r3[i + 2] * x2) * inv_d[3];
        res[i] = x0;
        res[i + 1] = x1;
        res[i + 2] = x2;
        res[i + 3] = x3;

        i += 4;
    }

    // Forward tail (1..3 rows).
    let mut inv_tail: [Real; 4] = [0.0; 4];
    if rem > 0 {
        let r0 = &mat[n4 * n..(n4 + 1) * n];
        let r1 = if rem > 1 {
            Some(&mat[(n4 + 1) * n..(n4 + 2) * n])
        } else {
            None
        };
        let r2 = if rem > 2 {
            Some(&mat[(n4 + 2) * n..(n4 + 3) * n])
        } else {
            None
        };

        inv_tail[0] = 1.0 / r0[n4];
        inv_tail[1] = r1.map_or(1.0, |r| 1.0 / r[n4 + 1]);
        inv_tail[2] = r2.map_or(1.0, |r| 1.0 / r[n4 + 2]);
        inv_tail[3] = 1.0;

        let mut b0 = res[n4];
        let mut b1 = if rem > 1 { res[n4 + 1] } else { 0.0 };
        let mut b2 = if rem > 2 { res[n4 + 2] } else { 0.0 };

        if n4 > 0 {
            let mut s0: [Real; 4] = [0.0; 4];
            let mut s1: [Real; 4] = [0.0; 4];
            let mut s2: [Real; 4] = [0.0; 4];
            let mut k = 0;
            while k < n4 {
                for lane in 0..4 {
                    let v = res[k + lane];
                    s0[lane] += r0[k + lane] * v;
                    if let Some(r1) = r1 {
                        s1[lane] += r1[k + lane] * v;
                    }
                    if let Some(r2) = r2 {
                        s2[lane] += r2[k + lane] * v;
                    }
                }
                k += 4;
            }
            b0 -= (s0[0] + s0[2]) + (s0[1] + s0[3]);
            if rem > 1 {
                b1 -= (s1[0] + s1[2]) + (s1[1] + s1[3]);
            }
            if rem > 2 {
                b2 -= (s2[0] + s2[2]) + (s2[1] + s2[3]);
            }
        }

        let x0 = b0 * inv_tail[0];
        res[n4] = x0;
        if let Some(r1) = r1 {
            let x1 = (b1 - r1[n4] * x0) * inv_tail[1];
            res[n4 + 1] = x1;
            if let Some(r2) = r2 {
                res[n4 + 2] = (b2 - r2[n4] * x0 - r2[n4 + 1] * x1) * inv_tail[2];
            }
        }
    }

    // Backward tail (1..3 rows).
    if rem > 0 {
        let r0 = &mat[n4 * n..(n4 + 1) * n];
        let r1 = if rem > 1 {
            Some(&mat[(n4 + 1) * n..(n4 + 2) * n])
        } else {
            None
        };
        let r2 = if rem > 2 {
            Some(&mat[(n4 + 2) * n..(n4 + 3) * n])
        } else {
            None
        };

        let mut x2: Real = 0.0;
        let mut x1: Real = 0.0;
        if rem > 2 {
            x2 = res[n4 + 2] * inv_tail[2];
            res[n4 + 2] = x2;
        }
        if rem > 1 {
            let sub2 = r2.map_or(0.0, |r| r[n4 + 1] * x2);
            x1 = (res[n4 + 1] - sub2) * inv_tail[1];
            res[n4 + 1] = x1;
        }
        let sub20 = r2.map_or(0.0, |r| r[n4] * x2);
        let sub10 = r1.map_or(0.0, |r| r[n4] * x1);
        let x0 = (res[n4] - sub20 - sub10) * inv_tail[0];
        res[n4] = x0;

        if n4 > 0 && (x0 != 0.0 || x1 != 0.0 || x2 != 0.0) {
            for k in 0..n4 {
                let mut val = res[k];
                if let Some(r2) = r2 {
                    val -= r2[k] * x2;
                }
                if let Some(r1) = r1 {
                    val -= r1[k] * x1;
                }
                val -= r0[k] * x0;
                res[k] = val;
            }
        }
    }

    // Backward 4-row blocks.
    let mut cur_inv = last_inv;
    let mut block_end = n4;
    while block_end >= 4 {
        let i = block_end - 4;
        let r0 = &mat[i * n..(i + 1) * n];
        let r1 = &mat[(i + 1) * n..(i + 2) * n];
        let r2 = &mat[(i + 2) * n..(i + 3) * n];
        let r3 = &mat[(i + 3) * n..(i + 4) * n];

        let x3 = res[i + 3] * cur_inv[3];
        let x2 = (res[i + 2] - r3[i + 2] * x3) * cur_inv[2];
        let x1 = (res[i + 1] - r3[i + 1] * x3 - r2[i + 1] * x2) * cur_inv[1];
        let x0 = (res[i] - r3[i] * x3 - r2[i] * x2 - r1[i] * x1) * cur_inv[0];
        res[i] = x0;
        res[i + 1] = x1;
        res[i + 2] = x2;
        res[i + 3] = x3;

        if i > 0 {
            let p = i - 4;
            cur_inv = [
                1.0 / mat[p * n + p],
                1.0 / mat[(p + 1) * n + p + 1],
                1.0 / mat[(p + 2) * n + p + 2],
                1.0 / mat[(p + 3) * n + p + 3],
            ];

            if x0 != 0.0 || x1 != 0.0 || x2 != 0.0 || x3 != 0.0 {
                for k in 0..i {
                    let t32 = r3[k] * x3 + r2[k] * x2;
                    let t10 = r1[k] * x1 + r0[k] * x0;
                    res[k] -= t32 + t10;
                }
            }
        }

        block_end -= 4;
    }
}

/// Solve `(L * L^T) * res = vec` given dense Cholesky factor `mat` (`mju_cholSolve`).
pub fn chol_solve(res: &mut [Real], mat: &[Real], vec: &[Real], n: usize) {
    if n == 0 {
        return;
    }
    res[..n].copy_from_slice(&vec[..n]);
    chol_solve_in_place(res, mat, n);
}

/// Dense Cholesky rank-one update/downdate `L * L^T +/- x * x^T`, returning updated rank (`mju_cholUpdate`).
pub fn chol_update(mat: &mut [Real], x: &mut [Real], n: usize, flg_plus: bool) -> usize {
    let mut rank = n;
    let mut k = 0;

    while k < n {
        let xk = x[k];
        if xk == 0.0 {
            k += 1;
            continue;
        }

        let lkk = mat[k * (n + 1)];
        let mut tmp = lkk * lkk + if flg_plus { xk * xk } else { -xk * xk };
        if below_or_nan(tmp, MJ_MINVAL) {
            tmp = MJ_MINVAL;
            rank -= 1;
        }
        let r = tmp.sqrt();
        let c0 = r / lkk;
        let cinv0 = 1.0 / c0;
        let s0 = xk / lkk;
        let ss0 = if flg_plus { s0 } else { -s0 };

        mat[k * (n + 1)] = r;

        if k + 1 >= n {
            break;
        }

        let mut xk1 = x[k + 1];
        let mk1 = (mat[(k + 1) * n + k] + ss0 * xk1) * cinv0;
        mat[(k + 1) * n + k] = mk1;
        xk1 = c0 * xk1 - s0 * mk1;
        x[k + 1] = xk1;

        if xk1 == 0.0 {
            for i in (k + 2)..n {
                let xi = x[i];
                let m0 = (mat[i * n + k] + ss0 * xi) * cinv0;
                mat[i * n + k] = m0;
                x[i] = c0 * xi - s0 * m0;
            }
            k += 2;
            continue;
        }

        let lkk1 = mat[(k + 1) * n + k + 1];
        let mut tmp1 = lkk1 * lkk1 + if flg_plus { xk1 * xk1 } else { -xk1 * xk1 };
        if below_or_nan(tmp1, MJ_MINVAL) {
            tmp1 = MJ_MINVAL;
            rank -= 1;
        }
        let r1 = tmp1.sqrt();
        let c1 = r1 / lkk1;
        let cinv1 = 1.0 / c1;
        let s1 = xk1 / lkk1;
        let ss1 = if flg_plus { s1 } else { -s1 };

        mat[(k + 1) * n + k + 1] = r1;

        for i in (k + 2)..n {
            let mut xi = x[i];
            let m0 = (mat[i * n + k] + ss0 * xi) * cinv0;
            mat[i * n + k] = m0;
            xi = c0 * xi - s0 * m0;
            let m1 = (mat[i * n + k + 1] + ss1 * xi) * cinv1;
            mat[i * n + k + 1] = m1;
            x[i] = c1 * xi - s1 * m1;
        }

        k += 2;
    }

    rank
}

// ------------------------------ Banded Cholesky ------------------------------

/// Address of diagonal element `(i, i)` in MuJoCo's band-dense representation (`mju_bandDiag`).
#[inline]
#[must_use]
pub const fn band_diag(i: usize, ntotal: usize, nband: usize, ndense: usize) -> usize {
    let nsparse = ntotal - ndense;
    if i < nsparse {
        i * nband + nband - 1
    } else {
        nsparse * nband + (i - nsparse) * ntotal + i
    }
}

/// Band-dense Cholesky factorization (`mju_cholFactorBand`).
///
/// Adds `diagadd + diagmul * mat_ii` to each diagonal entry before factorization and returns the
/// minimum factorized diagonal value, or `0.0` if rank-deficient (`< MJ_MINVAL`).
#[allow(clippy::similar_names)]
pub fn chol_factor_band(
    mat: &mut [Real],
    ntotal: usize,
    nband: usize,
    ndense: usize,
    diagadd: Real,
    diagmul: Real,
) -> Real {
    let nsparse = ntotal - ndense;
    let mut mindiag: Real = -1.0;

    for j in 0..nsparse {
        let width_jj = j.min(nband - 1);
        let height = (nsparse - j - 1).min(nband - 1);
        let adr_jj = (j + 1) * nband - 1;

        let left_jj = match width_jj {
            0 => 0.0,
            1 => mat[adr_jj - 1] * mat[adr_jj - 1],
            w => dot(&mat[adr_jj - w..adr_jj], &mat[adr_jj - w..adr_jj]),
        };
        let mut ljj = diagadd + diagmul * mat[adr_jj] + mat[adr_jj] - left_jj;
        if below_or_nan(ljj, MJ_MINVAL) {
            return 0.0;
        }
        ljj = ljj.sqrt();
        let scale = 1.0 / ljj;
        if ljj < mindiag || mindiag < 0.0 {
            mindiag = ljj;
        }

        let mut adr_ij = adr_jj + nband - 1;
        for i in (j + 1)..=(j + height) {
            let width_ij = j.min(nband - 1 - (i - j));
            let left_ij = match width_ij {
                0 => 0.0,
                1 => mat[adr_jj - 1] * mat[adr_ij - 1],
                w => dot(&mat[adr_jj - w..adr_jj], &mat[adr_ij - w..adr_ij]),
            };
            mat[adr_ij] = scale * (mat[adr_ij] - left_ij);
            adr_ij += nband - 1;
        }

        adr_ij = nsparse * nband + j;
        for _ in nsparse..ntotal {
            let left_ij = match width_jj {
                0 => 0.0,
                1 => mat[adr_jj - 1] * mat[adr_ij - 1],
                w => dot(&mat[adr_jj - w..adr_jj], &mat[adr_ij - w..adr_ij]),
            };
            mat[adr_ij] = scale * (mat[adr_ij] - left_ij);
            adr_ij += ntotal;
        }

        mat[adr_jj] = ljj;
    }

    for j in nsparse..ntotal {
        let adr_jj = nsparse * nband + (j - nsparse) * ntotal + j;
        let prefix = dot(&mat[adr_jj - j..adr_jj], &mat[adr_jj - j..adr_jj]);
        let mut ljj = diagadd + diagmul * mat[adr_jj] + mat[adr_jj] - prefix;
        if below_or_nan(ljj, MJ_MINVAL) {
            return 0.0;
        }
        ljj = ljj.sqrt();
        let scale = 1.0 / ljj;
        if ljj < mindiag || mindiag < 0.0 {
            mindiag = ljj;
        }

        let mut adr_ij = adr_jj + ntotal;
        for _ in (j + 1)..ntotal {
            let d = dot(&mat[adr_jj - j..adr_jj], &mat[adr_ij - j..adr_ij]);
            mat[adr_ij] = scale * (mat[adr_ij] - d);
            adr_ij += ntotal;
        }

        mat[adr_jj] = ljj;
    }

    mindiag
}

/// Solve `(L * L^T) * res = res` in place with a band-dense Cholesky factor (`mju_cholSolveBand`).
pub fn chol_solve_band_in_place(
    res: &mut [Real],
    mat: &[Real],
    ntotal: usize,
    nband: usize,
    ndense: usize,
) {
    let nsparse = ntotal - ndense;

    // Forward substitution: sparse part.
    for i in 0..nsparse {
        let adr_ii = (i + 1) * nband - 1;
        let width = i.min(nband - 1);
        if width > 1 {
            res[i] -= dot(&mat[adr_ii - width..adr_ii], &res[i - width..i]);
        } else if width == 1 {
            res[i] -= mat[adr_ii - 1] * res[i - 1];
        }
        res[i] /= mat[adr_ii];
    }

    // Forward substitution: dense part.
    for i in nsparse..ntotal {
        let row_i = nsparse * nband + (i - nsparse) * ntotal;
        if i > 0 {
            res[i] -= dot(&mat[row_i..row_i + i], &res[..i]);
        }
        res[i] /= mat[row_i + i];
    }

    // Backward substitution: dense part.
    for i in (nsparse..ntotal).rev() {
        let row_i = nsparse * nband + (i - nsparse) * ntotal;
        res[i] /= mat[row_i + i];
        let xi = res[i];
        if i > 0 && xi != 0.0 {
            add_to_scl(&mut res[..i], &mat[row_i..row_i + i], -xi);
        }
    }

    // Backward substitution: sparse part.
    for i in (0..nsparse).rev() {
        let adr_ii = (i + 1) * nband - 1;
        let width = i.min(nband - 1);
        res[i] /= mat[adr_ii];
        let xi = res[i];
        if width > 1 && xi != 0.0 {
            add_to_scl(&mut res[i - width..i], &mat[adr_ii - width..adr_ii], -xi);
        } else if width == 1 {
            res[i - 1] -= mat[adr_ii - 1] * xi;
        }
    }
}

/// Solve `(L * L^T) * res = vec` with a band-dense Cholesky factor (`mju_cholSolveBand`).
pub fn chol_solve_band(
    res: &mut [Real],
    mat: &[Real],
    vec: &[Real],
    ntotal: usize,
    nband: usize,
    ndense: usize,
) {
    res[..ntotal].copy_from_slice(&vec[..ntotal]);
    chol_solve_band_in_place(res, mat, ntotal, nband, ndense);
}

/// Convert band-dense matrix `mat` to full `ntotal x ntotal` dense matrix `res` (`mju_band2Dense`).
pub fn band2dense(
    res: &mut [Real],
    mat: &[Real],
    ntotal: usize,
    nband: usize,
    ndense: usize,
    flg_sym: bool,
) {
    let nsparse = ntotal - ndense;
    res[..ntotal * ntotal].fill(0.0);

    for i in 0..nsparse {
        let width = i.min(nband - 1);
        let dst = i * ntotal + i - width;
        let src = (i + 1) * nband - (width + 1);
        res[dst..=(dst + width)].copy_from_slice(&mat[src..=(src + width)]);
    }

    for i in nsparse..ntotal {
        let dst = i * ntotal;
        let src = nsparse * nband + (i - nsparse) * ntotal;
        res[dst..=(dst + i)].copy_from_slice(&mat[src..=(src + i)]);
    }

    if flg_sym {
        for i in 0..ntotal {
            for j in (i + 1)..ntotal {
                res[i * ntotal + j] = res[j * ntotal + i];
            }
        }
    }
}

/// Convert `ntotal x ntotal` dense matrix `mat` to band-dense representation `res` (`mju_dense2Band`).
pub fn dense2band(res: &mut [Real], mat: &[Real], ntotal: usize, nband: usize, ndense: usize) {
    let nsparse = ntotal - ndense;

    for i in 0..nsparse {
        let width = i.min(nband - 1);
        let dst = (i + 1) * nband - (width + 1);
        let src = i * ntotal + i - width;
        res[dst..=(dst + width)].copy_from_slice(&mat[src..=(src + width)]);
    }

    for i in nsparse..ntotal {
        let dst = nsparse * nband + (i - nsparse) * ntotal;
        let src = i * ntotal;
        res[dst..=(dst + i)].copy_from_slice(&mat[src..=(src + i)]);
    }
}

/// Multiply band-dense matrix `mat` by `nvec` column vectors packed in `vec` (`mju_bandMulMatVec`).
#[allow(clippy::too_many_arguments)]
pub fn band_mul_mat_vec(
    res: &mut [Real],
    mat: &[Real],
    vec: &[Real],
    ntotal: usize,
    nband: usize,
    ndense: usize,
    nvec: usize,
    flg_sym: bool,
) {
    let nsparse = ntotal - ndense;

    for j in 0..nvec {
        let vec_j = &vec[ntotal * j..ntotal * (j + 1)];
        let res_j = &mut res[ntotal * j..ntotal * (j + 1)];

        let mut row_end = nband;
        for i in 0..nsparse {
            let width = (i + 1).min(nband);
            let adr = row_end - width;
            let offset = i + 1 - width;
            res_j[i] = dot(&mat[adr..adr + width], &vec_j[offset..offset + width]);
            if flg_sym && width > 1 {
                add_to_scl(
                    &mut res_j[offset..offset + width - 1],
                    &mat[adr..adr + width - 1],
                    vec_j[i],
                );
            }
            row_end += nband;
        }

        let mut adr = nsparse * nband;
        for i in nsparse..ntotal {
            res_j[i] = dot(&mat[adr..=(adr + i)], &vec_j[..=i]);
            if flg_sym && i > 0 {
                add_to_scl(&mut res_j[..i], &mat[adr..adr + i], vec_j[i]);
            }
            adr += ntotal;
        }
    }
}

// ------------------------------ Dense LU ------------------------------

/// Dense LU factorization with partial pivoting (`mju_factorLU`).
///
/// Factorizes `n x n` row-major matrix `a` in place into unit-lower `L` and upper `U`, writing row
/// swap indices into `pivot[..n]`. Returns `true` if non-singular, or `false` if any pivot `< MJ_MINVAL`.
pub fn factor_lu(a: &mut [Real], n: usize, pivot: &mut [usize]) -> bool {
    for k in 0..n {
        pivot[k] = k;

        let mut maxval = a[k * n + k].abs();
        let mut maxrow = k;
        for i in (k + 1)..n {
            let val = a[i * n + k].abs();
            if val > maxval {
                maxval = val;
                maxrow = i;
            }
        }

        if maxval < MJ_MINVAL {
            return false;
        }

        if maxrow != k {
            pivot[k] = maxrow;
            for j in 0..n {
                a.swap(k * n + j, maxrow * n + j);
            }
        }

        let diaginv = 1.0 / a[k * n + k];
        for i in (k + 1)..n {
            a[i * n + k] *= diaginv;
            let aik = a[i * n + k];
            for j in (k + 1)..n {
                a[i * n + j] -= aik * a[k * n + j];
            }
        }
    }
    true
}

/// Solve `A * x = b` given `LU` and `pivot` produced by [`factor_lu`] (`mju_solveLU`).
pub fn solve_lu(x: &mut [Real], lu: &[Real], b: &[Real], pivot: &[usize], n: usize) {
    x[..n].copy_from_slice(&b[..n]);

    for i in 0..n {
        if pivot[i] != i {
            x.swap(i, pivot[i]);
        }
        for j in 0..i {
            let xj = x[j];
            x[i] -= lu[i * n + j] * xj;
        }
    }

    for i in (0..n).rev() {
        for j in (i + 1)..n {
            let xj = x[j];
            x[i] -= lu[i * n + j] * xj;
        }
        x[i] /= lu[i * n + i];
    }
}

#[inline]
fn factor_lu6_step(a: &mut [Real; 36], pivot: &mut [usize; 6], k: usize) -> bool {
    pivot[k] = k;
    let mut maxval = a[k * 6 + k].abs();
    let mut maxrow = k;
    for i in (k + 1)..6 {
        let val = a[i * 6 + k].abs();
        if val > maxval {
            maxval = val;
            maxrow = i;
        }
    }
    if maxval < MJ_MINVAL {
        return false;
    }
    if maxrow != k {
        pivot[k] = maxrow;
        for j in 0..6 {
            a.swap(k * 6 + j, maxrow * 6 + j);
        }
    }
    let diaginv = 1.0 / a[k * 6 + k];
    for i in (k + 1)..6 {
        a[i * 6 + k] *= diaginv;
        let aik = a[i * 6 + k];
        for j in (k + 1)..6 {
            a[i * 6 + j] -= aik * a[k * 6 + j];
        }
    }
    true
}

/// Unrolled `6x6` dense LU factorization with partial pivoting (`mju_factorLU6`).
pub fn factor_lu6(a: &mut [Real; 36], pivot: &mut [usize; 6]) -> bool {
    if !factor_lu6_step(a, pivot, 0)
        || !factor_lu6_step(a, pivot, 1)
        || !factor_lu6_step(a, pivot, 2)
        || !factor_lu6_step(a, pivot, 3)
        || !factor_lu6_step(a, pivot, 4)
    {
        return false;
    }
    pivot[5] = 5;
    a[35].abs() >= MJ_MINVAL
}

/// Solve `6x6` linear system `A * x = b` given [`factor_lu6`] output (`mju_solveLU6`).
#[must_use]
pub fn solve_lu6(lu: &[Real; 36], b: &[Real; 6], pivot: &[usize; 6]) -> [Real; 6] {
    let mut t = *b;
    for (i, &p) in pivot.iter().enumerate().take(5) {
        if p != i {
            t.swap(i, p);
        }
    }

    let y0 = t[0];
    let y1 = t[1] - lu[6] * y0;
    let y2 = t[2] - lu[12] * y0 - lu[13] * y1;
    let y3 = t[3] - lu[18] * y0 - lu[19] * y1 - lu[20] * y2;
    let y4 = t[4] - lu[24] * y0 - lu[25] * y1 - lu[26] * y2 - lu[27] * y3;
    let y5 = t[5] - lu[30] * y0 - lu[31] * y1 - lu[32] * y2 - lu[33] * y3 - lu[34] * y4;

    let x5 = y5 / lu[35];
    let x4 = (y4 - lu[29] * x5) / lu[28];
    let x3 = (y3 - lu[22] * x4 - lu[23] * x5) / lu[21];
    let x2 = (y2 - lu[15] * x3 - lu[16] * x4 - lu[17] * x5) / lu[14];
    let x1 = (y1 - lu[8] * x2 - lu[9] * x3 - lu[10] * x4 - lu[11] * x5) / lu[7];
    let x0 = (y0 - lu[1] * x1 - lu[2] * x2 - lu[3] * x3 - lu[4] * x4 - lu[5] * x5) / lu[0];

    [x0, x1, x2, x3, x4, x5]
}

// ------------------------------ Sparse reverse-order Cholesky ------------------------------

/// Sparse reverse-order Cholesky factorization `mat = L^T * L` on lower-triangular CSR with
/// preallocated row fill-in (`mju_cholFactorSparse`). Returns matrix rank.
///
/// # Panics
/// Panics if a merged row non-zero count exceeds `i32::MAX`.
pub fn chol_factor_sparse(
    mat: &mut [Real],
    n: usize,
    mindiag: Real,
    rownnz: &mut [i32],
    rowadr: &[i32],
    colind: &mut [i32],
) -> usize {
    let mut rank = n;

    for r in (0..n).rev() {
        let nnz = idx(rownnz[r]);
        let adr = idx(rowadr[r]);

        let mut tmp = mat[adr + nnz - 1];
        let deficient = below_or_nan(tmp, mindiag);
        if deficient {
            tmp = mindiag;
            rank -= 1;
        }
        let diag_val = tmp.sqrt();
        mat[adr + nnz - 1] = diag_val;

        if deficient {
            mat[adr..adr + nnz - 1].fill(0.0);
        } else {
            let inv = 1.0 / diag_val;
            scl_in_place(&mut mat[adr..adr + nnz - 1], inv);
        }

        // Update rows `c < r` where `mat(r, c)` is present in row `r`'s pattern.
        for i in 0..(nnz - 1) {
            let c = idx(colind[adr + i]);
            let adr_c = idx(rowadr[c]);
            let nnz_c = idx(rownnz[c]);
            debug_assert!(adr_c + i < adr);

            let (head_mat, tail_mat) = mat.split_at_mut(adr);
            let (head_col, tail_col) = colind.split_at_mut(adr);
            let coeff = -tail_mat[i];
            let new_nnz_c = combine_sparse(
                &mut head_mat[adr_c..adr],
                &tail_mat[..=i],
                1.0,
                coeff,
                nnz_c,
                i + 1,
                &mut head_col[adr_c..adr],
                &tail_col[..=i],
            );
            rownnz[c] = i32::try_from(new_nnz_c).expect("sparse row nnz exceeds i32::MAX");
        }
    }

    rank
}

/// Solve `(L^T * L) * res = res` in place given reverse-order sparse Cholesky factor (`mju_cholSolveSparse`).
#[allow(clippy::too_many_lines)]
pub fn chol_solve_sparse_in_place(
    res: &mut [Real],
    mat: &[Real],
    n: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
) {
    // Backward substitution: res <- L^-T * res
    let mut i = n;
    while i > 0 {
        let cur = i - 1;
        let adr = idx(rowadr[cur]);
        let nnz = idx(rownnz[cur]);

        if cur > 0
            && nnz >= 2
            && idx(rownnz[cur - 1]) + 1 == nnz
            && idx(colind[adr + nnz - 2]) == cur - 1
        {
            let row0 = &mat[adr..adr + nnz];
            let row1 = &mat[idx(rowadr[cur - 1])..idx(rowadr[cur - 1]) + nnz - 1];
            let ci = &colind[adr..adr + nnz];

            if cur > 1
                && nnz >= 3
                && idx(rownnz[cur - 2]) + 2 == nnz
                && idx(colind[adr + nnz - 3]) == cur - 2
            {
                let nob = nnz - 3;
                let row2 = &mat[idx(rowadr[cur - 2])..idx(rowadr[cur - 2]) + nnz - 2];

                let x0 = res[cur] / row0[nob + 2];
                res[cur] = x0;
                let x1 = (res[cur - 1] - row0[nob + 1] * x0) / row1[nob + 1];
                res[cur - 1] = x1;
                let x2 = (res[cur - 2] - row0[nob] * x0 - row1[nob] * x1) / row2[nob];
                res[cur - 2] = x2;

                if x0 != 0.0 || x1 != 0.0 || x2 != 0.0 {
                    for j in 0..nob {
                        let c = idx(ci[j]);
                        res[c] = res[c] - row0[j] * x0 - row1[j] * x1 - row2[j] * x2;
                    }
                }
                i -= 3;
                continue;
            }

            let nob = nnz - 2;
            let x0 = res[cur] / row0[nob + 1];
            res[cur] = x0;
            let x1 = (res[cur - 1] - row0[nob] * x0) / row1[nob];
            res[cur - 1] = x1;

            if x0 != 0.0 || x1 != 0.0 {
                for j in 0..nob {
                    let c = idx(ci[j]);
                    res[c] = res[c] - row0[j] * x0 - row1[j] * x1;
                }
            }
            i -= 2;
            continue;
        }

        if res[cur] != 0.0 {
            let tmp = res[cur] / mat[adr + nnz - 1];
            res[cur] = tmp;
            let row = &mat[adr..adr + nnz - 1];
            let ci = &colind[adr..adr + nnz - 1];
            for j in 0..(nnz - 1) {
                res[idx(ci[j])] -= row[j] * tmp;
            }
        }
        i -= 1;
    }

    // Forward substitution: res <- L^-1 * res
    let mut r = 0;
    while r < n {
        let adr = idx(rowadr[r]);
        let nnz = idx(rownnz[r]);

        if r + 1 < n
            && idx(rownnz[r + 1]) == nnz + 1
            && nnz >= 1
            && idx(colind[idx(rowadr[r + 1]) + nnz - 1]) == r
        {
            let nob = nnz - 1;
            let row0 = &mat[adr..adr + nnz];
            let row1 = &mat[idx(rowadr[r + 1])..=(idx(rowadr[r + 1]) + nnz)];
            let ci = &colind[adr..adr + nob];

            if r + 2 < n
                && idx(rownnz[r + 2]) == nnz + 2
                && idx(colind[idx(rowadr[r + 2]) + nnz - 1]) == r
            {
                let row2 = &mat[idx(rowadr[r + 2])..idx(rowadr[r + 2]) + nnz + 2];
                let mut s0: Real = 0.0;
                let mut s1: Real = 0.0;
                let mut s2: Real = 0.0;
                for j in 0..nob {
                    let y = res[idx(ci[j])];
                    s0 += row0[j] * y;
                    s1 += row1[j] * y;
                    s2 += row2[j] * y;
                }
                res[r] = (res[r] - s0) / row0[nob];
                res[r + 1] = (res[r + 1] - s1 - row1[nob] * res[r]) / row1[nob + 1];
                res[r + 2] = (res[r + 2] - s2 - row2[nob] * res[r] - row2[nob + 1] * res[r + 1])
                    / row2[nob + 2];
                r += 3;
                continue;
            }

            let mut s0: Real = 0.0;
            let mut s1: Real = 0.0;
            for j in 0..nob {
                let y = res[idx(ci[j])];
                s0 += row0[j] * y;
                s1 += row1[j] * y;
            }
            res[r] = (res[r] - s0) / row0[nob];
            res[r + 1] = (res[r + 1] - s1 - row1[nob] * res[r]) / row1[nob + 1];
            r += 2;
            continue;
        }

        if nnz > 1 {
            let dot_val = dot_sparse(&mat[adr..], res, nnz - 1, &colind[adr..]);
            res[r] -= dot_val;
        }
        res[r] /= mat[adr + nnz - 1];
        r += 1;
    }
}

/// Solve `(L^T * L) * res = vec` given reverse-order sparse Cholesky factor (`mju_cholSolveSparse`).
pub fn chol_solve_sparse(
    res: &mut [Real],
    mat: &[Real],
    vec: &[Real],
    n: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
) {
    res[..n].copy_from_slice(&vec[..n]);
    chol_solve_sparse_in_place(res, mat, n, rownnz, rowadr, colind);
}

/// Sparse reverse-order Cholesky rank-one update/downdate `L^T * L +/- x * x^T` (`mju_cholUpdateSparse`).
///
/// `x` (`x_ind[..x_nnz]` sorted ascending) must not introduce fill outside `mat`'s existing pattern;
/// `scratch` must have length at least `n`. Returns updated rank.
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
pub fn chol_update_sparse(
    mat: &mut [Real],
    x: &[Real],
    n: usize,
    flg_plus: bool,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    x_nnz: usize,
    x_ind: &[i32],
    scratch: &mut [Real],
) -> usize {
    if x_nnz == 0 {
        return n;
    }

    let start = idx(x_ind[x_nnz - 1]);
    let mut min_row = idx(x_ind[0]);

    let dense = &mut scratch[..n];
    dense[min_row..=start].fill(0.0);
    for k in 0..x_nnz {
        dense[idx(x_ind[k])] = x[k];
    }

    let mut rank = n;
    let mut row = start;
    loop {
        let x_row = dense[row];
        if x_row != 0.0 {
            let nnz = idx(rownnz[row]) - 1;
            let adr = idx(rowadr[row]);

            let diag = mat[adr + nnz];
            let mut tmp = diag * diag
                + if flg_plus {
                    x_row * x_row
                } else {
                    -x_row * x_row
                };
            if below_or_nan(tmp, MJ_MINVAL) {
                tmp = MJ_MINVAL;
                rank -= 1;
            }
            let r = tmp.sqrt();
            mat[adr + nnz] = r;

            if nnz > 0 {
                let c = diag / r;
                let s = -x_row / r;
                let s_signed = if flg_plus { -s } else { s };

                let ci = &colind[adr..adr + nnz];
                let col0 = idx(ci[0]);
                if col0 < min_row {
                    dense[col0..min_row].fill(0.0);
                    min_row = col0;
                }

                let mrow = &mut mat[adr..adr + nnz];
                if nnz == idx(ci[nnz - 1]) - col0 + 1 {
                    let dptr = &mut dense[col0..col0 + nnz];
                    for i in 0..nnz {
                        let dense_j = dptr[i];
                        let mat_val = mrow[i];
                        mrow[i] = c * mat_val + s_signed * dense_j;
                        dptr[i] = s * mat_val + c * dense_j;
                    }
                } else {
                    for i in 0..nnz {
                        let j = idx(ci[i]);
                        let dense_j = dense[j];
                        let mat_val = mrow[i];
                        mrow[i] = c * mat_val + s_signed * dense_j;
                        dense[j] = s * mat_val + c * dense_j;
                    }
                }
            }
        }

        if row <= min_row {
            break;
        }
        row -= 1;
    }

    rank
}

// ------------------------------ Tree-sparse LDL (mj_factorI / mj_solveLD) ------------------------------

#[inline]
fn factor_i_update_short(
    mat: &mut [Real],
    rowadr: &[i32],
    colind: &[i32],
    start: usize,
    diag: usize,
    inv_d: Real,
) {
    if diag == 1 {
        let s0 = mat[start];
        let t0 = s0 * inv_d;
        let c0 = idx(rowadr[idx(colind[start])]);
        mat[c0] += s0 * (-t0);
        mat[start] = t0;
    } else if diag == 2 {
        let (s0, s1) = (mat[start], mat[start + 1]);
        let (t0, t1) = (s0 * inv_d, s1 * inv_d);
        let (f0, f1) = (-t0, -t1);
        let r1 = idx(rowadr[idx(colind[start + 1])]);
        let r0 = idx(rowadr[idx(colind[start])]);
        mat[r1] += s0 * f1;
        mat[r1 + 1] += s1 * f1;
        mat[r0] += s0 * f0;
        mat[start] = t0;
        mat[start + 1] = t1;
    } else {
        let (s0, s1, s2) = (mat[start], mat[start + 1], mat[start + 2]);
        let (t0, t1, t2) = (s0 * inv_d, s1 * inv_d, s2 * inv_d);
        let (f0, f1, f2) = (-t0, -t1, -t2);
        let r2 = idx(rowadr[idx(colind[start + 2])]);
        let r1 = idx(rowadr[idx(colind[start + 1])]);
        let r0 = idx(rowadr[idx(colind[start])]);
        mat[r2] += s0 * f2;
        mat[r2 + 1] += s1 * f2;
        mat[r2 + 2] += s2 * f2;
        mat[r1] += s0 * f1;
        mat[r1 + 1] += s1 * f1;
        mat[r0] += s0 * f0;
        mat[start] = t0;
        mat[start + 1] = t1;
        mat[start + 2] = t2;
    }
}

fn factor_i_update_row(
    mat: &mut [Real],
    rowadr: &[i32],
    colind: &[i32],
    start: usize,
    diag: usize,
    inv_d: Real,
) {
    let b = diag & !3;

    // Top `rem` (0..3) ancestor rows above the 4-aligned blocks.
    for p in (b..diag).rev() {
        let rp = idx(rowadr[idx(colind[start + p])]);
        let tp = mat[start + p] * inv_d;
        let fp = -tp;
        for q in 0..=p {
            let sq = mat[start + q];
            mat[rp + q] += sq * fp;
        }
        mat[start + p] = tp;
    }

    let mut block_end = b;
    while block_end >= 4 {
        let base = block_end - 4;
        let r = [
            idx(rowadr[idx(colind[start + base])]),
            idx(rowadr[idx(colind[start + base + 1])]),
            idx(rowadr[idx(colind[start + base + 2])]),
            idx(rowadr[idx(colind[start + base + 3])]),
        ];
        let sb = [
            mat[start + base],
            mat[start + base + 1],
            mat[start + base + 2],
            mat[start + base + 3],
        ];
        let tb = [sb[0] * inv_d, sb[1] * inv_d, sb[2] * inv_d, sb[3] * inv_d];
        let f = [-tb[0], -tb[1], -tb[2], -tb[3]];

        for q in 0..base {
            let sv = mat[start + q];
            mat[r[3] + q] += sv * f[3];
            mat[r[2] + q] += sv * f[2];
            mat[r[1] + q] += sv * f[1];
            mat[r[0] + q] += sv * f[0];
        }

        for lane in 0..4 {
            mat[r[3] + base + lane] += sb[lane] * f[3];
        }
        mat[r[2] + base] += sb[0] * f[2];
        mat[r[2] + base + 1] += sb[1] * f[2];
        mat[r[2] + base + 2] += sb[2] * f[2];
        mat[r[1] + base] += sb[0] * f[1];
        mat[r[1] + base + 1] += sb[1] * f[1];
        mat[r[0] + base] += sb[0] * f[0];

        mat[start + base..start + base + 4].copy_from_slice(&tb);
        block_end -= 4;
    }
}

fn factor_i_update_chain2(
    mat: &mut [Real],
    mut diaginv: Option<&mut [Real]>,
    rowadr: &[i32],
    colind: &[i32],
    k: usize,
    diag: usize,
    inv_d0: Real,
) -> bool {
    let start0 = idx(rowadr[k]);
    let start1 = idx(rowadr[k - 1]);
    let diag1 = diag - 1;

    // Eliminate row `k` into row `k - 1` first so `k - 1`'s pivot is ready.
    let t_top = mat[start0 + diag1] * inv_d0;
    let neg_t_top = -t_top;
    for q in 0..diag {
        let v = mat[start0 + q];
        mat[start1 + q] += v * neg_t_top;
    }
    mat[start0 + diag1] = t_top;

    let mut k1_clamped = false;
    if mat[start1 + diag1] < MJ_MINVAL {
        mat[start1 + diag1] = MJ_MINVAL;
        k1_clamped = true;
    }
    let inv_d1 = 1.0 / mat[start1 + diag1];
    if let Some(ref mut diaginv) = diaginv {
        diaginv[k - 1] = inv_d1;
    }

    let b = diag1 & !3;
    for p in (b..diag1).rev() {
        let rp = idx(rowadr[idx(colind[start0 + p])]);
        let t0 = mat[start0 + p] * inv_d0;
        let t1 = mat[start1 + p] * inv_d1;
        let (f0, f1) = (-t0, -t1);
        for q in 0..=p {
            let v0 = mat[start0 + q];
            let v1 = mat[start1 + q];
            mat[rp + q] = (mat[rp + q] + v0 * f0) + v1 * f1;
        }
        mat[start0 + p] = t0;
        mat[start1 + p] = t1;
    }

    let mut block_end = b;
    while block_end >= 4 {
        let base = block_end - 4;
        let r = [
            idx(rowadr[idx(colind[start0 + base])]),
            idx(rowadr[idx(colind[start0 + base + 1])]),
            idx(rowadr[idx(colind[start0 + base + 2])]),
            idx(rowadr[idx(colind[start0 + base + 3])]),
        ];
        let sb0 = [
            mat[start0 + base],
            mat[start0 + base + 1],
            mat[start0 + base + 2],
            mat[start0 + base + 3],
        ];
        let sb1 = [
            mat[start1 + base],
            mat[start1 + base + 1],
            mat[start1 + base + 2],
            mat[start1 + base + 3],
        ];
        let tb0 = [
            sb0[0] * inv_d0,
            sb0[1] * inv_d0,
            sb0[2] * inv_d0,
            sb0[3] * inv_d0,
        ];
        let tb1 = [
            sb1[0] * inv_d1,
            sb1[1] * inv_d1,
            sb1[2] * inv_d1,
            sb1[3] * inv_d1,
        ];
        let f0 = [-tb0[0], -tb0[1], -tb0[2], -tb0[3]];
        let f1 = [-tb1[0], -tb1[1], -tb1[2], -tb1[3]];

        for q in 0..base {
            let v0 = mat[start0 + q];
            let v1 = mat[start1 + q];
            mat[r[3] + q] = (mat[r[3] + q] + v0 * f0[3]) + v1 * f1[3];
            mat[r[2] + q] = (mat[r[2] + q] + v0 * f0[2]) + v1 * f1[2];
            mat[r[1] + q] = (mat[r[1] + q] + v0 * f0[1]) + v1 * f1[1];
            mat[r[0] + q] = (mat[r[0] + q] + v0 * f0[0]) + v1 * f1[0];
        }

        for lane in 0..4 {
            mat[r[3] + base + lane] =
                (mat[r[3] + base + lane] + sb0[lane] * f0[3]) + sb1[lane] * f1[3];
        }
        mat[r[2] + base] = (mat[r[2] + base] + sb0[0] * f0[2]) + sb1[0] * f1[2];
        mat[r[2] + base + 1] = (mat[r[2] + base + 1] + sb0[1] * f0[2]) + sb1[1] * f1[2];
        mat[r[2] + base + 2] = (mat[r[2] + base + 2] + sb0[2] * f0[2]) + sb1[2] * f1[2];
        mat[r[1] + base] = (mat[r[1] + base] + sb0[0] * f0[1]) + sb1[0] * f1[1];
        mat[r[1] + base + 1] = (mat[r[1] + base + 1] + sb0[1] * f0[1]) + sb1[1] * f1[1];
        mat[r[0] + base] = (mat[r[0] + base] + sb0[0] * f0[0]) + sb1[0] * f1[0];

        mat[start0 + base..start0 + base + 4].copy_from_slice(&tb0);
        mat[start1 + base..start1 + base + 4].copy_from_slice(&tb1);

        block_end -= 4;
    }

    k1_clamped
}

/// Tree-sparse `L^T * D * L` factorization of an inertia-like lower-triangular CSR matrix (`mj_factorI`).
///
/// Clamps pivots `< MJ_MINVAL` up to `MJ_MINVAL` and returns `Some(first_clamped_dof)` if any
/// pivot was clamped, or `None` if all pivots were `>= MJ_MINVAL`.
pub fn factor_i(
    mat: &mut [Real],
    mut diaginv: Option<&mut [Real]>,
    nv: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    index: Option<&[i32]>,
) -> Option<usize> {
    let mut clamped: Option<usize> = None;
    let mut j = nv;

    while j > 0 {
        let cur = j - 1;
        let k = index.map_or(cur, |ind| idx(ind[cur]));
        let start = idx(rowadr[k]);
        let diag = idx(rownnz[k]) - 1;
        let end = start + diag;

        if mat[end] < MJ_MINVAL {
            mat[end] = MJ_MINVAL;
            if clamped.is_none() {
                clamped = Some(k);
            }
        }

        let inv_d = 1.0 / mat[end];
        if let Some(ref mut diaginv) = diaginv {
            diaginv[k] = inv_d;
        }

        if diag == 0 {
            j -= 1;
            continue;
        }

        if diag <= 3 {
            factor_i_update_short(mat, rowadr, colind, start, diag, inv_d);
            j -= 1;
            continue;
        }

        if diag >= 5
            && cur >= 1
            && index.is_none_or(|ind| idx(ind[cur - 1]) + 1 == k)
            && idx(rownnz[k - 1]) == diag
            && idx(colind[end - 1]) + 1 == k
        {
            let k1_clamped =
                factor_i_update_chain2(mat, diaginv.as_deref_mut(), rowadr, colind, k, diag, inv_d);
            if k1_clamped && clamped.is_none() {
                clamped = Some(k - 1);
            }
            j -= 2;
            continue;
        }

        factor_i_update_row(mat, rowadr, colind, start, diag, inv_d);
        j -= 1;
    }

    clamped
}

/// Factorize `data.M` into `data.qLD` and `data.qLDiagInv` (`mj_factorM`).
///
/// Honors sleep filtering when `EnableBit::SLEEP` is enabled and `data.nv_awake < model.nv`, and
/// records `WarningType::Inertia` if any pivot had to be clamped.
#[allow(clippy::cast_sign_loss)]
pub fn factor_m(model: &MjModel, data: &mut MjData) {
    let nv_total = mjsize_usize(model.nv);
    let nv_awake = usize::try_from(data.nv_awake).unwrap_or(nv_total);
    let sleep_enabled =
        EnableFlags::from_bits_retain(model.opt.enableflags as u32).contains(EnableFlags::SLEEP);
    let sleep_filter = sleep_enabled && nv_awake < nv_total;

    let clamped = if sleep_filter {
        copy_sparse(
            &mut data.qLD,
            &data.M,
            &model.M_rownnz,
            &model.M_rowadr,
            &data.dof_awake_ind[..nv_awake],
        );
        factor_i(
            &mut data.qLD,
            Some(&mut data.qLDiagInv),
            nv_awake,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            Some(&data.dof_awake_ind[..nv_awake]),
        )
    } else {
        let n_c = mjsize_usize(model.nC);
        data.qLD[..n_c].copy_from_slice(&data.M[..n_c]);
        factor_i(
            &mut data.qLD,
            Some(&mut data.qLDiagInv),
            nv_total,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            None,
        )
    };

    if let Some(dof) = clamped {
        let warn = &mut data.warning[WarningType::Inertia as usize];
        warn.lastinfo = i32::try_from(dof).unwrap_or(i32::MAX);
        warn.number += 1;
    }
}

fn solve_ld1(
    x: &mut [Real],
    q_ld: &[Real],
    q_ldiag_inv: &[Real],
    nv: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
) {
    // x <- L^-T * x
    for i in (0..nv).rev() {
        let d = idx(rownnz[i]) - 1;
        if d > 0 {
            let x_i = x[i];
            if x_i != 0.0 {
                let adr = idx(rowadr[i]);
                if d == 1 {
                    x[idx(colind[adr])] -= q_ld[adr] * x_i;
                } else if d == 2 {
                    x[idx(colind[adr])] -= q_ld[adr] * x_i;
                    x[idx(colind[adr + 1])] -= q_ld[adr + 1] * x_i;
                } else {
                    for slot in adr..(adr + d) {
                        x[idx(colind[slot])] -= q_ld[slot] * x_i;
                    }
                }
            }
        }
    }

    // x <- D^-1 * x
    for i in 0..nv {
        x[i] *= q_ldiag_inv[i];
    }

    // x <- L^-1 * x
    for i in 0..nv {
        let d = idx(rownnz[i]) - 1;
        if d > 0 {
            let adr = idx(rowadr[i]);
            if d == 1 {
                let res = q_ld[adr] * x[idx(colind[adr])];
                x[i] -= res;
            } else if d == 2 {
                let mut res = q_ld[adr] * x[idx(colind[adr])];
                res += q_ld[adr + 1] * x[idx(colind[adr + 1])];
                x[i] -= res;
            } else {
                let dot_val = dot_sparse(&q_ld[adr..], x, d, &colind[adr..]);
                x[i] -= dot_val;
            }
        }
    }
}

/// In-place tree-sparse backsubstitution `x = (L^T * D * L)^-1 * x` across `n` vectors of length `stride` (`mj_solveLD`).
///
/// When `index` is `None`, `nv` is the vector stride; when `index` is `Some(awake_dofs)`, `nv` is
/// the number of active indices (`awake_dofs.len()`) and `x.len() / n` is the full DoF stride.
#[allow(clippy::too_many_arguments)]
pub fn solve_ld(
    x: &mut [Real],
    q_ld: &[Real],
    q_ldiag_inv: &[Real],
    nv: usize,
    n: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    index: Option<&[i32]>,
) {
    if nv == 0 || n == 0 {
        return;
    }

    if n == 1 && index.is_none() {
        solve_ld1(x, q_ld, q_ldiag_inv, nv, rownnz, rowadr, colind);
        return;
    }

    let stride = if index.is_some() { x.len() / n } else { nv };

    // x <- L^-T * x
    for k in (0..nv).rev() {
        let i = index.map_or(k, |ind| idx(ind[k]));
        if rownnz[i] == 1 {
            continue;
        }
        let start = idx(rowadr[i]);
        let end = start + idx(rownnz[i]) - 1;

        if n == 1 {
            let x_i = x[i];
            if x_i != 0.0 {
                for adr in start..end {
                    x[idx(colind[adr])] -= q_ld[adr] * x_i;
                }
            }
        } else {
            for vec_idx in 0..n {
                let offset = vec_idx * stride;
                let x_i = x[offset + i];
                if x_i != 0.0 {
                    for adr in start..end {
                        x[offset + idx(colind[adr])] -= q_ld[adr] * x_i;
                    }
                }
            }
        }
    }

    // x <- D^-1 * x
    for k in 0..nv {
        let i = index.map_or(k, |ind| idx(ind[k]));
        let inv_d = q_ldiag_inv[i];
        if n == 1 {
            x[i] *= inv_d;
        } else {
            for vec_idx in 0..n {
                x[vec_idx * stride + i] *= inv_d;
            }
        }
    }

    // x <- L^-1 * x
    for k in 0..nv {
        let i = index.map_or(k, |ind| idx(ind[k]));
        if rownnz[i] == 1 {
            continue;
        }
        let d = idx(rownnz[i]) - 1;
        if d > 0 {
            let adr = idx(rowadr[i]);
            if n == 1 {
                let dot_val = dot_sparse(&q_ld[adr..], x, d, &colind[adr..]);
                x[i] -= dot_val;
            } else {
                for vec_idx in 0..n {
                    let offset = vec_idx * stride;
                    let dot_val =
                        dot_sparse(&q_ld[adr..], &x[offset..offset + stride], d, &colind[adr..]);
                    x[offset + i] -= dot_val;
                }
            }
        }
    }
}

/// Solve `M * x = y` for `n` vectors using `data.qLD` and `data.qLDiagInv` (`mj_solveM`).
pub fn solve_m(model: &MjModel, data: &MjData, x: &mut [Real], y: &[Real], n: usize) {
    let nv = mjsize_usize(model.nv);
    x[..n * nv].copy_from_slice(&y[..n * nv]);
    solve_ld(
        &mut x[..n * nv],
        &data.qLD,
        &data.qLDiagInv,
        nv,
        n,
        &model.M_rownnz,
        &model.M_rowadr,
        &model.M_colind,
        None,
    );
}

/// Half-solve `x = D^(-1/2) * L^(-T) * y` against a caller-selected `factor` (`mj_solveM2_impl`).
#[allow(clippy::too_many_arguments)]
pub fn solve_m2_impl(
    x: &mut [Real],
    y: &[Real],
    sqrt_inv_d: &[Real],
    factor: &[Real],
    nv: usize,
    n: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    diagnum: &[i32],
) {
    if nv == 0 || n == 0 {
        return;
    }
    x[..n * nv].copy_from_slice(&y[..n * nv]);

    for i in (1..nv).rev() {
        if diagnum[i] != 0 {
            continue;
        }
        let start = idx(rowadr[i]);
        let end = start + idx(rownnz[i]) - 1;
        for vec_idx in 0..n {
            let offset = vec_idx * nv;
            let x_i = x[offset + i];
            if x_i != 0.0 {
                for adr in start..end {
                    x[offset + idx(colind[adr])] -= factor[adr] * x_i;
                }
            }
        }
    }

    for i in 0..nv {
        let inv_d_i = sqrt_inv_d[i];
        for vec_idx in 0..n {
            x[vec_idx * nv + i] *= inv_d_i;
        }
    }
}

/// Half-solve `x = D^(-1/2) * L^(-T) * y` using `data.qLD` (`mj_solveM2`).
pub fn solve_m2(
    model: &MjModel,
    data: &MjData,
    x: &mut [Real],
    y: &[Real],
    sqrt_inv_d: &[Real],
    n: usize,
) {
    let nv = mjsize_usize(model.nv);
    solve_m2_impl(
        x,
        y,
        sqrt_inv_d,
        &data.qLD,
        nv,
        n,
        &model.M_rownnz,
        &model.M_rowadr,
        &model.M_colind,
        &model.dof_simplenum,
    );
}

// ------------------------------ Tree-sparse reverse-order LU ------------------------------

/// Sparse reverse-order no-fill LU factorization `(U + I) * L` on tree-topology CSR (`mju_factorLUSparse`).
///
/// `scratch` must have length at least `n`. Clamps pivots with `|LU[ii]| < MJ_MINVAL` (preserving
/// sign) and returns `Ok(Some(first_clamped_dof))` or `Ok(None)`.
///
/// # Errors
/// Returns [`SolveError`] if diagonal entries are missing or the sparsity pattern requires fill-in.
#[allow(clippy::similar_names)]
pub fn factor_lu_sparse(
    lu: &mut [Real],
    n: usize,
    scratch: &mut [i32],
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    index: Option<&[i32]>,
) -> Result<Option<usize>, SolveError> {
    let remaining = &mut scratch[..n];
    let mut clamped: Option<usize> = None;

    if let Some(index) = index {
        for i in 0..n {
            remaining[i] = rownnz[idx(index[i])];
        }
    } else {
        remaining.copy_from_slice(&rownnz[..n]);
    }

    for r in (0..n).rev() {
        let i = index.map_or(r, |ind| idx(ind[r]));
        if remaining[r] <= 0 {
            return Err(SolveError::MissingDiagonal);
        }
        let ii = idx(rowadr[i] + remaining[r] - 1);
        remaining[r] -= 1;

        if idx(colind[ii]) != i {
            return Err(SolveError::MissingDiagonal);
        }

        if lu[ii].abs() < MJ_MINVAL {
            lu[ii] = if lu[ii] < 0.0 { -MJ_MINVAL } else { MJ_MINVAL };
            if clamped.is_none() {
                clamped = Some(i);
            }
        }
        let lu_ii = lu[ii];

        for c in (0..r).rev() {
            let j = index.map_or(c, |ind| idx(ind[c]));
            if remaining[c] <= 0 {
                continue;
            }
            let ji = idx(rowadr[j] + remaining[c] - 1);
            if idx(colind[ji]) == i {
                remaining[c] -= 1;
                let lu_ji = lu[ji] / lu_ii;
                lu[ji] = lu_ji;

                let mut icnt = idx(rowadr[i]);
                let i_end = idx(rowadr[i] + remaining[r]);
                let mut jcnt = idx(rowadr[j]);
                let j_end = idx(rowadr[j] + remaining[c]);

                while jcnt < j_end {
                    if icnt >= i_end {
                        jcnt += 1;
                        continue;
                    }
                    match colind[icnt].cmp(&colind[jcnt]) {
                        Ordering::Equal => {
                            let lu_ik = lu[icnt];
                            lu[jcnt] -= lu_ik * lu_ji;
                            icnt += 1;
                            jcnt += 1;
                        }
                        Ordering::Greater => {
                            jcnt += 1;
                        }
                        Ordering::Less => {
                            return Err(SolveError::FillInRequired);
                        }
                    }
                }

                if icnt != i_end || jcnt != j_end {
                    return Err(SolveError::IncompleteRow);
                }
            }
        }
    }

    for (r, &rem) in remaining.iter().enumerate() {
        let i = index.map_or(r, |ind| idx(ind[r]));
        if rem < 0 || idx(colind[idx(rowadr[i] + rem)]) != i {
            return Err(SolveError::UnexpectedStructure);
        }
    }

    Ok(clamped)
}

/// Solve `((U + I) * L) * res = vec` given [`factor_lu_sparse`] output (`mju_solveLUSparse`).
#[allow(clippy::similar_names, clippy::too_many_arguments)]
pub fn solve_lu_sparse(
    res: &mut [Real],
    lu: &[Real],
    vec: &[Real],
    n: usize,
    rownnz: &[i32],
    rowadr: &[i32],
    diag: &[i32],
    colind: &[i32],
    index: Option<&[i32]>,
) {
    // Solve (U + I) * res = vec
    for k in (0..n).rev() {
        let i = index.map_or(k, |ind| idx(ind[k]));
        res[i] = vec[i];

        let d1 = idx(diag[i]) + 1;
        let row_nnz = idx(rownnz[i]);
        if row_nnz > d1 {
            let nnz = row_nnz - d1;
            let adr = idx(rowadr[i]) + d1;
            let dot_val = dot_sparse(&lu[adr..], res, nnz, &colind[adr..]);
            res[i] -= dot_val;
        }
    }

    // Solve L * res_new = res
    for k in 0..n {
        let i = index.map_or(k, |ind| idx(ind[k]));
        let d = idx(diag[i]);
        let adr = idx(rowadr[i]);
        if d > 0 {
            let dot_val = dot_sparse(&lu[adr..], res, d, &colind[adr..]);
            res[i] -= dot_val;
        }
        res[i] /= lu[adr + d];
    }
}

// ------------------------------ QCQP (2D, 3D, and n <= 5) ------------------------------

/// Solve 2D quadratically constrained quadratic program:
/// `min 0.5 * x^T * A * x + x^T * b` subject to `sum((x_i / d_i)^2) <= r^2` (`mju_QCQP2`).
///
/// Returns `true` if the ellipsoid constraint is active, or `false` if unconstrained / degenerate.
pub fn qcqp2(
    res: &mut [Real; 2],
    a_in: &[Real; 4],
    b_in: &[Real; 2],
    d: &[Real; 2],
    r: Real,
) -> bool {
    if not_greater(r, 0.0) {
        *res = [0.0, 0.0];
        return false;
    }

    let r2 = r * r;
    let b1 = b_in[0] * d[0];
    let b2 = b_in[1] * d[1];
    let a11 = a_in[0] * d[0] * d[0];
    let a22 = a_in[3] * d[1] * d[1];
    let a12 = a_in[1] * d[0] * d[1];

    let mut flg_active = false;
    let mut la: Real = 0.0;
    let mut v1: Real = 0.0;
    let mut v2: Real = 0.0;

    for _ in 0..20 {
        let det = (a11 + la) * (a22 + la) - a12 * a12;
        if det < 1e-10 {
            *res = [0.0, 0.0];
            return false;
        }

        let detinv = 1.0 / det;
        let p11 = (a22 + la) * detinv;
        let p22 = (a11 + la) * detinv;
        let p12 = -a12 * detinv;

        v1 = -p11 * b1 - p12 * b2;
        v2 = -p12 * b1 - p22 * b2;

        let v1sq = v1 * v1;
        let v2sq = v2 * v2;
        let nrm2 = v1sq + v2sq;

        if nrm2 <= r2 {
            break;
        }

        flg_active = true;
        if nrm2 <= r2 * (1.0 + MJ_QCQP_TOL) {
            break;
        }

        let v_pv = p11 * v1sq + 2.0 * p12 * v1 * v2 + p22 * v2sq;
        if not_greater(v_pv, 0.0) {
            break;
        }
        let la_new = la + (nrm2 / v_pv) * ((nrm2.sqrt() - r) / r);
        if not_greater(la_new, la) || !la_new.is_finite() {
            break;
        }
        la = la_new;
    }

    res[0] = v1 * d[0];
    res[1] = v2 * d[1];
    flg_active
}

/// Solve 3D quadratically constrained quadratic program:
/// `min 0.5 * x^T * A * x + x^T * b` subject to `sum((x_i / d_i)^2) <= r^2` (`mju_QCQP3`).
///
/// Returns `true` if the ellipsoid constraint is active, or `false` if unconstrained / degenerate.
pub fn qcqp3(
    res: &mut [Real; 3],
    a_in: &[Real; 9],
    b_in: &[Real; 3],
    d: &[Real; 3],
    r: Real,
) -> bool {
    if not_greater(r, 0.0) {
        *res = [0.0, 0.0, 0.0];
        return false;
    }

    let r2 = r * r;
    let b1 = b_in[0] * d[0];
    let b2 = b_in[1] * d[1];
    let b3 = b_in[2] * d[2];
    let a11 = a_in[0] * d[0] * d[0];
    let a22 = a_in[4] * d[1] * d[1];
    let a33 = a_in[8] * d[2] * d[2];
    let a12 = a_in[1] * d[0] * d[1];
    let a13 = a_in[2] * d[0] * d[2];
    let a23 = a_in[5] * d[1] * d[2];

    let mut flg_active = false;
    let mut la: Real = 0.0;
    let mut v1: Real = 0.0;
    let mut v2: Real = 0.0;
    let mut v3: Real = 0.0;

    for _ in 0..20 {
        let mut p11 = (a22 + la) * (a33 + la) - a23 * a23;
        let mut p22 = (a11 + la) * (a33 + la) - a13 * a13;
        let mut p33 = (a11 + la) * (a22 + la) - a12 * a12;
        let mut p12 = a13 * a23 - a12 * (a33 + la);
        let mut p13 = a12 * a23 - a13 * (a22 + la);
        let mut p23 = a12 * a13 - a23 * (a11 + la);

        let det = (a11 + la) * p11 + a12 * p12 + a13 * p13;
        if det < 1e-10 {
            *res = [0.0, 0.0, 0.0];
            return false;
        }

        let detinv = 1.0 / det;
        p11 *= detinv;
        p22 *= detinv;
        p33 *= detinv;
        p12 *= detinv;
        p13 *= detinv;
        p23 *= detinv;

        v1 = -p11 * b1 - p12 * b2 - p13 * b3;
        v2 = -p12 * b1 - p22 * b2 - p23 * b3;
        v3 = -p13 * b1 - p23 * b2 - p33 * b3;

        let v1sq = v1 * v1;
        let v2sq = v2 * v2;
        let v3sq = v3 * v3;
        let nrm2 = v1sq + v2sq + v3sq;

        if nrm2 <= r2 {
            break;
        }

        flg_active = true;
        if nrm2 <= r2 * (1.0 + MJ_QCQP_TOL) {
            break;
        }

        let v_pv = p11 * v1sq
            + p22 * v2sq
            + p33 * v3sq
            + 2.0 * (p12 * v1 * v2 + p13 * v1 * v3 + p23 * v2 * v3);
        if not_greater(v_pv, 0.0) {
            break;
        }
        let la_new = la + (nrm2 / v_pv) * ((nrm2.sqrt() - r) / r);
        if not_greater(la_new, la) || !la_new.is_finite() {
            break;
        }
        la = la_new;
    }

    res[0] = v1 * d[0];
    res[1] = v2 * d[1];
    res[2] = v3 * d[2];
    flg_active
}

/// Solve `n`-dimensional (`n <= 5`) quadratically constrained quadratic program (`mju_QCQP`).
///
/// # Errors
/// Returns [`SolveError::DimensionTooLarge`] if `n > 5`.
#[allow(clippy::many_single_char_names)]
pub fn qcqp(
    res: &mut [Real],
    a_in: &[Real],
    b_in: &[Real],
    d: &[Real],
    r: Real,
    n: usize,
) -> Result<bool, SolveError> {
    if n > 5 {
        return Err(SolveError::DimensionTooLarge(n));
    }
    if not_greater(r, 0.0) {
        res[..n].fill(0.0);
        return Ok(false);
    }

    let r2 = r * r;
    let mut a: [Real; 25] = [0.0; 25];
    let mut a_la: [Real; 25] = [0.0; 25];
    let mut b: [Real; 5] = [0.0; 5];
    let mut tmp: [Real; 5] = [0.0; 5];

    for i in 0..n {
        b[i] = b_in[i] * d[i];
        for j in 0..n {
            a[i * n + j] = a_in[i * n + j] * d[i] * d[j];
        }
    }

    let mut flg_active = false;
    let mut la: Real = 0.0;

    for _ in 0..20 {
        a_la[..n * n].copy_from_slice(&a[..n * n]);
        for i in 0..n {
            a_la[i * (n + 1)] += la;
        }

        if chol_factor(&mut a_la[..n * n], n, 1e-10) < n {
            res[..n].fill(0.0);
            return Ok(false);
        }

        chol_solve(&mut res[..n], &a_la[..n * n], &b[..n], n);
        scl_in_place(&mut res[..n], -1.0);

        let nrm2 = dot(&res[..n], &res[..n]);
        if nrm2 <= r2 {
            break;
        }

        flg_active = true;
        if nrm2 <= r2 * (1.0 + MJ_QCQP_TOL) {
            break;
        }

        chol_solve(&mut tmp[..n], &a_la[..n * n], &res[..n], n);
        let v_pv = dot(&res[..n], &tmp[..n]);
        if not_greater(v_pv, 0.0) {
            break;
        }
        let la_new = la + (nrm2 / v_pv) * ((nrm2.sqrt() - r) / r);
        if not_greater(la_new, la) || !la_new.is_finite() {
            break;
        }
        la = la_new;
    }

    for i in 0..n {
        res[i] *= d[i];
    }

    Ok(flg_active)
}

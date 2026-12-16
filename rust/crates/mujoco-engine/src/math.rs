// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Dense vector and matrix operations (`src/engine/engine_util_blas.c` port) with IEEE-754 4-lane reduction parity.

use mujoco_types::{MJ_MINVAL, Real, real_to_f64};

/// Minimum of two `Real` values (`a <= b ? a : b`, matching `mju_min`).
#[inline]
#[must_use]
pub fn mju_min(a: Real, b: Real) -> Real {
    if a <= b { a } else { b }
}

/// Maximum of two `Real` values (`a >= b ? a : b`, matching `mju_max`).
#[inline]
#[must_use]
pub fn mju_max(a: Real, b: Real) -> Real {
    if a >= b { a } else { b }
}

/// Clamp `x` to `[min, max]` (`mju_clip`).
#[inline]
#[must_use]
pub fn mju_clip(x: Real, min: Real, max: Real) -> Real {
    if x < min {
        min
    } else if x > max {
        max
    } else {
        x
    }
}

/// Sign function returning `-1`, `1`, or `0` (`mju_sign`).
#[inline]
#[must_use]
pub fn mju_sign(x: Real) -> Real {
    if x < 0.0 {
        -1.0
    } else if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

/// Round to nearest `i32` with half-way cases rounded away from zero and saturating clamping (`mju_round`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn mju_round(x: Real) -> i32 {
    let d = real_to_f64(x);
    if d.is_nan() {
        0
    } else if d > f64::from(i32::MAX) {
        i32::MAX
    } else if d < f64::from(i32::MIN) {
        i32::MIN
    } else {
        d.round() as i32
    }
}

// ------------------------------ 3D vector and 3x3 matrix operations ------------------------------

/// Set a 3D vector to zero (`mju_zero3`).
#[inline]
pub fn zero3(res: &mut [Real; 3]) {
    *res = [0.0, 0.0, 0.0];
}

/// True when every component differs by strictly less than `MJ_MINVAL` (`mju_equal3`).
#[inline]
#[must_use]
pub fn equal3(vec1: &[Real; 3], vec2: &[Real; 3]) -> bool {
    (vec1[0] - vec2[0]).abs() < MJ_MINVAL
        && (vec1[1] - vec2[1]).abs() < MJ_MINVAL
        && (vec1[2] - vec2[2]).abs() < MJ_MINVAL
}

/// Copy a 3D vector (`mju_copy3`).
#[inline]
pub fn copy3(res: &mut [Real; 3], vec: &[Real; 3]) {
    *res = *vec;
}

/// Copy a 3x3 row-major matrix (`mju_copy9`).
#[inline]
pub fn copy9(res: &mut [Real; 9], mat: &[Real; 9]) {
    *res = *mat;
}

/// Return `vec * scl` (`mju_scl3`).
#[inline]
#[must_use]
pub fn scl3(vec: &[Real; 3], scl: Real) -> [Real; 3] {
    [vec[0] * scl, vec[1] * scl, vec[2] * scl]
}

/// Return `vec1 + vec2` (`mju_add3`).
#[inline]
#[must_use]
pub fn add3(vec1: &[Real; 3], vec2: &[Real; 3]) -> [Real; 3] {
    [vec1[0] + vec2[0], vec1[1] + vec2[1], vec1[2] + vec2[2]]
}

/// Return `vec1 - vec2` (`mju_sub3`).
#[inline]
#[must_use]
pub fn sub3(vec1: &[Real; 3], vec2: &[Real; 3]) -> [Real; 3] {
    [vec1[0] - vec2[0], vec1[1] - vec2[1], vec1[2] - vec2[2]]
}

/// Accumulate `res += vec` (`mju_addTo3`).
#[inline]
pub fn add_to3(res: &mut [Real; 3], vec: &[Real; 3]) {
    res[0] += vec[0];
    res[1] += vec[1];
    res[2] += vec[2];
}

/// Accumulate `res -= vec` (`mju_subFrom3`).
#[inline]
pub fn sub_from3(res: &mut [Real; 3], vec: &[Real; 3]) {
    res[0] -= vec[0];
    res[1] -= vec[1];
    res[2] -= vec[2];
}

/// Accumulate `res += vec * scl` (`mju_addToScl3`).
#[inline]
pub fn add_to_scl3(res: &mut [Real; 3], vec: &[Real; 3], scl: Real) {
    res[0] += vec[0] * scl;
    res[1] += vec[1] * scl;
    res[2] += vec[2] * scl;
}

/// Return `vec1 + scl * vec2` (`mju_addScl3`).
#[inline]
#[must_use]
pub fn add_scl3(vec1: &[Real; 3], vec2: &[Real; 3], scl: Real) -> [Real; 3] {
    [
        vec1[0] + scl * vec2[0],
        vec1[1] + scl * vec2[1],
        vec1[2] + scl * vec2[2],
    ]
}

/// Normalize `vec` in place, returning its pre-normalization length (`mju_normalize3`).
///
/// Sets `vec` to `[1, 0, 0]` when `norm < MJ_MINVAL`.
#[inline]
pub fn normalize3(vec: &mut [Real; 3]) -> Real {
    let norm = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    if norm < MJ_MINVAL {
        *vec = [1.0, 0.0, 0.0];
    } else {
        let norm_inv = 1.0 / norm;
        vec[0] *= norm_inv;
        vec[1] *= norm_inv;
        vec[2] *= norm_inv;
    }
    norm
}

/// Euclidean length of a 3D vector (`mju_norm3`).
#[inline]
#[must_use]
pub fn norm3(vec: &[Real; 3]) -> Real {
    (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt()
}

/// 3D inner product (`mju_dot3`).
#[inline]
#[must_use]
pub fn dot3(vec1: &[Real; 3], vec2: &[Real; 3]) -> Real {
    vec1[0] * vec2[0] + vec1[1] * vec2[1] + vec1[2] * vec2[2]
}

/// Euclidean distance between two 3D points (`mju_dist3`).
#[inline]
#[must_use]
pub fn dist3(pos1: &[Real; 3], pos2: &[Real; 3]) -> Real {
    let d0 = pos1[0] - pos2[0];
    let d1 = pos1[1] - pos2[1];
    let d2 = pos1[2] - pos2[2];
    (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
}

/// Multiply 3x3 row-major matrix by 3D vector (`mju_mulMatVec3`).
#[inline]
#[must_use]
pub fn mul_mat_vec3(mat: &[Real; 9], vec: &[Real; 3]) -> [Real; 3] {
    [
        mat[0] * vec[0] + mat[1] * vec[1] + mat[2] * vec[2],
        mat[3] * vec[0] + mat[4] * vec[1] + mat[5] * vec[2],
        mat[6] * vec[0] + mat[7] * vec[1] + mat[8] * vec[2],
    ]
}

/// Multiply transposed 3x3 row-major matrix by 3D vector (`mju_mulMatTVec3`).
#[inline]
#[must_use]
pub fn mul_mat_t_vec3(mat: &[Real; 9], vec: &[Real; 3]) -> [Real; 3] {
    [
        mat[0] * vec[0] + mat[3] * vec[1] + mat[6] * vec[2],
        mat[1] * vec[0] + mat[4] * vec[1] + mat[7] * vec[2],
        mat[2] * vec[0] + mat[5] * vec[1] + mat[8] * vec[2],
    ]
}

/// Multiply two 3x3 row-major matrices `mat1 * mat2` (`mju_mulMatMat3`).
#[inline]
#[must_use]
pub fn mul_mat_mat3(mat1: &[Real; 9], mat2: &[Real; 9]) -> [Real; 9] {
    [
        mat1[0] * mat2[0] + mat1[1] * mat2[3] + mat1[2] * mat2[6],
        mat1[0] * mat2[1] + mat1[1] * mat2[4] + mat1[2] * mat2[7],
        mat1[0] * mat2[2] + mat1[1] * mat2[5] + mat1[2] * mat2[8],
        mat1[3] * mat2[0] + mat1[4] * mat2[3] + mat1[5] * mat2[6],
        mat1[3] * mat2[1] + mat1[4] * mat2[4] + mat1[5] * mat2[7],
        mat1[3] * mat2[2] + mat1[4] * mat2[5] + mat1[5] * mat2[8],
        mat1[6] * mat2[0] + mat1[7] * mat2[3] + mat1[8] * mat2[6],
        mat1[6] * mat2[1] + mat1[7] * mat2[4] + mat1[8] * mat2[7],
        mat1[6] * mat2[2] + mat1[7] * mat2[5] + mat1[8] * mat2[8],
    ]
}

/// Multiply two 3x3 row-major matrices `mat1^T * mat2` (`mju_mulMatTMat3`).
#[inline]
#[must_use]
pub fn mul_mat_t_mat3(mat1: &[Real; 9], mat2: &[Real; 9]) -> [Real; 9] {
    [
        mat1[0] * mat2[0] + mat1[3] * mat2[3] + mat1[6] * mat2[6],
        mat1[0] * mat2[1] + mat1[3] * mat2[4] + mat1[6] * mat2[7],
        mat1[0] * mat2[2] + mat1[3] * mat2[5] + mat1[6] * mat2[8],
        mat1[1] * mat2[0] + mat1[4] * mat2[3] + mat1[7] * mat2[6],
        mat1[1] * mat2[1] + mat1[4] * mat2[4] + mat1[7] * mat2[7],
        mat1[1] * mat2[2] + mat1[4] * mat2[5] + mat1[7] * mat2[8],
        mat1[2] * mat2[0] + mat1[5] * mat2[3] + mat1[8] * mat2[6],
        mat1[2] * mat2[1] + mat1[5] * mat2[4] + mat1[8] * mat2[7],
        mat1[2] * mat2[2] + mat1[5] * mat2[5] + mat1[8] * mat2[8],
    ]
}

/// Multiply two 3x3 row-major matrices `mat1 * mat2^T` (`mju_mulMatMatT3`).
#[inline]
#[must_use]
pub fn mul_mat_mat_t3(mat1: &[Real; 9], mat2: &[Real; 9]) -> [Real; 9] {
    [
        mat1[0] * mat2[0] + mat1[1] * mat2[1] + mat1[2] * mat2[2],
        mat1[0] * mat2[3] + mat1[1] * mat2[4] + mat1[2] * mat2[5],
        mat1[0] * mat2[6] + mat1[1] * mat2[7] + mat1[2] * mat2[8],
        mat1[3] * mat2[0] + mat1[4] * mat2[1] + mat1[5] * mat2[2],
        mat1[3] * mat2[3] + mat1[4] * mat2[4] + mat1[5] * mat2[5],
        mat1[3] * mat2[6] + mat1[4] * mat2[7] + mat1[5] * mat2[8],
        mat1[6] * mat2[0] + mat1[7] * mat2[1] + mat1[8] * mat2[2],
        mat1[6] * mat2[3] + mat1[7] * mat2[4] + mat1[8] * mat2[5],
        mat1[6] * mat2[6] + mat1[7] * mat2[7] + mat1[8] * mat2[8],
    ]
}

// ------------------------------ 4D / quaternion vector operations ------------------------------

/// Set a 4D vector to zero (`mju_zero4`).
#[inline]
pub fn zero4(res: &mut [Real; 4]) {
    *res = [0.0, 0.0, 0.0, 0.0];
}

/// Set a 4D quaternion to the identity `[1, 0, 0, 0]` (`mju_unit4`).
#[inline]
pub fn unit4(res: &mut [Real; 4]) {
    *res = [1.0, 0.0, 0.0, 0.0];
}

/// Copy a 4D vector (`mju_copy4`).
#[inline]
pub fn copy4(res: &mut [Real; 4], data: &[Real; 4]) {
    *res = *data;
}

/// Normalize a 4D quaternion/vector in place (`mju_normalize4`), matching C's exact fast-path threshold.
#[inline]
pub fn normalize4(vec: &mut [Real; 4]) -> Real {
    let (v0, v1, v2, v3) = (vec[0], vec[1], vec[2], vec[3]);
    let norm2 = (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);

    if (norm2 - 1.0).abs() <= 1.5 * MJ_MINVAL {
        return norm2.sqrt();
    }
    let norm = norm2.sqrt();
    if norm < MJ_MINVAL {
        *vec = [1.0, 0.0, 0.0, 0.0];
    } else if (norm - 1.0).abs() > MJ_MINVAL {
        let inv = 1.0 / norm;
        vec[0] = v0 * inv;
        vec[1] = v1 * inv;
        vec[2] = v2 * inv;
        vec[3] = v3 * inv;
    }
    norm
}

// ------------------------------ N-D vector operations ------------------------------

/// Zero a slice (`mju_zero`).
#[inline]
pub fn zero(res: &mut [Real]) {
    res.fill(0.0);
}

/// Zero selected indices of `res` (`mju_zeroInd`).
#[inline]
#[allow(clippy::cast_sign_loss)]
pub fn zero_ind(res: &mut [Real], ind: &[i32]) {
    for &idx in ind {
        res[idx as usize] = 0.0;
    }
}

/// Fill a slice with `val` (`mju_fill`).
#[inline]
pub fn fill(res: &mut [Real], val: Real) {
    res.fill(val);
}

/// Copy `vec` into `res` (`mju_copy`).
#[inline]
pub fn copy(res: &mut [Real], vec: &[Real]) {
    let n = res.len().min(vec.len());
    res[..n].copy_from_slice(&vec[..n]);
}

/// Copy selected indices of `vec` into `res` (`mju_copyInd`).
#[inline]
#[allow(clippy::cast_sign_loss)]
pub fn copy_ind(res: &mut [Real], vec: &[Real], ind: &[i32]) {
    for &idx in ind {
        let k = idx as usize;
        res[k] = vec[k];
    }
}

/// Sum elements of `vec` with MuJoCo's 4-lane `(r0 + r2) + (r1 + r3)` reduction (`mju_sum`).
#[must_use]
pub fn sum(vec: &[Real]) -> Real {
    let n = vec.len();
    let mut i = 0;
    let mut r0: Real = 0.0;
    let mut r1: Real = 0.0;
    let mut r2: Real = 0.0;
    let mut r3: Real = 0.0;
    while i + 4 <= n {
        r0 += vec[i];
        r1 += vec[i + 1];
        r2 += vec[i + 2];
        r3 += vec[i + 3];
        i += 4;
    }
    let mut res = (r0 + r2) + (r1 + r3);
    while i < n {
        res += vec[i];
        i += 1;
    }
    res
}

/// L1 norm `sum(|vec|)` with MuJoCo's 4-lane reduction (`mju_L1`).
#[must_use]
pub fn l1(vec: &[Real]) -> Real {
    let n = vec.len();
    let mut i = 0;
    let mut r0: Real = 0.0;
    let mut r1: Real = 0.0;
    let mut r2: Real = 0.0;
    let mut r3: Real = 0.0;
    while i + 4 <= n {
        r0 += vec[i].abs();
        r1 += vec[i + 1].abs();
        r2 += vec[i + 2].abs();
        r3 += vec[i + 3].abs();
        i += 4;
    }
    let mut res = (r0 + r2) + (r1 + r3);
    while i < n {
        res += vec[i].abs();
        i += 1;
    }
    res
}

/// Write `res[..n] = vec[..n] * scl` (`mju_scl`).
#[inline]
pub fn scl(res: &mut [Real], vec: &[Real], scale: Real) {
    for (r, &v) in res.iter_mut().zip(vec.iter()) {
        *r = v * scale;
    }
}

/// Scale `res` in place by `scale` (`mju_scl(res, res, scale, n)`).
#[inline]
pub fn scl_in_place(res: &mut [Real], scale: Real) {
    for r in res {
        *r *= scale;
    }
}

/// Write `res = vec1 + vec2` (`mju_add`).
#[inline]
pub fn add(res: &mut [Real], vec1: &[Real], vec2: &[Real]) {
    for ((r, &a), &b) in res.iter_mut().zip(vec1.iter()).zip(vec2.iter()) {
        *r = a + b;
    }
}

/// Write `res = vec1 - vec2` (`mju_sub`).
#[inline]
pub fn sub(res: &mut [Real], vec1: &[Real], vec2: &[Real]) {
    for ((r, &a), &b) in res.iter_mut().zip(vec1.iter()).zip(vec2.iter()) {
        *r = a - b;
    }
}

/// Accumulate `res += vec` (`mju_addTo`).
#[inline]
pub fn add_to(res: &mut [Real], vec: &[Real]) {
    for (r, &v) in res.iter_mut().zip(vec.iter()) {
        *r += v;
    }
}

/// Accumulate `res -= vec` (`mju_subFrom`).
#[inline]
pub fn sub_from(res: &mut [Real], vec: &[Real]) {
    for (r, &v) in res.iter_mut().zip(vec.iter()) {
        *r -= v;
    }
}

/// Accumulate `res += vec * scale` (`mju_addToScl`).
#[inline]
pub fn add_to_scl(res: &mut [Real], vec: &[Real], scale: Real) {
    for (r, &v) in res.iter_mut().zip(vec.iter()) {
        *r += v * scale;
    }
}

/// Write `res = vec1 + vec2 * scale` (`mju_addScl`).
#[inline]
pub fn add_scl(res: &mut [Real], vec1: &[Real], vec2: &[Real], scale: Real) {
    for ((r, &a), &b) in res.iter_mut().zip(vec1.iter()).zip(vec2.iter()) {
        *r = a + b * scale;
    }
}

/// Update `res = res * scl1 + vec * scl2` (`mju_addToSclScl`).
#[inline]
pub fn add_to_scl_scl(res: &mut [Real], vec: &[Real], scl1: Real, scl2: Real) {
    for (r, &v) in res.iter_mut().zip(vec.iter()) {
        *r = (*r) * scl1 + v * scl2;
    }
}

/// Dot product `vec1 . vec2` matching MuJoCo's exact 4-lane `v4_sum` reduction order (`mju_dot`).
#[inline]
#[must_use]
pub fn dot(vec1: &[Real], vec2: &[Real]) -> Real {
    let n = vec1.len().min(vec2.len());
    let mut i = 0;
    let mut res: Real = 0.0;

    if n >= 4 {
        let mut s0 = vec1[0] * vec2[0];
        let mut s1 = vec1[1] * vec2[1];
        let mut s2 = vec1[2] * vec2[2];
        let mut s3 = vec1[3] * vec2[3];
        i = 4;
        while i + 4 <= n {
            s0 += vec1[i] * vec2[i];
            s1 += vec1[i + 1] * vec2[i + 1];
            s2 += vec1[i + 2] * vec2[i + 2];
            s3 += vec1[i + 3] * vec2[i + 3];
            i += 4;
        }
        res = (s0 + s2) + (s1 + s3);
    }

    match n - i {
        3 => res += (vec1[i] * vec2[i] + vec1[i + 1] * vec2[i + 1]) + vec1[i + 2] * vec2[i + 2],
        2 => res += vec1[i] * vec2[i] + vec1[i + 1] * vec2[i + 1],
        1 => res += vec1[i] * vec2[i],
        _ => {}
    }
    res
}

/// Euclidean norm of `vec` (`mju_norm`).
#[inline]
#[must_use]
pub fn norm(vec: &[Real]) -> Real {
    dot(vec, vec).sqrt()
}

/// Normalize `res` in place, returning its pre-normalization length (`mju_normalize`).
pub fn normalize(res: &mut [Real]) -> Real {
    if res.is_empty() {
        return 0.0;
    }
    let len = dot(res, res).sqrt();
    if len < MJ_MINVAL {
        res[0] = 1.0;
        res[1..].fill(0.0);
    } else {
        let inv = 1.0 / len;
        for slot in res {
            *slot *= inv;
        }
    }
    len
}

// ------------------------------ Dense matrix operations ------------------------------

/// Dense matrix-vector product `res = mat * vec` for `nr x nc` row-major `mat` (`mju_mulMatVec`).
pub fn mul_mat_vec(res: &mut [Real], mat: &[Real], vec: &[Real], nr: usize, nc: usize) {
    for (r, out) in res.iter_mut().take(nr).enumerate() {
        let row = &mat[r * nc..(r + 1) * nc];
        *out = dot(row, &vec[..nc]);
    }
}

/// Dense transposed matrix-vector product `res = mat^T * vec` for `nr x nc` row-major `mat` (`mju_mulMatTVec`).
pub fn mul_mat_t_vec(res: &mut [Real], mat: &[Real], vec: &[Real], nr: usize, nc: usize) {
    if nc == 0 {
        return;
    }
    res[..nc].fill(0.0);
    for (r, &v) in vec.iter().take(nr).enumerate() {
        if v != 0.0 {
            add_to_scl(&mut res[..nc], &mat[r * nc..(r + 1) * nc], v);
        }
    }
}

/// Bilinear form `vec1^T * mat * vec2` for `n x n` row-major `mat` (`mju_mulVecMatVec`).
#[must_use]
pub fn mul_vec_mat_vec(vec1: &[Real], mat: &[Real], vec2: &[Real], n: usize) -> Real {
    let mut res: Real = 0.0;
    for i in 0..n {
        res += vec1[i] * dot(&mat[i * n..(i + 1) * n], &vec2[..n]);
    }
    res
}

/// Transpose `nr x nc` row-major matrix `mat` into `nc x nr` `res` (`mju_transpose`).
pub fn transpose(res: &mut [Real], mat: &[Real], nr: usize, nc: usize) {
    for i in 0..nr {
        for j in 0..nc {
            res[j * nr + i] = mat[i * nc + j];
        }
    }
}

/// Symmetrize `n x n` matrix `res = 0.5 * (mat + mat^T)` (`mju_symmetrize`).
pub fn symmetrize(res: &mut [Real], mat: &[Real], n: usize) {
    for i in 0..n {
        res[i * (n + 1)] = mat[i * (n + 1)];
        for j in 0..i {
            let avg = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            res[i * n + j] = avg;
            res[j * n + i] = avg;
        }
    }
}

/// Set `n x n` matrix `mat` to the identity matrix (`mju_eye`).
pub fn eye(mat: &mut [Real], n: usize) {
    mat[..n * n].fill(0.0);
    for i in 0..n {
        mat[i * (n + 1)] = 1.0;
    }
}

/// Dense matrix product `res = mat1 * mat2` (`r1 x c1` times `c1 x c2`, `mju_mulMatMat`).
pub fn mul_mat_mat(
    res: &mut [Real],
    mat1: &[Real],
    mat2: &[Real],
    r1: usize,
    c1: usize,
    c2: usize,
) {
    res[..r1 * c2].fill(0.0);
    for i in 0..r1 {
        for k in 0..c1 {
            let tmp = mat1[i * c1 + k];
            if tmp != 0.0 {
                add_to_scl(
                    &mut res[i * c2..(i + 1) * c2],
                    &mat2[k * c2..(k + 1) * c2],
                    tmp,
                );
            }
        }
    }
}

/// Dense matrix product `res = mat1 * mat2^T` (`r1 x c1` times `(r2 x c1)^T`, `mju_mulMatMatT`).
pub fn mul_mat_mat_t(
    res: &mut [Real],
    mat1: &[Real],
    mat2: &[Real],
    r1: usize,
    c1: usize,
    r2: usize,
) {
    for i in 0..r1 {
        let row1 = &mat1[i * c1..(i + 1) * c1];
        for j in 0..r2 {
            let row2 = &mat2[j * c1..(j + 1) * c1];
            res[i * r2 + j] = dot(row1, row2);
        }
    }
}

/// Dense matrix product `res = mat1^T * mat2` (`(r1 x c1)^T` times `r1 x c2`, `mju_mulMatTMat`).
pub fn mul_mat_t_mat(
    res: &mut [Real],
    mat1: &[Real],
    mat2: &[Real],
    r1: usize,
    c1: usize,
    c2: usize,
) {
    res[..c1 * c2].fill(0.0);
    for i in 0..r1 {
        let row2 = &mat2[i * c2..(i + 1) * c2];
        for j in 0..c1 {
            let tmp = mat1[i * c1 + j];
            if tmp != 0.0 {
                add_to_scl(&mut res[j * c2..(j + 1) * c2], row2, tmp);
            }
        }
    }
}

/// Compute `res = mat^T * diag(diag) * mat` (`diag == None` computes `mat^T * mat`, `mju_sqrMatTD_impl`).
pub fn sqr_mat_td_impl(
    res: &mut [Real],
    mat: &[Real],
    diag: Option<&[Real]>,
    nr: usize,
    nc: usize,
    flg_upper: bool,
) {
    res[..nc * nc].fill(0.0);
    for j in 0..nr {
        let dj = diag.map_or(1.0, |d| d[j]);
        if dj != 0.0 {
            let mat_j = &mat[j * nc..(j + 1) * nc];
            for i in 0..nc {
                let tmp = mat_j[i];
                if tmp != 0.0 {
                    add_to_scl(&mut res[(i * nc)..=(i * nc + i)], &mat_j[..=i], tmp * dj);
                }
            }
        }
    }
    if flg_upper {
        for i in 0..nc {
            for j in (i + 1)..nc {
                res[i * nc + j] = res[j * nc + i];
            }
        }
    }
}

/// Compute symmetric `res = mat^T * diag(diag) * mat` (`mju_sqrMatTD`).
#[inline]
pub fn sqr_mat_td(res: &mut [Real], mat: &[Real], diag: Option<&[Real]>, nr: usize, nc: usize) {
    sqr_mat_td_impl(res, mat, diag, nr, nc, true);
}

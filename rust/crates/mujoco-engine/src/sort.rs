// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Deterministic tiled merge sort (`mjSORT`) and partial max-heap bottom-`k` selection
//! (`mjPARTIAL_SORT`) matching `src/engine/engine_sort.h`.

use core::cmp::Ordering;

/// Tile length for insertion-sorted base runs (`_mjRUNSIZE = 32`).
pub const MJ_SORT_RUNSIZE: usize = 32;

#[inline]
fn insertion_sort<T: Copy, F: FnMut(&T, &T) -> Ordering>(
    arr: &mut [T],
    start: usize,
    end: usize,
    cmp: &mut F,
) {
    let mut j = start + 1;
    while j < end {
        let tmp = arr[j];
        let mut i = j;
        while i > start && cmp(&arr[i - 1], &tmp) == Ordering::Greater {
            arr[i] = arr[i - 1];
            i -= 1;
        }
        arr[i] = tmp;
        j += 1;
    }
}

#[inline]
fn merge_runs<T: Copy, F: FnMut(&T, &T) -> Ordering>(
    src: &[T],
    dest: &mut [T],
    start: usize,
    mid: usize,
    end: usize,
    cmp: &mut F,
) {
    let mut i = start;
    let mut j = mid;
    let mut k = start;
    while i < mid && j < end {
        if cmp(&src[i], &src[j]) == Ordering::Greater {
            dest[k] = src[j];
            j += 1;
        } else {
            dest[k] = src[i];
            i += 1;
        }
        k += 1;
    }
    if i < mid {
        dest[k..k + (mid - i)].copy_from_slice(&src[i..mid]);
    } else if j < end {
        dest[k..k + (end - j)].copy_from_slice(&src[j..end]);
    }
}

/// Stable tiled merge sort (`mjSORT`) sorting `arr` in place using scratch buffer `buf`
/// (`buf.len() >= arr.len()`).
///
/// Preserves exact tie-breaking order of C MuJoCo's `mjSORT` macro (`_mjRUNSIZE = 32`).
///
/// # Panics
/// Panics if `buf.len() < arr.len()`.
pub fn mj_sort<T: Copy, F: FnMut(&T, &T) -> Ordering>(arr: &mut [T], buf: &mut [T], mut cmp: F) {
    let n = arr.len();
    if n <= 1 {
        return;
    }
    assert!(
        buf.len() >= n,
        "mj_sort scratch buffer ({}) smaller than input ({n})",
        buf.len()
    );
    let buf = &mut buf[..n];

    let mut start = 0;
    while start < n {
        let end = (start + MJ_SORT_RUNSIZE).min(n);
        insertion_sort(arr, start, end, &mut cmp);
        start += MJ_SORT_RUNSIZE;
    }

    let mut src_is_arr = true;
    let mut len = MJ_SORT_RUNSIZE;
    while len < n {
        let mut s = 0;
        while s < n {
            let mid = s + len;
            let end = (s + 2 * len).min(n);
            if src_is_arr {
                if mid < end {
                    merge_runs(arr, buf, s, mid, end, &mut cmp);
                } else {
                    buf[s..end].copy_from_slice(&arr[s..end]);
                }
            } else if mid < end {
                merge_runs(buf, arr, s, mid, end, &mut cmp);
            } else {
                arr[s..end].copy_from_slice(&buf[s..end]);
            }
            s += 2 * len;
        }
        src_is_arr = !src_is_arr;
        len *= 2;
    }

    if !src_is_arr {
        arr.copy_from_slice(buf);
    }
}

#[inline]
fn sift_down<T: Copy, F: FnMut(&T, &T) -> Ordering>(
    buf: &mut [T],
    start: usize,
    end: usize,
    cmp: &mut F,
) {
    let mut root = start;
    while 2 * root + 1 < end {
        let child = 2 * root + 1;
        let mut swap = root;
        if cmp(&buf[swap], &buf[child]) == Ordering::Less {
            swap = child;
        }
        if child + 1 < end && cmp(&buf[swap], &buf[child + 1]) == Ordering::Less {
            swap = child + 1;
        }
        if swap == root {
            break;
        }
        buf.swap(root, swap);
        root = swap;
    }
}

/// Select and sort the smallest `k` elements of `arr` into `arr[..k]` (`mjPARTIAL_SORT`) using
/// max-heap scratch `buf` (`buf.len() >= k`).
///
/// # Panics
/// Panics if `k > 0`, `arr.len() >= k`, and `buf.len() < k`.
pub fn mj_partial_sort<T: Copy, F: FnMut(&T, &T) -> Ordering>(
    arr: &mut [T],
    buf: &mut [T],
    k: usize,
    mut cmp: F,
) {
    let n = arr.len();
    if k == 0 || n < k {
        return;
    }
    assert!(
        buf.len() >= k,
        "mj_partial_sort scratch buffer ({}) smaller than k ({k})",
        buf.len()
    );
    let buf = &mut buf[..k];
    buf.copy_from_slice(&arr[..k]);

    if k >= 2 {
        let mut j = (k - 2) / 2;
        loop {
            sift_down(buf, j, k, &mut cmp);
            if j == 0 {
                break;
            }
            j -= 1;
        }
    }

    for item in &arr[k..n] {
        if cmp(item, &buf[0]) == Ordering::Less {
            buf[0] = *item;
            sift_down(buf, 0, k, &mut cmp);
        }
    }

    arr[..k].copy_from_slice(buf);
    insertion_sort(arr, 0, k, &mut cmp);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_is_stable_across_multiple_runs_and_partial_sort_selects_bottom_k() {
        let mut items: Vec<(i32, usize)> = (0..100_usize)
            .map(|i| (i32::try_from((i * 37 + 13) % 17).unwrap(), i))
            .collect();
        let mut expected = items.clone();
        expected.sort_by_key(|x| x.0);

        let mut scratch = vec![(0, 0); items.len()];
        mj_sort(&mut items, &mut scratch, |a, b| a.0.cmp(&b.0));
        assert_eq!(items, expected);

        let mut values: Vec<i32> = (0..50).map(|i| (i * 19 + 7) % 50).collect();
        let mut sorted = values.clone();
        sorted.sort_unstable();
        let mut heap = [0_i32; 9];
        mj_partial_sort(&mut values, &mut heap, 9, i32::cmp);
        assert_eq!(&values[..9], &sorted[..9]);
    }
}

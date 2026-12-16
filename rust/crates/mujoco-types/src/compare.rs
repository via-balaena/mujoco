// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Original pure-Rust implementation for the Pure-Rust MuJoCo workspace.
// Not affiliated with or endorsed by Google DeepMind.

//! Platform-aware floating-point parity comparison helpers for C-oracle differential tests.
//!
//! Enforces two invariants from the workspace testing rules:
//! 1. `NaN` values are **always** rejected (`!is_finite()` fails unless an explicit non-finite
//!    refusal path is being tested separately — two `NaN`s with identical bit payloads never
//!    silently pass a physics parity check).
//! 2. Exact IEEE-754 `to_bits()` comparison is gated to the reference host
//!    (`cfg!(all(target_os = "macos", target_arch = "aarch64"))`), falling back to a tight
//!    finite tolerance on Linux, Windows, and `x86_64` where FMA contraction or `libm` ULP rounding differs.

use core::fmt;

use crate::scalar::Real;

/// True when running on the reference bit-exactness host (`macos` + `aarch64`).
pub const IS_BITWISE_REFERENCE_HOST: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

/// Numerical tolerance used when non-reference hosts compare finite floating-point outputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// Absolute tolerance floor.
    pub abs: Real,
    /// Relative tolerance scaled by `max(|actual|, |expected|)`.
    pub rel: Real,
}

impl Tolerance {
    /// Default cross-platform parity tolerance (`1e-12` in `f64`, `1e-5` in `f32`).
    #[cfg(not(feature = "single-precision"))]
    pub const DEFAULT_CROSS_PLATFORM: Self = Self {
        abs: 1e-12,
        rel: 1e-12,
    };

    /// Default cross-platform parity tolerance (`1e-5` in `f32`).
    #[cfg(feature = "single-precision")]
    pub const DEFAULT_CROSS_PLATFORM: Self = Self {
        abs: 1e-5,
        rel: 1e-5,
    };

    /// Construct a custom `(abs, rel)` tolerance.
    pub const fn new(abs: Real, rel: Real) -> Self {
        Self { abs, rel }
    }
}

/// Comparison policy for differential tests against the C MuJoCo 4.1.1 oracle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParityMode {
    /// Exact `to_bits()` match on `macos-aarch64`, finite `fallback` tolerance elsewhere.
    BitwiseOnReferenceHost {
        /// Tolerance used on non-`macos-aarch64` targets.
        fallback: Tolerance,
    },
    /// Finite tolerance comparison on all platforms.
    WithinTolerance(Tolerance),
}

impl Default for ParityMode {
    fn default() -> Self {
        Self::BitwiseOnReferenceHost {
            fallback: Tolerance::DEFAULT_CROSS_PLATFORM,
        }
    }
}

/// Detailed mismatch diagnostic returned when [`compare_real`] or [`compare_real_slice`] fails.
#[derive(Clone, Debug, PartialEq)]
pub struct ParityMismatch {
    /// Field or array label.
    pub field: String,
    /// Element index (`0` for scalars).
    pub index: usize,
    /// Value produced by pure-Rust MuJoCo.
    pub actual: Real,
    /// Value produced by the C MuJoCo oracle.
    pub expected: Real,
    /// Human-readable failure reason.
    pub reason: &'static str,
}

impl fmt::Display for ParityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}[{}]: {} (rust = {:?} [0x{:x}], c_oracle = {:?} [0x{:x}])",
            self.field,
            self.index,
            self.reason,
            self.actual,
            self.actual.to_bits(),
            self.expected,
            self.expected.to_bits(),
        )
    }
}

impl std::error::Error for ParityMismatch {}

/// Compare a single scalar `actual` (Rust) against `expected` (C oracle) under `mode`.
///
/// # Errors
/// Returns [`ParityMismatch`] if either value is non-finite (`NaN` / `±Inf`) or if the values
/// differ under `mode`.
pub fn compare_real(
    field: &str,
    index: usize,
    actual: Real,
    expected: Real,
    mode: ParityMode,
) -> Result<(), ParityMismatch> {
    if !actual.is_finite() || !expected.is_finite() {
        return Err(ParityMismatch {
            field: field.to_owned(),
            index,
            actual,
            expected,
            reason: "non-finite value (NaN or Inf rejected)",
        });
    }

    match mode {
        ParityMode::BitwiseOnReferenceHost { fallback } => {
            if IS_BITWISE_REFERENCE_HOST {
                if actual.to_bits() != expected.to_bits() {
                    return Err(ParityMismatch {
                        field: field.to_owned(),
                        index,
                        actual,
                        expected,
                        reason: "IEEE-754 bit mismatch on reference host (macos-aarch64)",
                    });
                }
            } else {
                check_tolerance(field, index, actual, expected, fallback)?;
            }
        }
        ParityMode::WithinTolerance(tol) => {
            check_tolerance(field, index, actual, expected, tol)?;
        }
    }
    Ok(())
}

/// Compare two equal-length slices element-by-element under `mode`.
///
/// # Errors
/// Returns [`ParityMismatch`] on length mismatch, any non-finite element, or the first element
/// exceeding `mode`.
pub fn compare_real_slice(
    field: &str,
    actual: &[Real],
    expected: &[Real],
    mode: ParityMode,
) -> Result<(), ParityMismatch> {
    if actual.len() != expected.len() {
        #[allow(clippy::cast_precision_loss)]
        return Err(ParityMismatch {
            field: field.to_owned(),
            index: actual.len().min(expected.len()),
            actual: actual.len() as Real,
            expected: expected.len() as Real,
            reason: "slice length mismatch",
        });
    }
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        compare_real(field, i, a, e, mode)?;
    }
    Ok(())
}

fn check_tolerance(
    field: &str,
    index: usize,
    actual: Real,
    expected: Real,
    tol: Tolerance,
) -> Result<(), ParityMismatch> {
    let diff = (actual - expected).abs();
    let scale = actual.abs().max(expected.abs());
    let limit = tol.abs + tol.rel * scale;
    if diff > limit {
        return Err(ParityMismatch {
            field: field.to_owned(),
            index,
            actual,
            expected,
            reason: "difference exceeds tolerance",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_identical_nan_payloads_and_infinities() {
        let nan = Real::NAN;
        assert_eq!(nan.to_bits(), nan.to_bits());
        let err = compare_real("qpos", 0, nan, nan, ParityMode::default())
            .expect_err("identical NaNs must never pass parity");
        assert_eq!(err.reason, "non-finite value (NaN or Inf rejected)");

        let inf_err = compare_real(
            "qvel",
            1,
            Real::INFINITY,
            Real::INFINITY,
            ParityMode::WithinTolerance(Tolerance::DEFAULT_CROSS_PLATFORM),
        )
        .expect_err("infinities must fail finite parity");
        assert_eq!(inf_err.reason, "non-finite value (NaN or Inf rejected)");
    }

    #[test]
    fn signed_zero_and_ulp_behavior_matches_mode() {
        // +0.0 vs -0.0 have different sign bits: bitwise mode catches it on macos-aarch64,
        // tolerance mode treats 0.0 == -0.0 within tolerance.
        let tol_mode = ParityMode::WithinTolerance(Tolerance::new(1e-15 as Real, 0.0));
        compare_real("qacc", 0, 0.0, -0.0, tol_mode).expect("+0 and -0 match within tolerance");

        if IS_BITWISE_REFERENCE_HOST {
            assert!(
                compare_real("qacc", 0, 0.0, -0.0, ParityMode::default()).is_err(),
                "bitwise mode on macos-aarch64 must distinguish +0.0 and -0.0 bits"
            );
        }
    }
}

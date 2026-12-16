// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Precision type aliases (`mjtNum` -> [`Real`]) and global MuJoCo 4.1.1 constants.

/// Floating-point scalar matching MuJoCo's `mjtNum` (`f64` by default, `f32` with `single-precision`).
#[cfg(not(feature = "single-precision"))]
pub type Real = f64;

/// Floating-point scalar matching MuJoCo's `mjtNum` (`f32` when `single-precision` is enabled).
#[cfg(feature = "single-precision")]
pub type Real = f32;

/// Signed 64-bit buffer size matching MuJoCo's `mjtSize` (`int64_t`).
pub type MjSize = i64;

/// Unsigned byte matching MuJoCo's `mjtByte` (`unsigned char`).
pub type MjByte = u8;

/// MuJoCo header version integer (`4.1.1` -> `4_001_001`, matching `mjVERSION_HEADER`).
pub const MJ_VERSION_HEADER: i32 = 4_001_001;

/// MuJoCo semantic version string corresponding to [`MJ_VERSION_HEADER`].
pub const MJ_VERSION_STRING: &str = "4.1.1";

/// Minimum value allowed in any denominator (`mjMINVAL`).
pub const MJ_MINVAL: Real = 1e-15;

/// Maximum magnitude allowed in `qpos`, `qvel`, and `qacc` before divergence reset (`mjMAXVAL`).
pub const MJ_MAXVAL: Real = 1e10;

/// Ratio of circumference to diameter (`mjPI`, IEEE-754 identical to `3.14159265358979323846`).
#[cfg(not(feature = "single-precision"))]
pub const MJ_PI: Real = core::f64::consts::PI;

/// Ratio of circumference to diameter (`mjPI` in single precision).
#[cfg(feature = "single-precision")]
pub const MJ_PI: Real = core::f32::consts::PI;

/// Minimum friction coefficient (`mjMINMU`).
pub const MJ_MINMU: Real = 1e-5;

/// Minimum constraint impedance (`mjMINIMP`).
pub const MJ_MINIMP: Real = 1e-4;

/// Maximum constraint impedance (`mjMAXIMP`).
pub const MJ_MAXIMP: Real = 0.9999;

/// Maximum number of contacts emitted per geom pair (`mjMAXCONPAIR`).
pub const MJ_MAXCONPAIR: usize = 50;

/// Maximum bounding-volume hierarchy tree depth (`mjMAXTREEDEPTH`).
pub const MJ_MAXTREEDEPTH: usize = 50;

/// Maximum number of flex interpolation nodes (`mjMAXFLEXNODES`).
pub const MJ_MAXFLEXNODES: usize = 27;

/// Minimum awake timesteps before a tree can transition to sleep (`mjMINAWAKE`).
pub const MJ_MINAWAKE: i32 = 10;

/// Number of `eq_data` entries per equality constraint (`mjNEQDATA`).
pub const MJ_NEQDATA: usize = 12;

/// Number of actuator dynamics parameters (`mjNDYN`).
pub const MJ_NDYN: usize = 10;

/// Number of actuator gain parameters (`mjNGAIN`).
pub const MJ_NGAIN: usize = 10;

/// Number of actuator bias parameters (`mjNBIAS`).
pub const MJ_NBIAS: usize = 10;

/// Number of fluid interaction parameters per geom (`mjNFLUID`).
pub const MJ_NFLUID: usize = 12;

/// Number of solver reference parameters (`mjNREF`).
pub const MJ_NREF: usize = 2;

/// Number of solver impedance parameters (`mjNIMP`).
pub const MJ_NIMP: usize = 5;

/// Number of higher-order polynomial pair entries (`mjNPOLY`).
pub const MJ_NPOLY: usize = 2;

/// Maximum number of `polycoef` values in strict MuJoCo 4.1+ mode (`1 + 2 * mjNPOLY` = 5, degree <= 4).
pub const MJ_MAX_POLYCOEF: usize = 1 + 2 * MJ_NPOLY;

/// Maximum number of joint `polycoef` values when opt-in `extensions` is active (degree <= 10).
#[cfg(feature = "extensions")]
pub const MJ_EXT_MAX_POLYCOEF: usize = 11;

/// Number of sensor parameters (`mjNSENS`).
pub const MJ_NSENS: usize = 3;

/// Number of camera distortion coefficients (`mjNDISTCOEF`).
pub const MJ_NDISTCOEF: usize = 8;

/// Size of one `MjData::solver` diagnostic array (`mjNSOLVER`).
pub const MJ_NSOLVER: usize = 200;

/// Number of `MjData::solver` island diagnostic slots (`mjNISLAND`).
pub const MJ_NISLAND: usize = 20;

/// Widening conversion from [`Real`] to `f64` that compiles warning-free under both `f64` and `single-precision`.
#[inline]
#[must_use]
#[allow(clippy::cast_lossless, clippy::unnecessary_cast)]
pub const fn real_to_f64(x: Real) -> f64 {
    x as f64
}

/// Conversion from `f64` to [`Real`] that compiles warning-free under both `f64` and `single-precision`.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::unnecessary_cast)]
pub const fn f64_to_real(x: f64) -> Real {
    x as Real
}

/// Conversion from `i32` to [`Real`] that compiles warning-free under both `f64` and `single-precision`.
#[inline]
#[must_use]
#[allow(clippy::cast_lossless, clippy::cast_precision_loss)]
pub const fn i32_to_real(x: i32) -> Real {
    x as Real
}

/// Conversion from `usize` to [`Real`] that compiles warning-free under both `f64` and `single-precision`.
#[inline]
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub const fn usize_to_real(x: usize) -> Real {
    x as Real
}

#[cfg(test)]
mod tests {
    use super::{MJ_MAX_POLYCOEF, MJ_PI, MJ_VERSION_HEADER, MJ_VERSION_STRING};

    #[test]
    #[allow(clippy::approx_constant, clippy::excessive_precision)]
    fn mj_pi_matches_c_header_literal_bits() {
        #[cfg(not(feature = "single-precision"))]
        assert_eq!(MJ_PI.to_bits(), 3.141_592_653_589_793_238_46_f64.to_bits());

        #[cfg(feature = "single-precision")]
        assert_eq!(MJ_PI.to_bits(), 3.141_592_653_589_793_238_46_f32.to_bits());
    }

    #[test]
    fn version_and_polycoef_constants_match_4_1_1() {
        assert_eq!(MJ_VERSION_HEADER, 4_001_001);
        assert_eq!(MJ_VERSION_STRING, "4.1.1");
        assert_eq!(MJ_MAX_POLYCOEF, 5);
    }
}

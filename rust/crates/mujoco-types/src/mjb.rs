// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure safe-Rust `.mjb` binary model reader, writer, byte-size calculator, and reference validator (`engine_io.c`).

use core::fmt;
use core::mem::size_of;

use crate::enums::{FricMix, JointType, SolMix};
use crate::model::{MjModel, MjModelSizes, ModelLayoutError};
use crate::options::{
    MjOption, MjStatistic, MjVisual, MjVisualGlobal, MjVisualHeadlight, MjVisualMap,
    MjVisualQuality, MjVisualRgba, MjVisualScale,
};
use crate::scalar::{MJ_VERSION_HEADER, MjSize, Real};
use crate::xmacro::{MJMODEL_NPTR, MJMODEL_NSIZE};

/// Magic integer at byte offset 0 of every MuJoCo `.mjb` binary model (`ID = 54321`).
pub const MJB_HEADER_ID: i32 = 54321;

/// Number of 32-bit integers in the `.mjb` file header (`NHEADER = 5`).
pub const MJB_NHEADER: usize = 5;

/// Error returned when loading or validating a binary `.mjb` model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MjbError {
    /// Buffer ended before the 20-byte header or an array payload finished.
    UnexpectedEof {
        /// Stage or field being decoded when bytes ran out.
        context: &'static str,
    },
    /// First 4 bytes did not equal [`MJB_HEADER_ID`] (`54321`).
    BadMagic {
        /// Observed 32-bit integer.
        found: i32,
    },
    /// Floating-point scalar byte width in file differed from `size_of::<Real>()`.
    PrecisionMismatch {
        /// `sizeof(Real)` compiled into this Rust crate (`8` or `4`).
        expected: i32,
        /// `sizeof(mjtNum)` recorded in the `.mjb` header.
        found: i32,
    },
    /// Count of `MjSize` fields in header differed from [`MJMODEL_NSIZE`] (`100`).
    SizeCountMismatch {
        /// Expected count (`100`).
        expected: i32,
        /// Header count.
        found: i32,
    },
    /// MuJoCo header version differed from [`MJ_VERSION_HEADER`] (`4_001_001`).
    VersionMismatch {
        /// Expected MuJoCo version integer.
        expected: i32,
        /// Header version integer.
        found: i32,
    },
    /// Count of `MjModel` pointer arrays in header differed from [`MJMODEL_NPTR`] (`497`).
    PointerCountMismatch {
        /// Expected pointer count (`497`).
        expected: i32,
        /// Header pointer count.
        found: i32,
    },
    /// Model dimension or computed buffer size failed validation.
    InvalidLayout(ModelLayoutError),
    /// Buffer contained unconsumed trailing bytes after all 497 arrays.
    TrailingBytes {
        /// Number of extra bytes at the end of the buffer.
        remaining: usize,
    },
    /// An index, address range, or enum field failed `mj_validateReferences`.
    InvalidReference {
        /// Diagnostic description of the out-of-bounds reference.
        reason: String,
    },
}

impl fmt::Display for MjbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnexpectedEof { context } => {
                write!(f, "truncated `.mjb` buffer while reading `{context}`")
            }
            Self::BadMagic { found } => {
                write!(
                    f,
                    "missing `.mjb` header ID (expected {MJB_HEADER_ID}, got {found})"
                )
            }
            Self::PrecisionMismatch { expected, found } => write!(
                f,
                "`.mjb` precision mismatch: crate uses {expected}-byte `Real`, file uses {found}-byte `mjtNum`"
            ),
            Self::SizeCountMismatch { expected, found } => write!(
                f,
                "`.mjb` `mjModel` size count mismatch (expected {expected}, got {found})"
            ),
            Self::VersionMismatch { expected, found } => write!(
                f,
                "`.mjb` MuJoCo version mismatch (expected {expected}, got {found})"
            ),
            Self::PointerCountMismatch { expected, found } => write!(
                f,
                "`.mjb` `mjModel` pointer count mismatch (expected {expected}, got {found})"
            ),
            Self::InvalidLayout(ref err) => Display::fmt(err, f),
            Self::TrailingBytes { remaining } => {
                write!(f, "`.mjb` buffer has {remaining} unexpected trailing bytes")
            }
            Self::InvalidReference { ref reason } => write!(f, "invalid model reference: {reason}"),
        }
    }
}

use core::fmt::Display;
impl std::error::Error for MjbError {}

impl From<ModelLayoutError> for MjbError {
    fn from(value: ModelLayoutError) -> Self {
        Self::InvalidLayout(value)
    }
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    #[inline]
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    fn take(&mut self, n: usize, context: &'static str) -> Result<&'a [u8], MjbError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(MjbError::UnexpectedEof { context })?;
        if end > self.buf.len() {
            return Err(MjbError::UnexpectedEof { context });
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self, context: &'static str) -> Result<u8, MjbError> {
        Ok(self.take(1, context)?[0])
    }

    #[inline]
    fn read_bool(&mut self, context: &'static str) -> Result<bool, MjbError> {
        Ok(self.read_u8(context)? != 0)
    }

    #[inline]
    fn read_i32(&mut self, context: &'static str) -> Result<i32, MjbError> {
        let b: [u8; 4] = self.take(4, context)?.try_into().expect("4-byte slice");
        Ok(i32::from_le_bytes(b))
    }

    #[inline]
    fn read_i64(&mut self, context: &'static str) -> Result<i64, MjbError> {
        let b: [u8; 8] = self.take(8, context)?.try_into().expect("8-byte slice");
        Ok(i64::from_le_bytes(b))
    }

    #[inline]
    fn read_f32(&mut self, context: &'static str) -> Result<f32, MjbError> {
        let b: [u8; 4] = self.take(4, context)?.try_into().expect("4-byte slice");
        Ok(f32::from_le_bytes(b))
    }

    #[inline]
    fn read_real(&mut self, context: &'static str) -> Result<Real, MjbError> {
        #[cfg(not(feature = "single-precision"))]
        {
            let b: [u8; 8] = self.take(8, context)?.try_into().expect("8-byte slice");
            Ok(f64::from_le_bytes(b))
        }
        #[cfg(feature = "single-precision")]
        {
            let b: [u8; 4] = self.take(4, context)?.try_into().expect("4-byte slice");
            Ok(f32::from_le_bytes(b))
        }
    }

    #[inline]
    fn read_f32_array<const N: usize>(
        &mut self,
        context: &'static str,
    ) -> Result<[f32; N], MjbError> {
        let mut out = [0.0_f32; N];
        for slot in &mut out {
            *slot = self.read_f32(context)?;
        }
        Ok(out)
    }

    #[inline]
    fn read_real_array<const N: usize>(
        &mut self,
        context: &'static str,
    ) -> Result<[Real; N], MjbError> {
        let mut out = [0.0 as Real; N];
        for slot in &mut out {
            *slot = self.read_real(context)?;
        }
        Ok(out)
    }
}

#[inline]
fn write_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_real(out: &mut Vec<u8>, v: Real) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn decode_option(r: &mut ByteReader<'_>) -> Result<MjOption, MjbError> {
    let ctx = "opt";
    let opt = MjOption {
        timestep: r.read_real(ctx)?,
        impratio: r.read_real(ctx)?,
        tolerance: r.read_real(ctx)?,
        ls_tolerance: r.read_real(ctx)?,
        noslip_tolerance: r.read_real(ctx)?,
        ccd_tolerance: r.read_real(ctx)?,
        sleep_tolerance: r.read_real(ctx)?,
        gravity: r.read_real_array(ctx)?,
        wind: r.read_real_array(ctx)?,
        magnetic: r.read_real_array(ctx)?,
        density: r.read_real(ctx)?,
        viscosity: r.read_real(ctx)?,
        o_margin: r.read_real(ctx)?,
        o_solref: r.read_real_array(ctx)?,
        o_solimp: r.read_real_array(ctx)?,
        o_friction: r.read_real_array(ctx)?,
        integrator: r.read_i32(ctx)?,
        cone: r.read_i32(ctx)?,
        jacobian: r.read_i32(ctx)?,
        solver: r.read_i32(ctx)?,
        iterations: r.read_i32(ctx)?,
        ls_iterations: r.read_i32(ctx)?,
        noslip_iterations: r.read_i32(ctx)?,
        ccd_iterations: r.read_i32(ctx)?,
        disableflags: r.read_i32(ctx)?,
        enableflags: r.read_i32(ctx)?,
        disableactuator: r.read_i32(ctx)?,
        sdf_initpoints: r.read_i32(ctx)?,
        sdf_iterations: r.read_i32(ctx)?,
        fricmix: r.read_i32(ctx)?,
        solmix: r.read_i32(ctx)?,
    };
    if size_of::<Real>() == 8 {
        // Skip 4-byte trailing `#[repr(C)]` struct padding on 8-byte-aligned `mjOption`.
        let _ = r.take(4, "opt_padding")?;
    }
    Ok(opt)
}

fn encode_option(out: &mut Vec<u8>, opt: &MjOption) {
    write_real(out, opt.timestep);
    write_real(out, opt.impratio);
    write_real(out, opt.tolerance);
    write_real(out, opt.ls_tolerance);
    write_real(out, opt.noslip_tolerance);
    write_real(out, opt.ccd_tolerance);
    write_real(out, opt.sleep_tolerance);
    for &v in &opt.gravity {
        write_real(out, v);
    }
    for &v in &opt.wind {
        write_real(out, v);
    }
    for &v in &opt.magnetic {
        write_real(out, v);
    }
    write_real(out, opt.density);
    write_real(out, opt.viscosity);
    write_real(out, opt.o_margin);
    for &v in &opt.o_solref {
        write_real(out, v);
    }
    for &v in &opt.o_solimp {
        write_real(out, v);
    }
    for &v in &opt.o_friction {
        write_real(out, v);
    }
    write_i32(out, opt.integrator);
    write_i32(out, opt.cone);
    write_i32(out, opt.jacobian);
    write_i32(out, opt.solver);
    write_i32(out, opt.iterations);
    write_i32(out, opt.ls_iterations);
    write_i32(out, opt.noslip_iterations);
    write_i32(out, opt.ccd_iterations);
    write_i32(out, opt.disableflags);
    write_i32(out, opt.enableflags);
    write_i32(out, opt.disableactuator);
    write_i32(out, opt.sdf_initpoints);
    write_i32(out, opt.sdf_iterations);
    write_i32(out, opt.fricmix);
    write_i32(out, opt.solmix);
    if size_of::<Real>() == 8 {
        out.extend_from_slice(&[0_u8; 4]);
    }
}

fn decode_visual(r: &mut ByteReader<'_>) -> Result<MjVisual, MjbError> {
    let ctx = "vis";
    Ok(MjVisual {
        global: MjVisualGlobal {
            cameraid: r.read_i32(ctx)?,
            orthographic: r.read_i32(ctx)?,
            fovy: r.read_f32(ctx)?,
            ipd: r.read_f32(ctx)?,
            azimuth: r.read_f32(ctx)?,
            elevation: r.read_f32(ctx)?,
            linewidth: r.read_f32(ctx)?,
            glow: r.read_f32(ctx)?,
            realtime: r.read_f32(ctx)?,
            offwidth: r.read_i32(ctx)?,
            offheight: r.read_i32(ctx)?,
            ellipsoidinertia: r.read_i32(ctx)?,
            bvactive: r.read_i32(ctx)?,
        },
        quality: MjVisualQuality {
            shadowsize: r.read_i32(ctx)?,
            offsamples: r.read_i32(ctx)?,
            numslices: r.read_i32(ctx)?,
            numstacks: r.read_i32(ctx)?,
            numquads: r.read_i32(ctx)?,
        },
        headlight: MjVisualHeadlight {
            ambient: r.read_f32_array(ctx)?,
            diffuse: r.read_f32_array(ctx)?,
            specular: r.read_f32_array(ctx)?,
            active: r.read_i32(ctx)?,
        },
        map: MjVisualMap {
            stiffness: r.read_f32(ctx)?,
            stiffnessrot: r.read_f32(ctx)?,
            force: r.read_f32(ctx)?,
            torque: r.read_f32(ctx)?,
            alpha: r.read_f32(ctx)?,
            fogstart: r.read_f32(ctx)?,
            fogend: r.read_f32(ctx)?,
            znear: r.read_f32(ctx)?,
            zfar: r.read_f32(ctx)?,
            haze: r.read_f32(ctx)?,
            shadowclip: r.read_f32(ctx)?,
            shadowscale: r.read_f32(ctx)?,
            actuatortendon: r.read_f32(ctx)?,
        },
        scale: MjVisualScale {
            forcewidth: r.read_f32(ctx)?,
            contactwidth: r.read_f32(ctx)?,
            contactheight: r.read_f32(ctx)?,
            connect: r.read_f32(ctx)?,
            com: r.read_f32(ctx)?,
            camera: r.read_f32(ctx)?,
            light: r.read_f32(ctx)?,
            selectpoint: r.read_f32(ctx)?,
            jointlength: r.read_f32(ctx)?,
            jointwidth: r.read_f32(ctx)?,
            actuatorlength: r.read_f32(ctx)?,
            actuatorwidth: r.read_f32(ctx)?,
            framelength: r.read_f32(ctx)?,
            framewidth: r.read_f32(ctx)?,
            constraint: r.read_f32(ctx)?,
            slidercrank: r.read_f32(ctx)?,
            frustum: r.read_f32(ctx)?,
        },
        rgba: MjVisualRgba {
            fog: r.read_f32_array(ctx)?,
            haze: r.read_f32_array(ctx)?,
            force: r.read_f32_array(ctx)?,
            inertia: r.read_f32_array(ctx)?,
            joint: r.read_f32_array(ctx)?,
            actuator: r.read_f32_array(ctx)?,
            actuatornegative: r.read_f32_array(ctx)?,
            actuatorpositive: r.read_f32_array(ctx)?,
            com: r.read_f32_array(ctx)?,
            camera: r.read_f32_array(ctx)?,
            light: r.read_f32_array(ctx)?,
            selectpoint: r.read_f32_array(ctx)?,
            connect: r.read_f32_array(ctx)?,
            contactpoint: r.read_f32_array(ctx)?,
            contactforce: r.read_f32_array(ctx)?,
            contactfriction: r.read_f32_array(ctx)?,
            contacttorque: r.read_f32_array(ctx)?,
            contactgap: r.read_f32_array(ctx)?,
            rangefinder: r.read_f32_array(ctx)?,
            constraint: r.read_f32_array(ctx)?,
            slidercrank: r.read_f32_array(ctx)?,
            crankbroken: r.read_f32_array(ctx)?,
            frustum: r.read_f32_array(ctx)?,
            bv: r.read_f32_array(ctx)?,
            bvactive: r.read_f32_array(ctx)?,
        },
    })
}

fn encode_visual(out: &mut Vec<u8>, vis: &MjVisual) {
    write_i32(out, vis.global.cameraid);
    write_i32(out, vis.global.orthographic);
    write_f32(out, vis.global.fovy);
    write_f32(out, vis.global.ipd);
    write_f32(out, vis.global.azimuth);
    write_f32(out, vis.global.elevation);
    write_f32(out, vis.global.linewidth);
    write_f32(out, vis.global.glow);
    write_f32(out, vis.global.realtime);
    write_i32(out, vis.global.offwidth);
    write_i32(out, vis.global.offheight);
    write_i32(out, vis.global.ellipsoidinertia);
    write_i32(out, vis.global.bvactive);

    write_i32(out, vis.quality.shadowsize);
    write_i32(out, vis.quality.offsamples);
    write_i32(out, vis.quality.numslices);
    write_i32(out, vis.quality.numstacks);
    write_i32(out, vis.quality.numquads);

    for &v in &vis.headlight.ambient {
        write_f32(out, v);
    }
    for &v in &vis.headlight.diffuse {
        write_f32(out, v);
    }
    for &v in &vis.headlight.specular {
        write_f32(out, v);
    }
    write_i32(out, vis.headlight.active);

    write_f32(out, vis.map.stiffness);
    write_f32(out, vis.map.stiffnessrot);
    write_f32(out, vis.map.force);
    write_f32(out, vis.map.torque);
    write_f32(out, vis.map.alpha);
    write_f32(out, vis.map.fogstart);
    write_f32(out, vis.map.fogend);
    write_f32(out, vis.map.znear);
    write_f32(out, vis.map.zfar);
    write_f32(out, vis.map.haze);
    write_f32(out, vis.map.shadowclip);
    write_f32(out, vis.map.shadowscale);
    write_f32(out, vis.map.actuatortendon);

    write_f32(out, vis.scale.forcewidth);
    write_f32(out, vis.scale.contactwidth);
    write_f32(out, vis.scale.contactheight);
    write_f32(out, vis.scale.connect);
    write_f32(out, vis.scale.com);
    write_f32(out, vis.scale.camera);
    write_f32(out, vis.scale.light);
    write_f32(out, vis.scale.selectpoint);
    write_f32(out, vis.scale.jointlength);
    write_f32(out, vis.scale.jointwidth);
    write_f32(out, vis.scale.actuatorlength);
    write_f32(out, vis.scale.actuatorwidth);
    write_f32(out, vis.scale.framelength);
    write_f32(out, vis.scale.framewidth);
    write_f32(out, vis.scale.constraint);
    write_f32(out, vis.scale.slidercrank);
    write_f32(out, vis.scale.frustum);

    let rgbas: [[f32; 4]; 25] = [
        vis.rgba.fog,
        vis.rgba.haze,
        vis.rgba.force,
        vis.rgba.inertia,
        vis.rgba.joint,
        vis.rgba.actuator,
        vis.rgba.actuatornegative,
        vis.rgba.actuatorpositive,
        vis.rgba.com,
        vis.rgba.camera,
        vis.rgba.light,
        vis.rgba.selectpoint,
        vis.rgba.connect,
        vis.rgba.contactpoint,
        vis.rgba.contactforce,
        vis.rgba.contactfriction,
        vis.rgba.contacttorque,
        vis.rgba.contactgap,
        vis.rgba.rangefinder,
        vis.rgba.constraint,
        vis.rgba.slidercrank,
        vis.rgba.crankbroken,
        vis.rgba.frustum,
        vis.rgba.bv,
        vis.rgba.bvactive,
    ];
    for color in rgbas {
        for c in color {
            write_f32(out, c);
        }
    }
}

fn decode_statistic(r: &mut ByteReader<'_>) -> Result<MjStatistic, MjbError> {
    let ctx = "stat";
    Ok(MjStatistic {
        meaninertia: r.read_real(ctx)?,
        meanmass: r.read_real(ctx)?,
        meansize: r.read_real(ctx)?,
        extent: r.read_real(ctx)?,
        center: r.read_real_array(ctx)?,
    })
}

fn encode_statistic(out: &mut Vec<u8>, stat: &MjStatistic) {
    write_real(out, stat.meaninertia);
    write_real(out, stat.meanmass);
    write_real(out, stat.meansize);
    write_real(out, stat.extent);
    for &v in &stat.center {
        write_real(out, v);
    }
}

macro_rules! read_typed_vec {
    ($r:expr, real, $vec:expr, $ctx:expr) => {
        for slot in &mut $vec {
            *slot = $r.read_real($ctx)?;
        }
    };
    ($r:expr, i32, $vec:expr, $ctx:expr) => {
        for slot in &mut $vec {
            *slot = $r.read_i32($ctx)?;
        }
    };
    ($r:expr, f32, $vec:expr, $ctx:expr) => {
        for slot in &mut $vec {
            *slot = $r.read_f32($ctx)?;
        }
    };
    ($r:expr, mjsize, $vec:expr, $ctx:expr) => {
        for slot in &mut $vec {
            *slot = $r.read_i64($ctx)?;
        }
    };
    ($r:expr, u8, $vec:expr, $ctx:expr) => {{
        let len = $vec.len();
        $vec.copy_from_slice($r.take(len, $ctx)?);
    }};
    ($r:expr, char, $vec:expr, $ctx:expr) => {{
        let len = $vec.len();
        $vec.copy_from_slice($r.take(len, $ctx)?);
    }};
    ($r:expr, bool, $vec:expr, $ctx:expr) => {{
        let raw = $r.take($vec.len(), $ctx)?;
        for (slot, &b) in $vec.iter_mut().zip(raw.iter()) {
            *slot = b != 0;
        }
    }};
}

macro_rules! write_typed_vec {
    ($out:expr, real, $vec:expr) => {
        for &v in &$vec {
            write_real($out, v);
        }
    };
    ($out:expr, i32, $vec:expr) => {
        for &v in &$vec {
            write_i32($out, v);
        }
    };
    ($out:expr, f32, $vec:expr) => {
        for &v in &$vec {
            write_f32($out, v);
        }
    };
    ($out:expr, mjsize, $vec:expr) => {
        for &v in &$vec {
            write_i64($out, v);
        }
    };
    ($out:expr, u8, $vec:expr) => {
        $out.extend_from_slice(&$vec);
    };
    ($out:expr, char, $vec:expr) => {
        $out.extend_from_slice(&$vec);
    };
    ($out:expr, bool, $vec:expr) => {
        $out.extend($vec.iter().map(|&b| u8::from(b)));
    };
}

macro_rules! elem_byte_width {
    (real) => {
        size_of::<Real>()
    };
    (i32) => {
        4_usize
    };
    (f32) => {
        4_usize
    };
    (mjsize) => {
        8_usize
    };
    (u8) => {
        1_usize
    };
    (char) => {
        1_usize
    };
    (bool) => {
        1_usize
    };
}

macro_rules! impl_mjb_io {
    (
        $(
            $(#[$doc:meta])*
            ($rty:ty, $tag:ident, $field:ident, $nr:ident, $col_spec:tt),
        )+
    ) => {
        impl MjModel {
            /// Exact serialized `.mjb` byte length for this model (`mj_sizeModel`).
            #[must_use]
            pub fn size_mjb(&self) -> usize {
                let mut total: usize = MJB_NHEADER * size_of::<i32>()
                    + MJMODEL_NSIZE * size_of::<MjSize>()
                    + size_of::<MjOption>()
                    + size_of::<MjVisual>()
                    + size_of::<MjStatistic>()
                    + 3;
                $(
                    total += self.$field.len() * elem_byte_width!($tag);
                )+
                total
            }

            /// Serialize this [`MjModel`] into MuJoCo 4.1.1 `.mjb` binary bytes (`mj_saveModel`).
            #[must_use]
            pub fn to_mjb_bytes(&self) -> Vec<u8> {
                let expected_len = self.size_mjb();
                let mut out = Vec::with_capacity(expected_len);

                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let header: [i32; MJB_NHEADER] = [
                    MJB_HEADER_ID,
                    size_of::<Real>() as i32,
                    MJMODEL_NSIZE as i32,
                    MJ_VERSION_HEADER,
                    MJMODEL_NPTR as i32,
                ];
                for word in header {
                    write_i32(&mut out, word);
                }

                for sz in self.sizes().to_raw_array() {
                    write_i64(&mut out, sz);
                }

                encode_option(&mut out, &self.opt);
                encode_visual(&mut out, &self.vis);
                encode_statistic(&mut out, &self.stat);

                out.push(u8::from(self.flg_gravcomp));
                out.push(u8::from(self.flg_surfacevel));
                out.push(u8::from(self.flg_adhesion));

                $(
                    write_typed_vec!(&mut out, $tag, self.$field);
                )+

                debug_assert_eq!(out.len(), expected_len);
                out
            }

            /// Deserialize and validate a MuJoCo 4.1.1 `.mjb` binary buffer (`mj_loadModelBuffer`).
            ///
            /// # Errors
            /// Returns [`MjbError`] if the header, precision, version, array payload, or internal references are invalid.
            pub fn from_mjb_bytes(bytes: &[u8]) -> Result<Self, MjbError> {
                let mut r = ByteReader::new(bytes);

                let id = r.read_i32("header.id")?;
                if id != MJB_HEADER_ID {
                    return Err(MjbError::BadMagic { found: id });
                }

                let num_bytes = r.read_i32("header.num_size")?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let expected_num_bytes = size_of::<Real>() as i32;
                if num_bytes != expected_num_bytes {
                    return Err(MjbError::PrecisionMismatch {
                        expected: expected_num_bytes,
                        found: num_bytes,
                    });
                }

                let nsize = r.read_i32("header.nsize")?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let expected_nsize = MJMODEL_NSIZE as i32;
                if nsize != expected_nsize {
                    return Err(MjbError::SizeCountMismatch {
                        expected: expected_nsize,
                        found: nsize,
                    });
                }

                let version = r.read_i32("header.version")?;
                if version != MJ_VERSION_HEADER {
                    return Err(MjbError::VersionMismatch {
                        expected: MJ_VERSION_HEADER,
                        found: version,
                    });
                }

                let nptr = r.read_i32("header.nptr")?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let expected_nptr = MJMODEL_NPTR as i32;
                if nptr != expected_nptr {
                    return Err(MjbError::PointerCountMismatch {
                        expected: expected_nptr,
                        found: nptr,
                    });
                }

                let mut raw_sizes = [0_i64; MJMODEL_NSIZE];
                for slot in &mut raw_sizes {
                    *slot = r.read_i64("sizes")?;
                }
                let file_sizes = MjModelSizes::from_raw_array(&raw_sizes);

                let mut model = Self::make_from_sizes(&file_sizes)?;
                model.apply_runtime_sizes(&file_sizes)?;

                model.opt = decode_option(&mut r)?;
                model.vis = decode_visual(&mut r)?;
                model.stat = decode_statistic(&mut r)?;

                model.flg_gravcomp = r.read_bool("flg_gravcomp")?;
                model.flg_surfacevel = r.read_bool("flg_surfacevel")?;
                model.flg_adhesion = r.read_bool("flg_adhesion")?;

                $(
                    read_typed_vec!(r, $tag, model.$field, stringify!($field));
                )+

                if r.remaining() != 0 {
                    return Err(MjbError::TrailingBytes {
                        remaining: r.remaining(),
                    });
                }

                model.validate_references()?;
                Ok(model)
            }
        }
    };
}

crate::mjmodel_pointers!(impl_mjb_io);

impl MjModel {
    /// Validate internal model indices, CSR sparsity tables, and string buffers (`mj_validateReferences`).
    ///
    /// # Errors
    /// Returns [`MjbError::InvalidReference`] if any index, CSR span, or string terminator is invalid.
    #[allow(clippy::too_many_lines)]
    pub fn validate_references(&self) -> Result<(), MjbError> {
        let err = |msg: &str| -> MjbError {
            MjbError::InvalidReference {
                reason: msg.to_owned(),
            }
        };

        if FricMix::try_from(self.opt.fricmix).is_err() {
            return Err(err("opt.fricmix out of bounds"));
        }
        if SolMix::try_from(self.opt.solmix).is_err() {
            return Err(err("opt.solmix out of bounds"));
        }

        // Body tree invariants (`body 0` is world; every body `i > 0` has `0 <= parent < i`)
        #[allow(clippy::cast_possible_truncation)]
        let nbody = self.nbody as i32;
        #[allow(clippy::cast_possible_truncation)]
        let njnt = self.njnt as i32;
        #[allow(clippy::cast_possible_truncation)]
        let nv = self.nv as i32;
        #[allow(clippy::cast_possible_truncation)]
        let nq = self.nq as i32;
        #[allow(clippy::cast_possible_truncation)]
        let ngeom = self.ngeom as i32;
        #[allow(clippy::cast_possible_truncation)]
        let nsite = self.nsite as i32;
        #[allow(clippy::cast_possible_truncation)]
        let ntree = self.ntree as i32;
        #[allow(clippy::cast_possible_truncation)]
        let nmocap = self.nmocap as i32;

        for (i, &parent) in self.body_parentid.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let i_i32 = i as i32;
            if i == 0 {
                if parent != 0 {
                    return Err(err("world body_parentid[0] must equal 0"));
                }
            } else if parent < 0 || parent >= i_i32 {
                return Err(err("body_parentid out of topological range"));
            }

            let root = self.body_rootid[i];
            if root < 0 || root >= nbody {
                return Err(err("body_rootid out of bounds"));
            }
            let weld = self.body_weldid[i];
            if weld < 0 || weld >= nbody {
                return Err(err("body_weldid out of bounds"));
            }
            let mocap = self.body_mocapid[i];
            if mocap < -1 || mocap >= nmocap {
                return Err(err("body_mocapid out of bounds"));
            }
            let tree = self.body_treeid[i];
            if tree < -1 || tree >= ntree {
                return Err(err("body_treeid out of bounds"));
            }
        }

        // Joint references and coordinate ranges
        for (j, &raw_type) in self.jnt_type.iter().enumerate() {
            let jtype = JointType::try_from(raw_type).map_err(|_| err("invalid jnt_type"))?;
            let bid = self.jnt_bodyid[j];
            if bid < 0 || bid >= nbody {
                return Err(err("jnt_bodyid out of bounds"));
            }
            let qadr = self.jnt_qposadr[j];
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let jnq = jtype.nq() as i32;
            if qadr < 0 || qadr > nq - jnq {
                return Err(err("jnt_qposadr out of bounds"));
            }
            let dadr = self.jnt_dofadr[j];
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let jnv = jtype.nv() as i32;
            if dadr < 0 || dadr > nv - jnv {
                return Err(err("jnt_dofadr out of bounds"));
            }
        }

        // DoF parent & body references
        for (d, &bid) in self.dof_bodyid.iter().enumerate() {
            if bid < 0 || bid >= nbody {
                return Err(err("dof_bodyid out of bounds"));
            }
            let jid = self.dof_jntid[d];
            if jid < 0 || jid >= njnt {
                return Err(err("dof_jntid out of bounds"));
            }
            let par = self.dof_parentid[d];
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let d_i32 = d as i32;
            if par < -1 || par >= d_i32 {
                return Err(err("dof_parentid out of topological range"));
            }
        }

        // Geom, site, camera, light, pair, exclude references
        for &bid in &self.geom_bodyid {
            if bid < 0 || bid >= nbody {
                return Err(err("geom_bodyid out of bounds"));
            }
        }
        for &bid in &self.site_bodyid {
            if bid < 0 || bid >= nbody {
                return Err(err("site_bodyid out of bounds"));
            }
        }
        for (c, &bid) in self.cam_bodyid.iter().enumerate() {
            if bid < 0 || bid >= nbody {
                return Err(err("cam_bodyid out of bounds"));
            }
            let tbid = self.cam_targetbodyid[c];
            if tbid < -1 || tbid >= nbody {
                return Err(err("cam_targetbodyid out of bounds"));
            }
        }
        for (l, &bid) in self.light_bodyid.iter().enumerate() {
            if bid < 0 || bid >= nbody {
                return Err(err("light_bodyid out of bounds"));
            }
            let tbid = self.light_targetbodyid[l];
            if tbid < -1 || tbid >= nbody {
                return Err(err("light_targetbodyid out of bounds"));
            }
        }
        for p in 0..self.pair_geom1.len() {
            if self.pair_geom1[p] < 0
                || self.pair_geom1[p] >= ngeom
                || self.pair_geom2[p] < 0
                || self.pair_geom2[p] >= ngeom
            {
                return Err(err("pair_geom1/pair_geom2 out of bounds"));
            }
        }
        for &sig in &self.exclude_signature {
            let b1 = sig & 0xFFFF;
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
            let b2 = ((sig as u32) >> 16) as i32;
            if b1 < 0 || b1 >= nbody || b2 < 0 || b2 >= nbody {
                return Err(err("exclude_signature body id out of bounds"));
            }
        }
        let _ = nsite;

        // CSR sparsity consistency (`B`, `M`, `D`, and `checkDBSparse`)
        validate_csr_pattern(&self.B_rownnz, &self.B_rowadr, &self.B_colind, nv, "B")
            .map_err(err)?;
        validate_csr_pattern(&self.M_rownnz, &self.M_rowadr, &self.M_colind, nv, "M")
            .map_err(err)?;
        validate_csr_pattern(&self.D_rownnz, &self.D_rowadr, &self.D_colind, nv, "D")
            .map_err(err)?;

        for j in 0..self.dof_bodyid.len() {
            #[allow(clippy::cast_sign_loss)]
            let b = self.dof_bodyid[j] as usize;
            if self.D_rownnz[j] != self.B_rownnz[b] {
                return Err(err("D_rownnz and B_rownnz differ for dof body"));
            }
            #[allow(clippy::cast_sign_loss)]
            let nnz = self.D_rownnz[j] as usize;
            #[allow(clippy::cast_sign_loss)]
            let d_adr = self.D_rowadr[j] as usize;
            #[allow(clippy::cast_sign_loss)]
            let b_adr = self.B_rowadr[b] as usize;
            if self.D_colind[d_adr..d_adr + nnz] != self.B_colind[b_adr..b_adr + nnz] {
                return Err(err("D_colind and B_colind differ for dof body"));
            }
        }

        // String buffers must end with NUL when non-empty
        for (label, buf) in [
            ("names must be NUL-terminated", &self.names),
            ("paths must be NUL-terminated", &self.paths),
            ("text_data must be NUL-terminated", &self.text_data),
        ] {
            if let Some(&last) = buf.last()
                && last != 0
            {
                return Err(err(label));
            }
        }

        Ok(())
    }
}

fn validate_csr_pattern(
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    ncols: i32,
    _name: &'static str,
) -> Result<(), &'static str> {
    if rownnz.len() != rowadr.len() {
        return Err("CSR rownnz/rowadr length mismatch");
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let total_len = colind.len() as i32;
    for r in 0..rownnz.len() {
        let nnz = rownnz[r];
        let adr = rowadr[r];
        if nnz < 0 || adr < 0 || nnz > total_len || adr > total_len - nnz {
            return Err("CSR row range out of bounds");
        }
        #[allow(clippy::cast_sign_loss)]
        let slice = &colind[adr as usize..(adr + nnz) as usize];
        for &c in slice {
            if c < 0 || c >= ncols {
                return Err("CSR column index out of bounds");
            }
        }
    }
    Ok(())
}

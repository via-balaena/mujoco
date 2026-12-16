// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Texture, heightfield, and skin asset decoders and compilers (`mjCTexture`, `mjCHField`,
//! `mjCSkin`; `src/user/user_objects.cc` and `src/user/user_mesh.cc` port).
//!
//! Enforces `D-TEXTURE` 64-bit dimension overflow checks on programmatic texture buffers.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]

use core::fmt;

use mujoco_types::TextureType;

use crate::zlib_png::{DecodeError, DecodedPng, decode_png};

/// Procedural texture builtin kind mirroring `mjtBuiltin` (`include/mujoco/mjspec.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum BuiltinType {
    /// No builtin generator (`mjBUILTIN_NONE`).
    #[default]
    None = 0,
    /// Sigmoid gradient (`mjBUILTIN_GRADIENT`).
    Gradient = 1,
    /// 2x2 checkerboard (`mjBUILTIN_CHECKER`).
    Checker = 2,
    /// Flat solid color (`mjBUILTIN_FLAT`).
    Flat = 3,
}

/// Procedural texture mark overlay kind mirroring `mjtMark` (`include/mujoco/mjspec.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum MarkType {
    /// No mark (`mjMARK_NONE`).
    #[default]
    None = 0,
    /// Border edge outline (`mjMARK_EDGE`).
    Edge = 1,
    /// Center cross (`mjMARK_CROSS`).
    Cross = 2,
    /// Random dots (`mjMARK_RANDOM`).
    Random = 3,
}

/// `mjMINVAL` threshold (`1e-15`).
const MJ_MINVAL: f64 = 1e-15;
/// `mjEPS` threshold (`1e-6`).
const MJ_EPS: f64 = 1e-14;

/// Errors returned while decoding or compiling texture, heightfield, or skin assets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetError {
    /// PNG/zlib image decode failure.
    Png(DecodeError),
    /// Invalid file header, buffer length, or parameter value.
    InvalidData(String),
    /// Dimension arithmetic overflowed 32-bit MuJoCo limits (`D-TEXTURE` / `D-HFIELD-COUNTS`).
    SizeOverflow(String),
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Png(err) => write!(f, "PNG decode failed: {err}"),
            Self::InvalidData(msg) => write!(f, "invalid asset data: {msg}"),
            Self::SizeOverflow(msg) => write!(f, "asset size overflow: {msg}"),
        }
    }
}

impl std::error::Error for AssetError {}

impl From<DecodeError> for AssetError {
    fn from(err: DecodeError) -> Self {
        Self::Png(err)
    }
}

#[inline]
fn read_le_i32(bytes: &[u8], off: usize) -> Result<i32, AssetError> {
    let s = bytes
        .get(off..off + 4)
        .ok_or_else(|| AssetError::InvalidData("unexpected EOF reading i32".to_owned()))?;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_le_f32(bytes: &[u8], off: usize) -> Result<f32, AssetError> {
    let s = bytes
        .get(off..off + 4)
        .ok_or_else(|| AssetError::InvalidData("unexpected EOF reading f32".to_owned()))?;
    Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

// ------------------------------ Heightfields (`mjCHField`) ------------------------------

/// Input specification for compiling a heightfield (`mjCHField`).
#[derive(Clone, Debug)]
pub struct HFieldCompileInput {
    /// Heightfield half-sizes `[radius_x, radius_y, elevation_z, base_z]` (all must be `> 0`).
    pub size: [f64; 4],
    /// Explicit row count when supplying inline `userdata` (`>= 2`).
    pub nrow: i32,
    /// Explicit column count when supplying inline `userdata` (`>= 2`).
    pub ncol: i32,
    /// Optional inline elevation data (`nrow * ncol`).
    pub userdata: Vec<f32>,
    /// Optional raw file bytes (PNG or custom binary `.hfield`).
    pub file_bytes: Option<Vec<u8>>,
    /// Lowercase file extension (`.png` or empty/custom) when `file_bytes` is `Some`.
    pub file_ext_lower: String,
}

impl Default for HFieldCompileInput {
    fn default() -> Self {
        Self {
            size: [1.0, 1.0, 1.0, 0.1],
            nrow: 0,
            ncol: 0,
            userdata: Vec::new(),
            file_bytes: None,
            file_ext_lower: String::new(),
        }
    }
}

/// Compiled normalized heightfield ready to pack into `MjModel` (`hfield_*`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledHField {
    /// Row count (`hfield_nrow`).
    pub nrow: i32,
    /// Column count (`hfield_ncol`).
    pub ncol: i32,
    /// Half-sizes (`hfield_size`).
    pub size: [f64; 4],
    /// Normalized elevation values in `[0, 1]` (`nrow * ncol`).
    pub data: Vec<f32>,
}

/// Convert a [`DecodedPng`] pixel to an 8-bit grayscale byte matching `lodepng`'s `LCT_GREY`
/// (`rgba8ToPixel`: uses red channel `r`).
#[inline]
fn png_pixel_to_grey(img: &DecodedPng, px_idx: usize) -> u8 {
    let ch = usize::from(img.channels);
    match ch {
        1 => img.pixels[px_idx],
        3 | 4 => img.pixels[px_idx * ch],
        _ => 0,
    }
}

/// Decode a custom binary MuJoCo heightfield (`[nrow: i32, ncol: i32, f32; nrow*ncol]`).
///
/// # Errors
/// Returns [`AssetError`] if header dimensions or buffer size are invalid.
pub fn decode_hfield_custom(bytes: &[u8]) -> Result<(i32, i32, Vec<f32>), AssetError> {
    if bytes.len() < 8 {
        return Err(AssetError::InvalidData(
            "hfield binary buffer missing 8-byte header".to_owned(),
        ));
    }
    let nrow = read_le_i32(bytes, 0)?;
    let ncol = read_le_i32(bytes, 4)?;
    if nrow < 2 || ncol < 2 {
        return Err(AssetError::InvalidData(
            "hfield dimensions must be at least 2".to_owned(),
        ));
    }
    let npix_i64 = i64::from(nrow) * i64::from(ncol);
    if npix_i64 > i64::from(i32::MAX) {
        return Err(AssetError::SizeOverflow(
            "hfield nrow*ncol overflows i32".to_owned(),
        ));
    }
    let npix = npix_i64 as usize;
    let expected = npix
        .checked_mul(4)
        .and_then(|n| n.checked_add(8))
        .ok_or_else(|| AssetError::SizeOverflow("hfield byte count overflow".to_owned()))?;
    if bytes.len() != expected {
        return Err(AssetError::InvalidData(format!(
            "unexpected binary hfield size {} (expected {expected})",
            bytes.len()
        )));
    }
    let mut data = Vec::with_capacity(npix);
    for i in 0..npix {
        data.push(read_le_f32(bytes, 8 + 4 * i)?);
    }
    Ok((nrow, ncol, data))
}

/// Decode a PNG heightfield image with vertical row reversal (`mjCHField::LoadPNG`).
///
/// # Errors
/// Returns [`AssetError`] if PNG decoding fails or dimensions are `< 2` / overflow `i32`.
pub fn decode_hfield_png(bytes: &[u8]) -> Result<(i32, i32, Vec<f32>), AssetError> {
    let img = decode_png(bytes)?;
    let nrow_i64 = i64::from(img.height);
    let ncol_i64 = i64::from(img.width);
    if nrow_i64 < 2 || ncol_i64 < 2 {
        return Err(AssetError::InvalidData(
            "PNG hfield dimensions must be at least 2".to_owned(),
        ));
    }
    let npix_i64 = nrow_i64 * ncol_i64;
    if npix_i64 > i64::from(i32::MAX) {
        return Err(AssetError::SizeOverflow(
            "PNG hfield nrow*ncol overflows i32".to_owned(),
        ));
    }
    let nrow = nrow_i64 as usize;
    let ncol = ncol_i64 as usize;
    let mut data = Vec::with_capacity(nrow * ncol);
    for r in 0..nrow {
        let src_row = nrow - 1 - r;
        for c in 0..ncol {
            data.push(f32::from(png_pixel_to_grey(&img, src_row * ncol + c)));
        }
    }
    Ok((nrow as i32, ncol as i32, data))
}

/// Compile and normalize an [`HFieldCompileInput`] into a [`CompiledHField`] (`mjCHField::Compile`).
///
/// # Errors
/// Returns [`AssetError`] if sizes are non-positive, dimensions are invalid/overflow, or data is
/// missing or non-finite.
pub fn compile_hfield(input: &HFieldCompileInput) -> Result<CompiledHField, AssetError> {
    for &s in &input.size {
        if !s.is_finite() || s <= 0.0 {
            return Err(AssetError::InvalidData(
                "size parameter is not positive in hfield".to_owned(),
            ));
        }
    }

    let (nrow, ncol, mut data) = if let Some(ref bytes) = input.file_bytes {
        if input.nrow != 0 || input.ncol != 0 || !input.userdata.is_empty() {
            return Err(AssetError::InvalidData(
                "hfield specified from both file and manual data".to_owned(),
            ));
        }
        if input.file_ext_lower == ".png" {
            decode_hfield_png(bytes)?
        } else {
            decode_hfield_custom(bytes)?
        }
    } else {
        if input.nrow < 2 || input.ncol < 2 {
            return Err(AssetError::InvalidData(
                "hfield dimensions must be at least 2".to_owned(),
            ));
        }
        let npix_i64 = i64::from(input.nrow) * i64::from(input.ncol);
        if npix_i64 > i64::from(i32::MAX) {
            return Err(AssetError::SizeOverflow(
                "hfield nrow*ncol overflows i32".to_owned(),
            ));
        }
        let npix = npix_i64 as usize;
        if input.userdata.is_empty() {
            (input.nrow, input.ncol, vec![0.0_f32; npix])
        } else {
            if input.userdata.len() != npix {
                return Err(AssetError::InvalidData(format!(
                    "hfield elevation data length {} != nrow*ncol ({npix})",
                    input.userdata.len()
                )));
            }
            (input.nrow, input.ncol, input.userdata.clone())
        }
    };

    if data.iter().any(|v| !v.is_finite()) {
        return Err(AssetError::InvalidData(
            "hfield contains non-finite elevation values".to_owned(),
        ));
    }

    let mut emin = 1e10_f32;
    let mut emax = -1e10_f32;
    for &v in &data {
        emin = emin.min(v);
        emax = emax.max(v);
    }
    if emin > emax {
        return Err(AssetError::InvalidData(
            "invalid elevation range in hfield".to_owned(),
        ));
    }
    let span = emax - emin;
    for v in &mut data {
        *v -= emin;
        if f64::from(span) > MJ_EPS {
            *v /= span;
        }
    }

    Ok(CompiledHField {
        nrow,
        ncol,
        size: input.size,
        data,
    })
}

// ------------------------------ Textures (`mjCTexture`) ------------------------------

/// Input specification for compiling a texture (`mjCTexture`).
#[derive(Clone, Debug)]
pub struct TextureCompileInput {
    /// Texture topology (`TextureType::Tex2d`, `Cube`, `Skybox`).
    pub tex_type: TextureType,
    /// Procedural builtin mode (`None`, `Gradient`, `Checker`, `Flat`).
    pub builtin: BuiltinType,
    /// Mark overlay mode (`None`, `Edge`, `Cross`, `Random`).
    pub mark: MarkType,
    /// Primary RGB color in `[0, 1]`.
    pub rgb1: [f64; 3],
    /// Secondary RGB color in `[0, 1]`.
    pub rgb2: [f64; 3],
    /// Mark RGB color in `[0, 1]`.
    pub markrgb: [f64; 3],
    /// Random-dot mark probability.
    pub random: f64,
    /// Requested width (`> 0` for builtin or programmatic buffer).
    pub width: i32,
    /// Requested height (`> 0` for 2D builtin or programmatic buffer).
    pub height: i32,
    /// Channel count (`1`, `3`, or `4`; default `3`).
    pub nchannel: i32,
    /// Flip image horizontally.
    pub hflip: bool,
    /// Flip image vertically.
    pub vflip: bool,
    /// Optional programmatic raw pixel buffer (`nchannel * width * height`).
    pub data: Vec<u8>,
    /// Optional file payload (PNG or KTX).
    pub file_bytes: Option<Vec<u8>>,
    /// Lowercase extension (`.png` or `.ktx`) when `file_bytes` is `Some`.
    pub file_ext_lower: String,
}

impl Default for TextureCompileInput {
    fn default() -> Self {
        Self {
            tex_type: TextureType::Tex2d,
            builtin: BuiltinType::None,
            mark: MarkType::None,
            rgb1: [0.8, 0.8, 0.8],
            rgb2: [0.5, 0.5, 0.5],
            markrgb: [0.0, 0.0, 0.0],
            random: 0.01,
            width: 0,
            height: 0,
            nchannel: 3,
            hflip: false,
            vflip: false,
            data: Vec::new(),
            file_bytes: None,
            file_ext_lower: String::new(),
        }
    }
}

/// Compiled texture pixel payload ready for `MjModel::tex_*`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledTexture {
    /// Compiled texture width (`tex_width`).
    pub width: i32,
    /// Compiled texture height (`tex_height`).
    pub height: i32,
    /// Channel count (`tex_nchannel`, in `{1, 3, 4}`).
    pub nchannel: i32,
    /// Row-major 8-bit pixel bytes (`tex_data`).
    pub data: Vec<u8>,
}

#[inline]
fn color_to_u8(c: [f64; 3]) -> [u8; 3] {
    [
        (255.0 * c[0]) as u8,
        (255.0 * c[1]) as u8,
        (255.0 * c[2]) as u8,
    ]
}

#[inline]
fn interp_rgb(dst: &mut [u8], rgb1: [f64; 3], rgb2: [f64; 3], pos: f64) {
    let correction = 1.0 / 2.0_f64.sqrt();
    let alpha = (0.5 * (1.0 + pos / (1.0 + pos * pos).sqrt() / correction)).clamp(0.0, 1.0);
    for j in 0..3 {
        dst[j] = (255.0 * (alpha * rgb1[j] + (1.0 - alpha) * rgb2[j])) as u8;
    }
}

fn fill_checker(dst: &mut [u8], rgb1: [u8; 3], rgb2: [u8; 3], w: usize, h: usize) {
    for r in 0..h {
        let top = r < h / 2;
        for c in 0..w {
            let left = c < w / 2;
            let color = if top == left { rgb1 } else { rgb2 };
            let off = 3 * (r * w + c);
            dst[off..off + 3].copy_from_slice(&color);
        }
    }
}

fn draw_face_marks(dst: &mut [u8], rgbm: [u8; 3], mark: MarkType, w: usize, h: usize) {
    if w == 0 || h == 0 {
        return;
    }
    match mark {
        MarkType::Edge => {
            for r in 0..h {
                let left = 3 * (r * w);
                let right = 3 * (r * w + w - 1);
                dst[left..left + 3].copy_from_slice(&rgbm);
                dst[right..right + 3].copy_from_slice(&rgbm);
            }
            for c in 0..w {
                let top = 3 * c;
                let bot = 3 * ((h - 1) * w + c);
                dst[top..top + 3].copy_from_slice(&rgbm);
                dst[bot..bot + 3].copy_from_slice(&rgbm);
            }
        }
        MarkType::Cross => {
            let col0 = (w - 1) / 2;
            let col1 = w / 2;
            let row0 = (h - 1) / 2;
            let row1 = h / 2;
            for r in 0..h {
                let a = 3 * (r * w + col0);
                let b = 3 * (r * w + col1);
                dst[a..a + 3].copy_from_slice(&rgbm);
                dst[b..b + 3].copy_from_slice(&rgbm);
            }
            for c in 0..w {
                let a = 3 * (row0 * w + c);
                let b = 3 * (row1 * w + c);
                dst[a..a + 3].copy_from_slice(&rgbm);
                dst[b..b + 3].copy_from_slice(&rgbm);
            }
        }
        _ => {}
    }
}

fn flip_if_needed(image: &mut [u8], w: usize, h: usize, nchannel: usize, hflip: bool, vflip: bool) {
    if hflip {
        for r in 0..h {
            for c in 0..(w / 2) {
                let c1 = w - 1 - c;
                let a = nchannel * (r * w + c);
                let b = nchannel * (r * w + c1);
                for ch in 0..nchannel {
                    image.swap(a + ch, b + ch);
                }
            }
        }
    }
    if vflip {
        for r in 0..(h / 2) {
            let r1 = h - 1 - r;
            for c in 0..w {
                let a = nchannel * (r * w + c);
                let b = nchannel * (r1 * w + c);
                for ch in 0..nchannel {
                    image.swap(a + ch, b + ch);
                }
            }
        }
    }
}

fn convert_png_channels(img: &DecodedPng, target_ch: usize) -> Vec<u8> {
    let npix = (img.width as usize) * (img.height as usize);
    let src_ch = usize::from(img.channels);
    if src_ch == target_ch {
        return img.pixels.clone();
    }
    let mut out = vec![0_u8; npix * target_ch];
    for p in 0..npix {
        let s = p * src_ch;
        let d = p * target_ch;
        let (r, g, b, a) = match src_ch {
            1 => {
                let v = img.pixels[s];
                (v, v, v, 255)
            }
            3 => (img.pixels[s], img.pixels[s + 1], img.pixels[s + 2], 255),
            4 => (
                img.pixels[s],
                img.pixels[s + 1],
                img.pixels[s + 2],
                img.pixels[s + 3],
            ),
            _ => (0, 0, 0, 255),
        };
        match target_ch {
            1 => out[d] = r,
            3 => {
                out[d] = r;
                out[d + 1] = g;
                out[d + 2] = b;
            }
            4 => {
                out[d] = r;
                out[d + 1] = g;
                out[d + 2] = b;
                out[d + 3] = a;
            }
            _ => {}
        }
    }
    out
}

/// Compile a [`TextureCompileInput`] into a [`CompiledTexture`] (`mjCTexture::Compile`).
///
/// Validates programmatic texture buffers in 64-bit arithmetic (`width > 0`, `height > 0`,
/// `nchannel` in `{1, 3, 4}`, `width * height * nchannel == data.len() <= i32::MAX`) so
/// negative or overflowing dimensions never wrap (`D-TEXTURE`).
///
/// # Errors
/// Returns [`AssetError`] if dimensions, channel counts, buffer sizes, or encoded bytes are invalid.
pub fn compile_texture(input: &TextureCompileInput) -> Result<CompiledTexture, AssetError> {
    if !matches!(input.nchannel, 1 | 3 | 4) {
        return Err(AssetError::InvalidData(format!(
            "unsupported texture channel count {} (expected 1, 3, or 4)",
            input.nchannel
        )));
    }
    let nch = input.nchannel as usize;

    // 1. Programmatic user pixel buffer (`D-TEXTURE` 64-bit validation).
    if !input.data.is_empty() {
        if input.width <= 0 || input.height <= 0 {
            return Err(AssetError::InvalidData(format!(
                "texture buffer dimensions must be positive (got {}x{})",
                input.width, input.height
            )));
        }
        let expected_i64 = i64::from(input.nchannel)
            .checked_mul(i64::from(input.width))
            .and_then(|v| v.checked_mul(i64::from(input.height)))
            .ok_or_else(|| {
                AssetError::SizeOverflow("texture byte size overflowed i64".to_owned())
            })?;
        if expected_i64 > i64::from(i32::MAX) {
            return Err(AssetError::SizeOverflow(
                "texture byte size exceeds i32::MAX".to_owned(),
            ));
        }
        let expected = expected_i64 as usize;
        if input.data.len() != expected {
            return Err(AssetError::InvalidData(format!(
                "texture buffer has incorrect size {} (expected {expected})",
                input.data.len()
            )));
        }
        let mut data = input.data.clone();
        flip_if_needed(
            &mut data,
            input.width as usize,
            input.height as usize,
            nch,
            input.hflip,
            input.vflip,
        );
        return Ok(CompiledTexture {
            width: input.width,
            height: input.height,
            nchannel: input.nchannel,
            data,
        });
    }

    // 2. Procedural builtin texture (`Builtin2D` / `BuiltinCube`).
    if input.builtin != BuiltinType::None {
        if input.nchannel != 3 {
            return Err(AssetError::InvalidData(
                "builtin textures must have 3 channels".to_owned(),
            ));
        }
        if input.width < 1 {
            return Err(AssetError::InvalidData(
                "invalid width of builtin texture".to_owned(),
            ));
        }
        let w = input.width as usize;
        let h = if input.tex_type == TextureType::Tex2d {
            if input.height < 1 {
                return Err(AssetError::InvalidData(
                    "invalid height of builtin texture".to_owned(),
                ));
            }
            input.height as usize
        } else {
            if input.width >= i32::MAX / 6 {
                return Err(AssetError::SizeOverflow(
                    "cube texture width too large".to_owned(),
                ));
            }
            6 * w
        };
        let total_i64 = (w as i64)
            .checked_mul(h as i64)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| AssetError::SizeOverflow("builtin texture size overflow".to_owned()))?;
        if total_i64 > i64::from(i32::MAX) {
            return Err(AssetError::SizeOverflow(
                "builtin texture exceeds i32::MAX bytes".to_owned(),
            ));
        }

        let mut data = vec![0_u8; total_i64 as usize];
        let rgb1_u = color_to_u8(input.rgb1);
        let rgb2_u = color_to_u8(input.rgb2);
        let mark_u = color_to_u8(input.markrgb);

        if input.tex_type == TextureType::Tex2d {
            match input.builtin {
                BuiltinType::Gradient => {
                    let wm1 = (w.saturating_sub(1)).max(1) as f64;
                    let hm1 = (h.saturating_sub(1)).max(1) as f64;
                    for r in 0..h {
                        for c in 0..w {
                            let x = 2.0 * (c as f64) / wm1 - 1.0;
                            let y = 1.0 - 2.0 * (r as f64) / hm1;
                            let pos = 2.0 * (x * x + y * y).sqrt() - 1.0;
                            let off = 3 * (r * w + c);
                            interp_rgb(&mut data[off..off + 3], input.rgb2, input.rgb1, pos);
                        }
                    }
                }
                BuiltinType::Checker => fill_checker(&mut data, rgb1_u, rgb2_u, w, h),
                BuiltinType::Flat => {
                    for px in data.as_chunks_mut::<3>().0 {
                        px.copy_from_slice(&rgb1_u);
                    }
                }
                BuiltinType::None => {}
            }
            if matches!(input.mark, MarkType::Edge | MarkType::Cross) {
                draw_face_marks(&mut data, mark_u, input.mark, w, h);
            }
        } else {
            let ww = w * w;
            let face_bytes = 3 * ww;
            match input.builtin {
                BuiltinType::Gradient => {
                    let wm1 = (w.saturating_sub(1)).max(1) as f64;
                    for r in 0..w {
                        for c in 0..w {
                            let x = 2.0 * (c as f64) / wm1 - 1.0;
                            let y = 1.0 - 2.0 * (r as f64) / wm1;
                            let rad = (1.0 + x * x + y * y).sqrt();
                            let elside = (y / rad).asin() / core::f64::consts::FRAC_PI_2;
                            let elup = 1.0 - (1.0 / rad).acos() / core::f64::consts::FRAC_PI_2;
                            let mut rgbi = [0_u8; 3];
                            interp_rgb(&mut rgbi, input.rgb1, input.rgb2, elside);
                            let pix = 3 * (r * w + c);
                            for side in [0_usize, 1, 4, 5] {
                                data[side * face_bytes + pix..side * face_bytes + pix + 3]
                                    .copy_from_slice(&rgbi);
                            }
                            interp_rgb(
                                &mut data[2 * face_bytes + pix..2 * face_bytes + pix + 3],
                                input.rgb1,
                                input.rgb2,
                                elup,
                            );
                            interp_rgb(
                                &mut data[3 * face_bytes + pix..3 * face_bytes + pix + 3],
                                input.rgb1,
                                input.rgb2,
                                -elup,
                            );
                        }
                    }
                }
                BuiltinType::Checker => {
                    for face in 0..4 {
                        fill_checker(
                            &mut data[face * face_bytes..(face + 1) * face_bytes],
                            rgb1_u,
                            rgb2_u,
                            w,
                            w,
                        );
                    }
                    for face in 4..6 {
                        fill_checker(
                            &mut data[face * face_bytes..(face + 1) * face_bytes],
                            rgb2_u,
                            rgb1_u,
                            w,
                            w,
                        );
                    }
                }
                BuiltinType::Flat => {
                    for face in 0..6 {
                        let col = if face == 3 { rgb2_u } else { rgb1_u };
                        for px in data[face * face_bytes..(face + 1) * face_bytes]
                            .as_chunks_mut::<3>()
                            .0
                        {
                            px.copy_from_slice(&col);
                        }
                    }
                }
                BuiltinType::None => {}
            }
            if matches!(input.mark, MarkType::Edge | MarkType::Cross) {
                for face in 0..6 {
                    draw_face_marks(
                        &mut data[face * face_bytes..(face + 1) * face_bytes],
                        mark_u,
                        input.mark,
                        w,
                        w,
                    );
                }
            }
        }

        return Ok(CompiledTexture {
            width: w as i32,
            height: h as i32,
            nchannel: 3,
            data,
        });
    }

    // 3. Single file (PNG or KTX).
    let Some(ref bytes) = input.file_bytes else {
        return Err(AssetError::InvalidData(
            "texture must specify builtin, data buffer, or file bytes".to_owned(),
        ));
    };
    if input.file_ext_lower == ".ktx" {
        if input.nchannel != 1 {
            return Err(AssetError::InvalidData(
                "KTX textures must have 1 channel".to_owned(),
            ));
        }
        if bytes.is_empty() || i32::try_from(bytes.len()).is_err() {
            return Err(AssetError::InvalidData(
                "KTX texture is empty or exceeds i32::MAX".to_owned(),
            ));
        }
        return Ok(CompiledTexture {
            width: bytes.len() as i32,
            height: 1,
            nchannel: 1,
            data: bytes.clone(),
        });
    }

    let img = decode_png(bytes)?;
    let w = img.width as usize;
    let h = img.height as usize;
    let mut data = convert_png_channels(&img, nch);
    flip_if_needed(&mut data, w, h, nch, input.hflip, input.vflip);
    Ok(CompiledTexture {
        width: img.width as i32,
        height: img.height as i32,
        nchannel: input.nchannel,
        data,
    })
}

// ------------------------------ Skins (`mjCSkin`) ------------------------------

/// Decoded and validated skin asset (`mjCSkin::LoadSKN` + weight/quaternion normalization).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledSkin {
    /// Skin vertices (`3 * nvert`).
    pub vert: Vec<f32>,
    /// Optional skin texture coordinates (`2 * ntexcoord`).
    pub texcoord: Vec<f32>,
    /// Triangle face indices (`3 * nface`).
    pub face: Vec<i32>,
    /// Bone body names (`nbone`).
    pub bodyname: Vec<String>,
    /// Bone bind positions (`3 * nbone`).
    pub bindpos: Vec<f32>,
    /// Unit bone bind quaternions (`4 * nbone`).
    pub bindquat: Vec<f32>,
    /// Per-bone influenced vertex indices.
    pub vertid: Vec<Vec<i32>>,
    /// Per-bone normalized vertex weights (summing to `1.0` per vertex).
    pub vertweight: Vec<Vec<f32>>,
}

/// Decode a binary MuJoCo `.skn` file buffer and normalize vertex weights & bind quaternions
/// (`mjCSkin::LoadSKN` + `mjCSkin::Compile`).
///
/// # Errors
/// Returns [`AssetError`] if header/sizes/weights/indices are invalid.
pub fn decode_and_normalize_skn(bytes: &[u8]) -> Result<CompiledSkin, AssetError> {
    if bytes.len() < 16 {
        return Err(AssetError::InvalidData(
            "SKN buffer missing 16-byte header".to_owned(),
        ));
    }
    let nvert_i = read_le_i32(bytes, 0)?;
    let ntex_i = read_le_i32(bytes, 4)?;
    let nface_i = read_le_i32(bytes, 8)?;
    let nbone_i = read_le_i32(bytes, 12)?;
    if nvert_i < 0 || ntex_i < 0 || nface_i < 0 || nbone_i < 0 {
        return Err(AssetError::InvalidData(
            "negative size in SKN header".to_owned(),
        ));
    }
    let nvert = nvert_i as usize;
    let ntex = ntex_i as usize;
    let nface = nface_i as usize;
    let nbone = nbone_i as usize;

    let min_bytes = 16_u64
        + 12 * (nvert as u64)
        + 8 * (ntex as u64)
        + 12 * (nface as u64)
        + 72 * (nbone as u64);
    if (bytes.len() as u64) < min_bytes {
        return Err(AssetError::InvalidData(
            "insufficient data in SKN file".to_owned(),
        ));
    }

    let mut off = 16_usize;
    let mut vert = Vec::with_capacity(3 * nvert);
    for _ in 0..(3 * nvert) {
        vert.push(read_le_f32(bytes, off)?);
        off += 4;
    }
    let mut texcoord = Vec::with_capacity(2 * ntex);
    for _ in 0..(2 * ntex) {
        texcoord.push(read_le_f32(bytes, off)?);
        off += 4;
    }
    let mut face = Vec::with_capacity(3 * nface);
    for _ in 0..(3 * nface) {
        face.push(read_le_i32(bytes, off)?);
        off += 4;
    }

    let mut bodyname = Vec::with_capacity(nbone);
    let mut bindpos = Vec::with_capacity(3 * nbone);
    let mut bindquat = Vec::with_capacity(4 * nbone);
    let mut vertid = Vec::with_capacity(nbone);
    let mut vertweight = Vec::with_capacity(nbone);

    for b in 0..nbone {
        if off + 72 > bytes.len() {
            return Err(AssetError::InvalidData(format!(
                "insufficient data in SKN bone {b}"
            )));
        }
        let raw_name = &bytes[off..off + 40];
        let nul = raw_name.iter().position(|&c| c == 0).unwrap_or(39).min(39);
        let name = String::from_utf8_lossy(&raw_name[..nul]).into_owned();
        bodyname.push(name);
        off += 40;

        for _ in 0..3 {
            bindpos.push(read_le_f32(bytes, off)?);
            off += 4;
        }
        for _ in 0..4 {
            bindquat.push(read_le_f32(bytes, off)?);
            off += 4;
        }
        let vcount_i = read_le_i32(bytes, off)?;
        off += 4;
        if vcount_i < 1 {
            return Err(AssetError::InvalidData(format!(
                "vertex count must be positive in SKN bone {b}"
            )));
        }
        let vcount = vcount_i as usize;
        let need = vcount
            .checked_mul(8)
            .ok_or_else(|| AssetError::SizeOverflow("SKN bone vertex count overflow".to_owned()))?;
        if off + need > bytes.len() {
            return Err(AssetError::InvalidData(format!(
                "insufficient vertex data in SKN bone {b}"
            )));
        }
        let mut vids = Vec::with_capacity(vcount);
        for _ in 0..vcount {
            vids.push(read_le_i32(bytes, off)?);
            off += 4;
        }
        let mut vws = Vec::with_capacity(vcount);
        for _ in 0..vcount {
            vws.push(read_le_f32(bytes, off)?);
            off += 4;
        }
        vertid.push(vids);
        vertweight.push(vws);
    }

    if off != bytes.len() {
        return Err(AssetError::InvalidData(format!(
            "unexpected SKN buffer size {} (parsed {off})",
            bytes.len()
        )));
    }

    normalize_skin(CompiledSkin {
        vert,
        texcoord,
        face,
        bodyname,
        bindpos,
        bindquat,
        vertid,
        vertweight,
    })
}

/// Validate indices, normalize per-vertex bone weights, and normalize bone bind quaternions
/// (`mjCSkin::Compile`).
///
/// # Errors
/// Returns [`AssetError::InvalidData`] if vertex coverage, face indices, or array lengths are
/// invalid.
pub fn normalize_skin(mut skin: CompiledSkin) -> Result<CompiledSkin, AssetError> {
    if skin.vert.is_empty()
        || skin.face.is_empty()
        || skin.bodyname.is_empty()
        || !skin.vert.len().is_multiple_of(3)
        || !skin.face.len().is_multiple_of(3)
    {
        return Err(AssetError::InvalidData(
            "missing or misaligned skin data".to_owned(),
        ));
    }
    let nvert = skin.vert.len() / 3;
    let nbone = skin.bodyname.len();
    if !skin.texcoord.is_empty() && skin.texcoord.len() != 2 * nvert {
        return Err(AssetError::InvalidData(
            "skin texcoord count must equal 2 * nvert".to_owned(),
        ));
    }
    if skin.bindpos.len() != 3 * nbone
        || skin.bindquat.len() != 4 * nbone
        || skin.vertid.len() != nbone
        || skin.vertweight.len() != nbone
    {
        return Err(AssetError::InvalidData(
            "skin bone arrays have inconsistent lengths".to_owned(),
        ));
    }
    for &fi in &skin.face {
        if fi < 0 || (fi as usize) >= nvert {
            return Err(AssetError::InvalidData(format!(
                "skin face vertex index {fi} out of range"
            )));
        }
    }

    let mut total_w = vec![0.0_f32; nvert];
    for b in 0..nbone {
        if skin.vertid[b].is_empty() || skin.vertid[b].len() != skin.vertweight[b].len() {
            return Err(AssetError::InvalidData(
                "skin vertid and vertweight must have equal non-zero lengths".to_owned(),
            ));
        }
        for (&vid, &w) in skin.vertid[b].iter().zip(skin.vertweight[b].iter()) {
            if vid < 0 || (vid as usize) >= nvert {
                return Err(AssetError::InvalidData(format!(
                    "skin vertid {vid} out of range"
                )));
            }
            total_w[vid as usize] += w;
        }
    }

    for (v, &tw) in total_w.iter().enumerate() {
        if f64::from(tw) <= MJ_MINVAL {
            return Err(AssetError::InvalidData(format!(
                "skin vertex {v} must have positive total weight"
            )));
        }
    }
    for b in 0..nbone {
        for (j, &vid) in skin.vertid[b].iter().enumerate() {
            skin.vertweight[b][j] /= total_w[vid as usize];
        }
    }

    for b in 0..nbone {
        let base = 4 * b;
        let q = [
            f64::from(skin.bindquat[base]),
            f64::from(skin.bindquat[base + 1]),
            f64::from(skin.bindquat[base + 2]),
            f64::from(skin.bindquat[base + 3]),
        ];
        let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if norm > MJ_MINVAL {
            skin.bindquat[base] = (q[0] / norm) as f32;
            skin.bindquat[base + 1] = (q[1] / norm) as f32;
            skin.bindquat[base + 2] = (q[2] / norm) as f32;
            skin.bindquat[base + 3] = (q[3] / norm) as f32;
        } else {
            skin.bindquat[base] = 1.0;
            skin.bindquat[base + 1] = 0.0;
            skin.bindquat[base + 2] = 0.0;
            skin.bindquat[base + 3] = 0.0;
        }
    }

    Ok(skin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_user_buffer_rejects_overflow_and_negative_dims() {
        // `D-TEXTURE`: 32-bit multiplication wrap (`65536 * 65536 * 3`) or negative dims rejected.
        let bad_neg = TextureCompileInput {
            width: -4,
            height: 4,
            nchannel: 3,
            data: vec![0; 48],
            ..TextureCompileInput::default()
        };
        assert!(compile_texture(&bad_neg).is_err());

        let bad_wrap = TextureCompileInput {
            width: 65_536,
            height: 65_536,
            nchannel: 3,
            data: vec![0; 16],
            ..TextureCompileInput::default()
        };
        assert!(matches!(
            compile_texture(&bad_wrap),
            Err(AssetError::SizeOverflow(_))
        ));
    }

    #[test]
    fn builtin_checker_texture_and_hfield_normalization_work() {
        let tex = compile_texture(&TextureCompileInput {
            tex_type: TextureType::Tex2d,
            builtin: BuiltinType::Checker,
            mark: MarkType::Edge,
            rgb1: [1.0, 0.0, 0.0],
            rgb2: [0.0, 0.0, 1.0],
            markrgb: [0.0, 1.0, 0.0],
            width: 4,
            height: 4,
            nchannel: 3,
            ..TextureCompileInput::default()
        })
        .expect("checker texture");
        assert_eq!(tex.data.len(), 4 * 4 * 3);
        // Corner (0,0) is overwritten by green edge mark; interior (1,1) is red rgb1.
        assert_eq!(&tex.data[0..3], &[0, 255, 0]);
        assert_eq!(&tex.data[3 * (4 + 1)..3 * (4 + 1) + 3], &[255, 0, 0]);

        let hf = compile_hfield(&HFieldCompileInput {
            size: [2.0, 2.0, 0.5, 0.1],
            nrow: 2,
            ncol: 2,
            userdata: vec![10.0, 20.0, 30.0, 50.0],
            ..HFieldCompileInput::default()
        })
        .expect("hfield");
        assert_eq!(hf.data, vec![0.0, 0.25, 0.5, 1.0]);
    }
}

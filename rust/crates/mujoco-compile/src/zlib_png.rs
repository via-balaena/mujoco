// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Original pure-Rust implementation for the Pure-Rust MuJoCo workspace.
// Not affiliated with or endorsed by Google DeepMind.

//! Zero-dependency pure-Rust RFC 1951 DEFLATE, RFC 1950 zlib, and PNG image decoder.
//!
//! Powers texture and heightfield PNG loading in `asset.rs` as well as `.mjz` zip archive
//! decompression with `#![forbid(unsafe_code)]` and strict output-size bounds.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]

use core::fmt;

/// Default maximum decompressed payload size (256 MiB) guarding against decompression bombs.
pub const MAX_INFLATE_BYTES: usize = 256 * 1024 * 1024;

/// Errors returned by DEFLATE, zlib, and PNG decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Input stream ended unexpectedly.
    UnexpectedEof,
    /// Invalid zlib wrapper header or FCHECK failure.
    InvalidZlibHeader,
    /// Zlib preset dictionary (FDICT) is unsupported.
    UnsupportedZlibDict,
    /// Zlib Adler-32 checksum did not match decompressed bytes.
    Adler32Mismatch,
    /// Invalid DEFLATE block header, Huffman table, or back-reference distance.
    InvalidDeflate(&'static str),
    /// Decompressed byte count exceeded the configured safety cap.
    OutputTooLarge(usize),
    /// Input is not a valid PNG file or uses an unsupported chunk/format.
    InvalidPng(&'static str),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of compressed stream"),
            Self::InvalidZlibHeader => write!(f, "invalid zlib header"),
            Self::UnsupportedZlibDict => write!(f, "zlib preset dictionary is not supported"),
            Self::Adler32Mismatch => write!(f, "zlib Adler-32 checksum mismatch"),
            Self::InvalidDeflate(msg) => write!(f, "invalid DEFLATE stream: {msg}"),
            Self::OutputTooLarge(limit) => {
                write!(
                    f,
                    "decompressed output exceeded safety limit ({limit} bytes)"
                )
            }
            Self::InvalidPng(msg) => write!(f, "invalid PNG image: {msg}"),
        }
    }
}

impl std::error::Error for DecodeError {}

// ------------------------------ Bit reader & Huffman decoder ------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u32) -> Result<(), DecodeError> {
        while self.bit_count < n {
            let b = *self
                .data
                .get(self.byte_pos)
                .ok_or(DecodeError::UnexpectedEof)?;
            self.byte_pos += 1;
            self.bit_buf |= u64::from(b) << self.bit_count;
            self.bit_count += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, DecodeError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = (self.bit_buf & ((1_u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bit_count % 8;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_aligned_u16(&mut self) -> Result<u16, DecodeError> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_aligned_bytes(&mut self, count: usize, out: &mut Vec<u8>) -> Result<(), DecodeError> {
        // Flush any buffered whole bytes first.
        let mut remaining = count;
        while remaining > 0 && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            let end = self
                .byte_pos
                .checked_add(remaining)
                .ok_or(DecodeError::UnexpectedEof)?;
            let slice = self
                .data
                .get(self.byte_pos..end)
                .ok_or(DecodeError::UnexpectedEof)?;
            out.extend_from_slice(slice);
            self.byte_pos = end;
        }
        Ok(())
    }

    /// Consume remaining buffered bits so `byte_pos` points to the first unread trailer byte.
    fn finish_byte_offset(&self) -> usize {
        self.byte_pos - usize::try_from(self.bit_count / 8).unwrap_or(0)
    }
}

const MAX_HUFF_BITS: usize = 15;

struct HuffmanTable {
    counts: [u16; MAX_HUFF_BITS + 1],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, DecodeError> {
        let mut counts = [0_u16; MAX_HUFF_BITS + 1];
        let mut max_bits = 0_usize;
        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_HUFF_BITS {
                return Err(DecodeError::InvalidDeflate("Huffman code length > 15"));
            }
            if l > 0 {
                counts[l] = counts[l]
                    .checked_add(1)
                    .ok_or(DecodeError::InvalidDeflate("Huffman symbol count overflow"))?;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }

        if max_bits == 0 {
            return Ok(Self {
                counts,
                symbols: Vec::new(),
                max_bits: 0,
            });
        }

        // Verify code space is not oversubscribed.
        let mut left: i32 = 1;
        for bits in 1..=max_bits {
            left <<= 1;
            left -= i32::from(counts[bits]);
            if left < 0 {
                return Err(DecodeError::InvalidDeflate("oversubscribed Huffman tree"));
            }
        }

        let mut offsets = [0_usize; MAX_HUFF_BITS + 1];
        let mut total = 0_usize;
        for bits in 1..=MAX_HUFF_BITS {
            offsets[bits] = total;
            total += usize::from(counts[bits]);
        }

        let mut symbols = vec![0_u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l > 0 {
                symbols[offsets[l]] = u16::try_from(sym)
                    .map_err(|_| DecodeError::InvalidDeflate("Huffman symbol overflow"))?;
                offsets[l] += 1;
            }
        }

        Ok(Self {
            counts,
            symbols,
            max_bits,
        })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, DecodeError> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;

        for bits in 1..=self.max_bits {
            let bit = br.read_bits(1)?.cast_signed();
            code |= bit;
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                let sym_idx = index + usize::try_from(code - first).unwrap_or(0);
                return self
                    .symbols
                    .get(sym_idx)
                    .copied()
                    .ok_or(DecodeError::InvalidDeflate("Huffman symbol out of bounds"));
            }
            index += usize::try_from(count).unwrap_or(0);
            first = (first + count) << 1;
            code <<= 1;
        }

        Err(DecodeError::InvalidDeflate("invalid Huffman code"))
    }
}

fn fixed_tables() -> Result<(HuffmanTable, HuffmanTable), DecodeError> {
    let mut lit_len = [0_u8; 288];
    lit_len[..144].fill(8);
    lit_len[144..256].fill(9);
    lit_len[256..280].fill(7);
    lit_len[280..288].fill(8);
    let dist = [5_u8; 32];
    Ok((
        HuffmanTable::from_lengths(&lit_len)?,
        HuffmanTable::from_lengths(&dist)?,
    ))
}

fn read_dynamic_tables(
    br: &mut BitReader<'_>,
) -> Result<(HuffmanTable, HuffmanTable), DecodeError> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let hlit = usize::try_from(br.read_bits(5)?).unwrap_or(0) + 257;
    let hdist = usize::try_from(br.read_bits(5)?).unwrap_or(0) + 1;
    let hclen = usize::try_from(br.read_bits(4)?).unwrap_or(0) + 4;
    if hlit > 286 || hdist > 30 {
        return Err(DecodeError::InvalidDeflate("HLIT or HDIST out of range"));
    }

    let mut cl_lengths = [0_u8; 19];
    for i in 0..hclen {
        cl_lengths[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffmanTable::from_lengths(&cl_lengths)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths.last().ok_or(DecodeError::InvalidDeflate(
                    "repeat code 16 with no previous length",
                ))?;
                let repeat = usize::try_from(br.read_bits(2)?).unwrap_or(0) + 3;
                if lengths.len() + repeat > total {
                    return Err(DecodeError::InvalidDeflate("code length repeat overflow"));
                }
                lengths.resize(lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = usize::try_from(br.read_bits(3)?).unwrap_or(0) + 3;
                if lengths.len() + repeat > total {
                    return Err(DecodeError::InvalidDeflate("zero repeat 17 overflow"));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = usize::try_from(br.read_bits(7)?).unwrap_or(0) + 11;
                if lengths.len() + repeat > total {
                    return Err(DecodeError::InvalidDeflate("zero repeat 18 overflow"));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            _ => return Err(DecodeError::InvalidDeflate("invalid code-length symbol")),
        }
    }

    let lit_table = HuffmanTable::from_lengths(&lengths[..hlit])?;
    let dist_table = HuffmanTable::from_lengths(&lengths[hlit..])?;
    Ok((lit_table, dist_table))
}

fn inflate_raw_inner(br: &mut BitReader<'_>, max_output: usize) -> Result<Vec<u8>, DecodeError> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Uncompressed stored block.
                br.align_byte();
                let len = usize::from(br.read_aligned_u16()?);
                let nlen = usize::from(br.read_aligned_u16()?);
                if (len ^ nlen) != 0xffff {
                    return Err(DecodeError::InvalidDeflate(
                        "stored block LEN/NLEN mismatch",
                    ));
                }
                if out.len().saturating_add(len) > max_output {
                    return Err(DecodeError::OutputTooLarge(max_output));
                }
                br.read_aligned_bytes(len, &mut out)?;
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    fixed_tables()?
                } else {
                    read_dynamic_tables(br)?
                };
                loop {
                    let sym = lit_table.decode(br)?;
                    if sym < 256 {
                        if out.len() >= max_output {
                            return Err(DecodeError::OutputTooLarge(max_output));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let lidx = usize::from(sym - 257);
                        let extra_len =
                            usize::try_from(br.read_bits(LEN_EXTRA[lidx])?).unwrap_or(0);
                        let length = LEN_BASE[lidx] + extra_len;

                        let dsym = usize::from(dist_table.decode(br)?);
                        if dsym >= 30 {
                            return Err(DecodeError::InvalidDeflate("distance symbol >= 30"));
                        }
                        let extra_dist =
                            usize::try_from(br.read_bits(DIST_EXTRA[dsym])?).unwrap_or(0);
                        let dist = DIST_BASE[dsym] + extra_dist;
                        if dist == 0 || dist > out.len() {
                            return Err(DecodeError::InvalidDeflate("back-reference past start"));
                        }
                        if out.len().saturating_add(length) > max_output {
                            return Err(DecodeError::OutputTooLarge(max_output));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err(DecodeError::InvalidDeflate("invalid literal/length symbol"));
                    }
                }
            }
            _ => return Err(DecodeError::InvalidDeflate("reserved block type 3")),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

/// Decompress a raw RFC 1951 DEFLATE stream (used by ZIP / `.mjz` entries).
///
/// # Errors
/// Returns [`DecodeError`] on malformed bitstreams or output exceeding `max_output`.
pub fn inflate_raw(data: &[u8], max_output: usize) -> Result<Vec<u8>, DecodeError> {
    let mut br = BitReader::new(data);
    inflate_raw_inner(&mut br, max_output)
}

/// Compute RFC 1950 Adler-32 checksum.
#[must_use]
pub fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

/// Decompress an RFC 1950 zlib stream (used by PNG `IDAT` chunks).
///
/// # Errors
/// Returns [`DecodeError`] on invalid zlib header, DEFLATE corruption, or Adler-32 mismatch.
pub fn inflate_zlib(data: &[u8], max_output: usize) -> Result<Vec<u8>, DecodeError> {
    if data.len() < 6 {
        return Err(DecodeError::UnexpectedEof);
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 || (cmf >> 4) > 7 {
        return Err(DecodeError::InvalidZlibHeader);
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err(DecodeError::InvalidZlibHeader);
    }
    if (flg & 0x20) != 0 {
        return Err(DecodeError::UnsupportedZlibDict);
    }

    let payload = &data[2..];
    let mut br = BitReader::new(payload);
    let out = inflate_raw_inner(&mut br, max_output)?;
    let trailer_pos = br.finish_byte_offset();
    if trailer_pos + 4 > payload.len() {
        return Err(DecodeError::UnexpectedEof);
    }
    let expected = u32::from_be_bytes([
        payload[trailer_pos],
        payload[trailer_pos + 1],
        payload[trailer_pos + 2],
        payload[trailer_pos + 3],
    ]);
    if adler32(&out) != expected {
        return Err(DecodeError::Adler32Mismatch);
    }
    Ok(out)
}

// ------------------------------ PNG image decoder ------------------------------

/// Decoded 8-bit PNG image (`channels` in `{1, 3, 4}`, row-major top-to-bottom).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPng {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Native output channels (`1` = grayscale, `3` = RGB, `4` = RGBA).
    pub channels: u8,
    /// Row-major 8-bit pixel bytes (`width * height * channels`), top scanline first.
    pub pixels: Vec<u8>,
}

#[inline]
fn paeth(a_u8: u8, b_u8: u8, c_u8: u8) -> u8 {
    let a = i32::from(a_u8);
    let b = i32::from(b_u8);
    let c = i32::from(c_u8);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a_u8
    } else if pb <= pc {
        b_u8
    } else {
        c_u8
    }
}

fn unfilter_scanlines(
    raw: &[u8],
    width: usize,
    height: usize,
    bits_per_pixel: usize,
) -> Result<Vec<u8>, DecodeError> {
    let bpp = bits_per_pixel.div_ceil(8).max(1);
    let row_bytes = width
        .checked_mul(bits_per_pixel)
        .ok_or(DecodeError::InvalidPng("scanline width overflow"))?
        .div_ceil(8);
    let expected = height
        .checked_mul(row_bytes + 1)
        .ok_or(DecodeError::InvalidPng("image byte count overflow"))?;
    if raw.len() < expected {
        return Err(DecodeError::InvalidPng(
            "truncated decompressed PNG scanlines",
        ));
    }

    let mut out = vec![0_u8; height * row_bytes];
    for y in 0..height {
        let src_start = y * (row_bytes + 1);
        let filter = raw[src_start];
        let src = &raw[src_start + 1..src_start + 1 + row_bytes];
        let dst_start = y * row_bytes;

        for x in 0..row_bytes {
            let left = if x >= bpp {
                out[dst_start + x - bpp]
            } else {
                0
            };
            let up = if y > 0 {
                out[dst_start - row_bytes + x]
            } else {
                0
            };
            let up_left = if x >= bpp && y > 0 {
                out[dst_start - row_bytes + x - bpp]
            } else {
                0
            };
            let val = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(up),
                3 => src[x].wrapping_add(((u16::from(left) + u16::from(up)) >> 1) as u8),
                4 => src[x].wrapping_add(paeth(left, up, up_left)),
                _ => return Err(DecodeError::InvalidPng("unsupported PNG scanline filter")),
            };
            out[dst_start + x] = val;
        }
    }
    Ok(out)
}

#[inline]
fn extract_subbyte_sample(row: &[u8], idx: usize, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => (row[idx / 8] >> (7 - (idx % 8))) & 0x01,
        2 => (row[idx / 4] >> (6 - 2 * (idx % 4))) & 0x03,
        4 => (row[idx / 2] >> (4 - 4 * (idx % 2))) & 0x0f,
        _ => row[idx],
    }
}

#[inline]
const fn scale_to_u8(sample: u8, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => sample * 255,
        2 => sample * 85,
        4 => sample * 17,
        _ => sample,
    }
}

struct PngPixelFormat<'a> {
    color_type: u8,
    bit_depth: u8,
    palette: &'a [u8],
    trns: Option<&'a [u8]>,
    out_channels: usize,
    full_width: usize,
}

#[derive(Clone, Copy)]
struct PassGrid {
    width: usize,
    height: usize,
    x_start: usize,
    x_step: usize,
    y_start: usize,
    y_step: usize,
}

fn expand_pass_pixels(
    scanlines: &[u8],
    fmt: &PngPixelFormat<'_>,
    grid: PassGrid,
    dst: &mut [u8],
) -> Result<(), DecodeError> {
    let PngPixelFormat {
        color_type,
        bit_depth,
        palette,
        trns,
        out_channels,
        full_width,
    } = *fmt;
    let PassGrid {
        width,
        height,
        x_start,
        x_step,
        y_start,
        y_step,
    } = grid;
    let samples_per_pixel: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err(DecodeError::InvalidPng("unsupported PNG color type")),
    };
    let bits_per_pixel = samples_per_pixel * usize::from(bit_depth);
    let row_bytes = (width * bits_per_pixel).div_ceil(8);

    for py in 0..height {
        let row = &scanlines[py * row_bytes..(py + 1) * row_bytes];
        let dy = y_start + py * y_step;
        for px in 0..width {
            let dx = x_start + px * x_step;
            let out_off = (dy * full_width + dx) * out_channels;

            match color_type {
                0 => {
                    // Grayscale.
                    let g = if bit_depth == 16 {
                        row[2 * px]
                    } else if bit_depth == 8 {
                        row[px]
                    } else {
                        scale_to_u8(extract_subbyte_sample(row, px, bit_depth), bit_depth)
                    };
                    if out_channels == 1 {
                        dst[out_off] = g;
                    } else {
                        // tRNS present on grayscale -> RGBA.
                        let alpha = if let Some(t) = trns
                            && t.len() >= 2
                        {
                            let raw_sample: u16 = if bit_depth == 16 {
                                u16::from_be_bytes([row[2 * px], row[2 * px + 1]])
                            } else if bit_depth == 8 {
                                u16::from(row[px])
                            } else {
                                u16::from(extract_subbyte_sample(row, px, bit_depth))
                            };
                            let key = u16::from_be_bytes([t[0], t[1]]);
                            if raw_sample == key { 0 } else { 255 }
                        } else {
                            255
                        };
                        dst[out_off] = g;
                        dst[out_off + 1] = g;
                        dst[out_off + 2] = g;
                        dst[out_off + 3] = alpha;
                    }
                }
                2 => {
                    // RGB.
                    let (r, g, b) = if bit_depth == 16 {
                        (row[6 * px], row[6 * px + 2], row[6 * px + 4])
                    } else {
                        (row[3 * px], row[3 * px + 1], row[3 * px + 2])
                    };
                    dst[out_off] = r;
                    dst[out_off + 1] = g;
                    dst[out_off + 2] = b;
                    if out_channels == 4 {
                        let alpha = if let Some(t) = trns
                            && t.len() >= 6
                        {
                            let (sr, sg, sb) = if bit_depth == 16 {
                                (
                                    u16::from_be_bytes([row[6 * px], row[6 * px + 1]]),
                                    u16::from_be_bytes([row[6 * px + 2], row[6 * px + 3]]),
                                    u16::from_be_bytes([row[6 * px + 4], row[6 * px + 5]]),
                                )
                            } else {
                                (u16::from(r), u16::from(g), u16::from(b))
                            };
                            let kr = u16::from_be_bytes([t[0], t[1]]);
                            let kg = u16::from_be_bytes([t[2], t[3]]);
                            let kb = u16::from_be_bytes([t[4], t[5]]);
                            if sr == kr && sg == kg && sb == kb {
                                0
                            } else {
                                255
                            }
                        } else {
                            255
                        };
                        dst[out_off + 3] = alpha;
                    }
                }
                3 => {
                    // Indexed palette.
                    let pidx = usize::from(if bit_depth == 8 {
                        row[px]
                    } else {
                        extract_subbyte_sample(row, px, bit_depth)
                    });
                    if 3 * pidx + 2 >= palette.len() {
                        return Err(DecodeError::InvalidPng("palette index out of bounds"));
                    }
                    dst[out_off] = palette[3 * pidx];
                    dst[out_off + 1] = palette[3 * pidx + 1];
                    dst[out_off + 2] = palette[3 * pidx + 2];
                    if out_channels == 4 {
                        dst[out_off + 3] = trns.and_then(|t| t.get(pidx).copied()).unwrap_or(255);
                    }
                }
                4 => {
                    // Grayscale + Alpha -> expand to RGBA (MuJoCo supports 1, 3, or 4 channels).
                    let (g, a) = if bit_depth == 16 {
                        (row[4 * px], row[4 * px + 2])
                    } else {
                        (row[2 * px], row[2 * px + 1])
                    };
                    dst[out_off] = g;
                    dst[out_off + 1] = g;
                    dst[out_off + 2] = g;
                    dst[out_off + 3] = a;
                }
                6 => {
                    // RGBA.
                    let (r, g, b, a) = if bit_depth == 16 {
                        (
                            row[8 * px],
                            row[8 * px + 2],
                            row[8 * px + 4],
                            row[8 * px + 6],
                        )
                    } else {
                        (
                            row[4 * px],
                            row[4 * px + 1],
                            row[4 * px + 2],
                            row[4 * px + 3],
                        )
                    };
                    dst[out_off] = r;
                    dst[out_off + 1] = g;
                    dst[out_off + 2] = b;
                    dst[out_off + 3] = a;
                }
                _ => return Err(DecodeError::InvalidPng("unsupported PNG color type")),
            }
        }
    }
    Ok(())
}

/// Decode a PNG image buffer into row-major 8-bit pixels (`1`, `3`, or `4` channels).
///
/// Supports color types `0` (grayscale), `2` (RGB), `3` (indexed palette + optional `tRNS`),
/// `4` (gray+alpha expanded to RGBA), and `6` (RGBA), bit depths `1`/`2`/`4`/`8`/`16`, all 5
/// scanline filters, and Adam7 interlacing.
///
/// # Errors
/// Returns [`DecodeError`] if the signature, chunks, zlib payload, or dimensions are invalid.
pub fn decode_png(bytes: &[u8]) -> Result<DecodedPng, DecodeError> {
    const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 8 || bytes[..8] != PNG_SIG {
        return Err(DecodeError::InvalidPng("missing PNG signature"));
    }

    let mut pos = 8_usize;
    let mut width = 0_u32;
    let mut height = 0_u32;
    let mut bit_depth = 0_u8;
    let mut color_type = 0_u8;
    let mut interlace = 0_u8;
    let mut saw_ihdr = false;
    let mut saw_iend = false;
    let mut palette: Vec<u8> = Vec::new();
    let mut trns: Option<Vec<u8>> = None;
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = usize::try_from(u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]))
        .unwrap_or(0);
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or(DecodeError::InvalidPng("chunk length overflow"))?;
        if data_end + 4 > bytes.len() {
            return Err(DecodeError::UnexpectedEof);
        }
        let chunk = &bytes[data_start..data_end];
        pos = data_end + 4; // skip 4-byte CRC

        match ctype {
            b"IHDR" => {
                if saw_ihdr || chunk.len() != 13 {
                    return Err(DecodeError::InvalidPng("malformed IHDR chunk"));
                }
                width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                bit_depth = chunk[8];
                color_type = chunk[9];
                let compression = chunk[10];
                let filter = chunk[11];
                interlace = chunk[12];
                if width == 0 || height == 0 || compression != 0 || filter != 0 || interlace > 1 {
                    return Err(DecodeError::InvalidPng("invalid IHDR parameters"));
                }
                let valid_depth = match color_type {
                    0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
                    2 | 4 | 6 => matches!(bit_depth, 8 | 16),
                    3 => matches!(bit_depth, 1 | 2 | 4 | 8),
                    _ => false,
                };
                if !valid_depth {
                    return Err(DecodeError::InvalidPng(
                        "invalid bit depth for PNG color type",
                    ));
                }
                saw_ihdr = true;
            }
            b"PLTE" => {
                if !chunk.len().is_multiple_of(3) {
                    return Err(DecodeError::InvalidPng("PLTE length not divisible by 3"));
                }
                palette.extend_from_slice(chunk);
            }
            b"tRNS" => {
                trns = Some(chunk.to_vec());
            }
            b"IDAT" => {
                idat.extend_from_slice(chunk);
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }

    if !saw_ihdr || !saw_iend {
        return Err(DecodeError::InvalidPng("missing IHDR or IEND chunk"));
    }
    if color_type == 3 && palette.is_empty() {
        return Err(DecodeError::InvalidPng("indexed PNG missing PLTE chunk"));
    }

    let w = usize::try_from(width).map_err(|_| DecodeError::InvalidPng("width overflow"))?;
    let h = usize::try_from(height).map_err(|_| DecodeError::InvalidPng("height overflow"))?;

    let out_channels: usize = match color_type {
        0 => {
            if trns.is_some() {
                4
            } else {
                1
            }
        }
        2 | 3 => {
            if trns.is_some() {
                4
            } else {
                3
            }
        }
        4 | 6 => 4,
        _ => return Err(DecodeError::InvalidPng("unsupported PNG color type")),
    };

    let out_bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(out_channels))
        .ok_or(DecodeError::InvalidPng("output pixel buffer overflow"))?;
    if out_bytes > MAX_INFLATE_BYTES {
        return Err(DecodeError::OutputTooLarge(MAX_INFLATE_BYTES));
    }

    let raw = inflate_zlib(&idat, MAX_INFLATE_BYTES)?;
    let samples_per_pixel: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => unreachable!(),
    };
    let bits_per_pixel = samples_per_pixel * usize::from(bit_depth);

    let fmt = PngPixelFormat {
        color_type,
        bit_depth,
        palette: &palette,
        trns: trns.as_deref(),
        out_channels,
        full_width: w,
    };
    let mut pixels = vec![0_u8; out_bytes];
    if interlace == 0 {
        let scanlines = unfilter_scanlines(&raw, w, h, bits_per_pixel)?;
        expand_pass_pixels(
            &scanlines,
            &fmt,
            PassGrid {
                width: w,
                height: h,
                x_start: 0,
                x_step: 1,
                y_start: 0,
                y_step: 1,
            },
            &mut pixels,
        )?;
    } else {
        // Adam7 7-pass interlacing.
        const X_START: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
        const X_STEP: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
        const Y_START: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
        const Y_STEP: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];

        let mut raw_off = 0_usize;
        for pass in 0..7 {
            if w <= X_START[pass] || h <= Y_START[pass] {
                continue;
            }
            let pw = (w - X_START[pass]).div_ceil(X_STEP[pass]);
            let ph = (h - Y_START[pass]).div_ceil(Y_STEP[pass]);
            let row_bytes = (pw * bits_per_pixel).div_ceil(8);
            let pass_bytes = ph * (row_bytes + 1);
            if raw_off + pass_bytes > raw.len() {
                return Err(DecodeError::InvalidPng("truncated Adam7 interlaced pass"));
            }
            let scanlines =
                unfilter_scanlines(&raw[raw_off..raw_off + pass_bytes], pw, ph, bits_per_pixel)?;
            raw_off += pass_bytes;
            expand_pass_pixels(
                &scanlines,
                &fmt,
                PassGrid {
                    width: pw,
                    height: ph,
                    x_start: X_START[pass],
                    x_step: X_STEP[pass],
                    y_start: Y_START[pass],
                    y_step: Y_STEP[pass],
                },
                &mut pixels,
            )?;
        }
    }

    Ok(DecodedPng {
        width,
        height,
        channels: out_channels as u8,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff_u32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xedb8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn make_png_chunk(ctype: [u8; 4], data: &[u8], out: &mut Vec<u8>) {
        out.extend_from_slice(&(u32::try_from(data.len()).unwrap()).to_be_bytes());
        let crc_start = out.len();
        out.extend_from_slice(&ctype);
        out.extend_from_slice(data);
        let crc = crc32(&out[crc_start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    #[test]
    fn inflate_zlib_stored_and_decode_rgb_png() {
        // Build a valid 2x2 RGB PNG using a stored zlib block and filter=1 (Sub).
        let raw_scanlines: Vec<u8> = vec![
            0, 10, 20, 30, 40, 50, 60, // row 0: filter=None
            1, 100, 110, 120, 5, 6, 7, // row 1: filter=Sub -> [100,110,120], [105,116,127]
        ];
        let mut zlib = vec![0x78, 0x01]; // CMF=8/32K, FLG valid
        zlib.push(0x01); // BFINAL=1, BTYPE=0 (stored)
        let len = u16::try_from(raw_scanlines.len()).unwrap();
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines);
        zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2_u32.to_be_bytes());
        ihdr.extend_from_slice(&2_u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        make_png_chunk(*b"IHDR", &ihdr, &mut png);
        make_png_chunk(*b"IDAT", &zlib, &mut png);
        make_png_chunk(*b"IEND", &[], &mut png);

        let img = decode_png(&png).expect("decode RGB PNG");
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.channels, 3);
        assert_eq!(
            img.pixels,
            vec![10, 20, 30, 40, 50, 60, 100, 110, 120, 105, 116, 127]
        );
    }

    #[test]
    fn decode_real_upstream_png_asset() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../model/cards/assets/10_of_spades.png");
        let bytes = std::fs::read(&path).expect("read upstream 10_of_spades.png");
        let img = decode_png(&bytes).expect("decode real upstream PNG");
        assert!(img.width > 0 && img.height > 0);
        assert!(matches!(img.channels, 1 | 3 | 4));
        assert_eq!(
            img.pixels.len(),
            usize::try_from(img.width).unwrap()
                * usize::try_from(img.height).unwrap()
                * usize::from(img.channels)
        );
    }
}

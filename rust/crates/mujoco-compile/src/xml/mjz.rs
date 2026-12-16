// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust `.mjz` (ZIP archive) reader and writer (`src/xml/mjz/*.cc` port).
//!
//! Zero external dependencies (`#![forbid(unsafe_code)]`):
//! - Standard ZIP reader supporting Store (`0`) and RFC 1951 DEFLATE (`8`, reusing
//!   [`crate::zlib_png::inflate_raw`]), IEEE 802.3 CRC-32 verification, decompression-bomb size
//!   caps, and path-traversal protection.
//! - Standard ZIP writer supporting Store (`0`) and RFC 1951 DEFLATE (`8`, LZ77 + fixed Huffman
//!   encoding), collecting and rewriting asset paths matching `src/xml/mjz/mjz_encoder.cc`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::missing_errors_doc,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use crate::spec::MjSpec;
use crate::vfs::{FilePath, MjVfs, load_resource_optional};
use crate::xml::dom::{XmlElement, XmlError, XmlNode};
use crate::xml::mjcf_writer::build_mjcf_tree;
use crate::zlib_png::{MAX_INFLATE_BYTES, inflate_raw};

const SIG_LOCAL_HEADER: u32 = 0x0403_4b50;
const SIG_CENTRAL_DIR: u32 = 0x0201_4b50;
const SIG_EOCD: u32 = 0x0605_4b50;
const METHOD_STORE: u16 = 0;
const METHOD_DEFLATE: u16 = 8;

/// Compute standard IEEE 802.3 / PKZIP CRC-32 checksum.
#[must_use]
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Return `true` if `bytes` begins with a ZIP local-file-header (`PK\x03\x04`) or empty-archive
/// EOCD (`PK\x05\x06`) signature.
#[must_use]
pub fn is_zip_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && bytes[0] == b'P'
        && bytes[1] == b'K'
        && ((bytes[2] == 3 && bytes[3] == 4) || (bytes[2] == 5 && bytes[3] == 6))
}

#[inline]
fn read_u16_le(data: &[u8], off: usize) -> Result<u16, XmlError> {
    let slice = data
        .get(off..off + 2)
        .ok_or_else(|| XmlError::new("mjz: truncated ZIP archive"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(data: &[u8], off: usize) -> Result<u32, XmlError> {
    let slice = data
        .get(off..off + 4)
        .ok_or_else(|| XmlError::new("mjz: truncated ZIP archive"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Normalize a ZIP member name and reject path-traversal (`..` escaping root or absolute paths).
fn sanitize_zip_member_name(raw: &str) -> Result<String, XmlError> {
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') || normalized.contains(':') {
        return Err(XmlError::new(format!(
            "mjz: unsafe absolute entry path '{raw}'"
        )));
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in normalized.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(XmlError::new(format!(
                        "mjz: path traversal entry '{raw}' rejected"
                    )));
                }
            }
            other => parts.push(other),
        }
    }
    Ok(parts.join("/"))
}

/// Extract all non-directory files from a ZIP archive byte slice into a map of normalized path -> bytes.
pub fn extract_zip_entries(bytes: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, XmlError> {
    if bytes.len() < 22 {
        return Err(XmlError::new("mjz: archive too small to be a valid ZIP"));
    }

    // Locate End-of-Central-Directory record scanning backward up to 65557 bytes.
    let min_pos = bytes.len().saturating_sub(22 + 65535);
    let mut eocd_pos: Option<usize> = None;
    for pos in (min_pos..=bytes.len() - 22).rev() {
        if read_u32_le(bytes, pos)? == SIG_EOCD {
            let comment_len = usize::from(read_u16_le(bytes, pos + 20)?);
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd =
        eocd_pos.ok_or_else(|| XmlError::new("mjz: missing ZIP end-of-central-directory"))?;

    let total_entries = usize::from(read_u16_le(bytes, eocd + 10)?);
    let cd_size = read_u32_le(bytes, eocd + 12)? as usize;
    let cd_offset = read_u32_le(bytes, eocd + 16)? as usize;

    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&end| end <= eocd)
        .ok_or_else(|| XmlError::new("mjz: ZIP central directory out of bounds"))?;

    let mut entries = BTreeMap::new();
    let mut cursor = cd_offset;
    let mut total_uncomp: usize = 0;

    for _ in 0..total_entries {
        if cursor + 46 > cd_end {
            return Err(XmlError::new("mjz: truncated central directory entry"));
        }
        if read_u32_le(bytes, cursor)? != SIG_CENTRAL_DIR {
            return Err(XmlError::new("mjz: invalid central directory signature"));
        }
        let method = read_u16_le(bytes, cursor + 10)?;
        let expected_crc = read_u32_le(bytes, cursor + 16)?;
        let comp_size = read_u32_le(bytes, cursor + 20)? as usize;
        let uncomp_size = read_u32_le(bytes, cursor + 24)? as usize;
        let name_len = usize::from(read_u16_le(bytes, cursor + 28)?);
        let extra_len = usize::from(read_u16_le(bytes, cursor + 30)?);
        let comment_len = usize::from(read_u16_le(bytes, cursor + 32)?);
        let local_offset = read_u32_le(bytes, cursor + 42)? as usize;

        let name_end = cursor + 46 + name_len;
        let next_cursor = name_end + extra_len + comment_len;
        if next_cursor > cd_end {
            return Err(XmlError::new("mjz: central directory entry exceeds bounds"));
        }
        let raw_name = std::str::from_utf8(&bytes[cursor + 46..name_end])
            .map_err(|_| XmlError::new("mjz: non-UTF-8 entry name in ZIP archive"))?;
        cursor = next_cursor;

        if raw_name.ends_with('/') || raw_name.ends_with('\\') {
            continue;
        }
        let clean_name = sanitize_zip_member_name(raw_name)?;
        if clean_name.is_empty() {
            continue;
        }

        // Read local file header.
        if local_offset + 30 > bytes.len() {
            return Err(XmlError::new("mjz: local file header out of bounds"));
        }
        if read_u32_le(bytes, local_offset)? != SIG_LOCAL_HEADER {
            return Err(XmlError::new("mjz: invalid local file header signature"));
        }
        let l_name_len = usize::from(read_u16_le(bytes, local_offset + 26)?);
        let l_extra_len = usize::from(read_u16_le(bytes, local_offset + 28)?);
        let data_start = local_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(l_name_len))
            .and_then(|v| v.checked_add(l_extra_len))
            .ok_or_else(|| XmlError::new("mjz: local header offset overflow"))?;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| XmlError::new("mjz: compressed payload out of bounds"))?;
        let payload = &bytes[data_start..data_end];

        if uncomp_size > MAX_INFLATE_BYTES {
            return Err(XmlError::new(format!(
                "mjz: entry '{clean_name}' exceeds decompression safety limit"
            )));
        }
        total_uncomp = total_uncomp
            .checked_add(uncomp_size)
            .ok_or_else(|| XmlError::new("mjz: total uncompressed archive size overflows usize"))?;
        if total_uncomp > MAX_INFLATE_BYTES {
            return Err(XmlError::new(
                "mjz: total archive size exceeds decompression safety limit",
            ));
        }

        let content = match method {
            METHOD_STORE => payload.to_vec(),
            METHOD_DEFLATE => inflate_raw(payload, uncomp_size.max(1)).map_err(|e| {
                XmlError::new(format!("mjz: failed to inflate '{clean_name}': {e}"))
            })?,
            other => {
                return Err(XmlError::new(format!(
                    "mjz: unsupported ZIP compression method {other} for '{clean_name}'"
                )));
            }
        };

        if content.len() != uncomp_size {
            return Err(XmlError::new(format!(
                "mjz: size mismatch for '{clean_name}' (expected {uncomp_size}, got {})",
                content.len()
            )));
        }
        let actual_crc = crc32(&content);
        if actual_crc != expected_crc {
            return Err(XmlError::new(format!(
                "mjz: CRC-32 mismatch for '{clean_name}' (expected {expected_crc:#010x}, got {actual_crc:#010x})"
            )));
        }
        entries.insert(clean_name, content);
    }

    Ok(entries)
}

/// Parse an `.mjz` (ZIP) archive from raw bytes, returning the parsed [`MjSpec`] and an [`MjVfs`]
/// populated with all archive assets ready for [`crate::compile_spec`].
pub fn parse_mjz_bytes(
    bytes: &[u8],
    archive_name: Option<&str>,
) -> Result<(MjSpec, MjVfs), XmlError> {
    let entries = extract_zip_entries(bytes)?;
    if entries.is_empty() {
        return Err(XmlError::new("mjz: archive contains no files"));
    }

    let stem = archive_name
        .map(|n| FilePath::new(FilePath::new(n).strip_path()).strip_ext())
        .unwrap_or_default();

    // Candidate order matching `src/xml/mjz/mjz_decoder.cc:43-48`.
    let mut candidates = vec!["model.xml".to_owned()];
    if !stem.is_empty() {
        candidates.push(format!("{stem}.xml"));
        candidates.push(format!("{stem}/{stem}.xml"));
        candidates.push(format!("{stem}/model.xml"));
    }

    let entry_xml = candidates
        .into_iter()
        .find(|cand| entries.contains_key(cand))
        .or_else(|| {
            // Fallback when raw bytes have no filename: single root `.xml` entry.
            let root_xmls: Vec<&String> = entries
                .keys()
                .filter(|k| !k.contains('/') && k.to_ascii_lowercase().ends_with(".xml"))
                .collect();
            if root_xmls.len() == 1 {
                Some(root_xmls[0].clone())
            } else {
                None
            }
        })
        .ok_or_else(|| {
            XmlError::new(format!(
                "mjz: no model XML found in archive '{}'",
                archive_name.unwrap_or("<memory>")
            ))
        })?;

    let mut vfs = MjVfs::new();
    for (name, data) in entries {
        vfs.add_buffer(&name, data)
            .map_err(|e| XmlError::new(format!("mjz: VFS error: {e}")))?;
    }

    let spec = crate::xml::parse_xml_file(&entry_xml, Some(&vfs))?;
    Ok((spec, vfs))
}

/// Load and parse an `.mjz` archive from disk (`mj_parseXML` `.mjz` decoder).
pub fn parse_mjz_file(path: impl AsRef<Path>) -> Result<(MjSpec, MjVfs), XmlError> {
    let p = path.as_ref();
    let bytes = fs::read(p)
        .map_err(|e| XmlError::new(format!("mjz: failed to read '{}': {e}", p.display())))?;
    let name = p.to_string_lossy();
    parse_mjz_bytes(&bytes, Some(name.as_ref()))
}

// ------------------------------------ MJZ Encoder & ZIP Writer -----------------------------------

fn sanitize_archive_path(raw: &str) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    // Collapse `.` and `..` and strip any leading `/` or `..`.
    let reduced = FilePath::path_reduce(&s);
    reduced.trim_start_matches('/').clone_into(&mut s);
    while s.starts_with("../") {
        s.drain(..3);
    }
    if s == ".." || s == "." {
        s.clear();
    }
    s
}

#[derive(Hash, PartialEq, Eq)]
struct RewriteKey {
    tag: String,
    file: String,
    name: String,
}

struct PackedAsset {
    source_dir: String,
    disk_path: String,
}

fn apply_rewrites(elem: &mut XmlElement, rewrites: &HashMap<RewriteKey, String>) {
    if rewrites.is_empty() {
        return;
    }
    let elem_name = elem.attr("name").unwrap_or("").to_owned();
    for (k, v) in &mut elem.attrs {
        if k.starts_with("file") || k == "meshdir" || k == "texturedir" {
            let key = RewriteKey {
                tag: elem.tag.clone(),
                file: v.clone(),
                name: elem_name.clone(),
            };
            if let Some(new_val) = rewrites.get(&key) {
                new_val.clone_into(v);
            }
        }
    }
    for node in &mut elem.children {
        if let XmlNode::Element(child) = node {
            apply_rewrites(child, rewrites);
        }
    }
}

/// Serialize `spec` and all referenced disk/VFS assets into a compressed `.mjz` (ZIP) byte buffer
/// matching `src/xml/mjz/mjz_encoder.cc`.
pub fn save_mjz_bytes(spec: &MjSpec, vfs: Option<&MjVfs>) -> Result<Vec<u8>, XmlError> {
    let mesh_dir = sanitize_archive_path(&spec.compiler.meshdir);
    let texture_dir = sanitize_archive_path(&spec.compiler.texturedir);

    let mut rewrites: HashMap<RewriteKey, String> = HashMap::new();
    let mut archive_entries: BTreeMap<String, PackedAsset> = BTreeMap::new();
    let mut archived_paths: HashMap<(String, String), String> = HashMap::new();

    let mut add_rewrite = |tag: &str, orig: &str, name: &str, target: &str| {
        if orig != target {
            rewrites.insert(
                RewriteKey {
                    tag: tag.to_owned(),
                    file: orig.to_owned(),
                    name: name.to_owned(),
                },
                target.to_owned(),
            );
        }
    };

    let mut process = |raw_file: &str, elem_name: &str, use_meshdir: bool, tag: &str| {
        if raw_file.is_empty() {
            return;
        }
        let file_str = if spec.strippath {
            FilePath::new(raw_file).strip_path().to_owned()
        } else {
            raw_file.to_owned()
        };
        let prefix_dir = if use_meshdir {
            spec.compiler.meshdir.as_str()
        } else {
            spec.compiler.texturedir.as_str()
        };
        let root_dir = if use_meshdir {
            mesh_dir.as_str()
        } else {
            texture_dir.as_str()
        };

        let is_uri = file_str.contains(':');
        let raw_fp = FilePath::new(&file_str);
        let full_spec_path = if !is_uri && !raw_fp.is_abs() {
            FilePath::combine(prefix_dir, &file_str)
        } else {
            raw_fp
        };
        let full_path = if !is_uri && !full_spec_path.is_abs() {
            FilePath::combine(&spec.modelfiledir, full_spec_path.as_str())
        } else {
            full_spec_path.clone()
        };

        let key = (root_dir.to_owned(), full_path.as_str().to_owned());
        if let Some(existing) = archived_paths.get(&key) {
            add_rewrite(tag, raw_file, elem_name, existing);
            if file_str != raw_file {
                add_rewrite(tag, &file_str, elem_name, existing);
            }
            return;
        }

        let localized = sanitize_archive_path(&file_str);
        let mut candidate = localized.clone();
        let parent = FilePath::new(&localized).dir();
        let base = FilePath::new(&localized).strip_path().to_owned();
        let ext = FilePath::new(&base).ext_lower();
        let stem = FilePath::new(&base).strip_ext();

        let mut i = 0_usize;
        loop {
            let arch = if root_dir.is_empty() {
                candidate.clone()
            } else {
                FilePath::combine(root_dir, &candidate).as_str().to_owned()
            };
            if let std::collections::btree_map::Entry::Vacant(entry) = archive_entries.entry(arch) {
                add_rewrite(tag, raw_file, elem_name, &candidate);
                if file_str != raw_file {
                    add_rewrite(tag, &file_str, elem_name, &candidate);
                }
                archived_paths.insert(key, candidate);
                entry.insert(PackedAsset {
                    source_dir: spec.modelfiledir.clone(),
                    disk_path: full_spec_path.as_str().to_owned(),
                });
                break;
            }
            let renamed = format!("{stem}_{i}{ext}");
            candidate = if parent.is_empty() {
                renamed
            } else {
                format!("{parent}{renamed}")
            };
            i += 1;
        }
    };

    for m in &spec.meshes {
        process(&m.file, &m.name, true, "mesh");
    }
    for hf in &spec.hfields {
        process(&hf.file, &hf.name, true, "hfield");
    }
    for sk in &spec.skins {
        process(&sk.file, &sk.name, true, "skin");
    }
    for t in &spec.textures {
        process(&t.file, &t.name, false, "texture");
        for cf in &t.cubefiles {
            process(cf, &t.name, false, "texture");
        }
    }

    add_rewrite("compiler", &spec.compiler.meshdir, "", &mesh_dir);
    add_rewrite("compiler", &spec.compiler.texturedir, "", &texture_dir);

    let mut root = build_mjcf_tree(spec)?;
    apply_rewrites(&mut root, &rewrites);
    let xml = root.to_xml_string(true);

    let mut files: Vec<(String, Vec<u8>)> = Vec::with_capacity(1 + archive_entries.len());
    files.push(("model.xml".to_owned(), xml.into_bytes()));

    for (arch_path, entry) in archive_entries {
        let full = FilePath::combine(&entry.source_dir, &entry.disk_path);
        if let Ok(data) = load_resource_optional(vfs, full.as_str()) {
            files.push((arch_path, data));
        }
    }

    Ok(build_zip_archive(&files))
}

/// Save `spec` and its assets directly to an `.mjz` file on disk.
pub fn save_mjz_file(
    spec: &MjSpec,
    path: impl AsRef<Path>,
    vfs: Option<&MjVfs>,
) -> Result<(), XmlError> {
    let bytes = save_mjz_bytes(spec, vfs)?;
    fs::write(path.as_ref(), bytes).map_err(|e| {
        XmlError::new(format!(
            "mjz: failed to write '{}': {e}",
            path.as_ref().display()
        ))
    })
}

/// Build a standard PKZIP byte stream from `(path, bytes)` entries using Store or fixed-Huffman DEFLATE.
#[must_use]
pub fn build_zip_archive(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    struct CdRecord {
        name: Vec<u8>,
        method: u16,
        crc: u32,
        comp_size: u32,
        uncomp_size: u32,
        local_offset: u32,
    }

    let mut out = Vec::new();
    let mut records = Vec::with_capacity(files.len());

    for (name, data) in files {
        let local_offset = out.len() as u32;
        let checksum = crc32(data);
        let uncomp_size = data.len() as u32;

        let deflated = deflate_fixed(data);
        let (method, payload): (u16, &[u8]) = if deflated.len() < data.len() {
            (METHOD_DEFLATE, &deflated)
        } else {
            (METHOD_STORE, data)
        };
        let comp_size = payload.len() as u32;
        let name_bytes = name.as_bytes();

        // Local file header (30 bytes + filename).
        out.extend_from_slice(&SIG_LOCAL_HEADER.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes()); // version needed: 2.0
        out.extend_from_slice(&0_u16.to_le_bytes()); // flags
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&comp_size.to_le_bytes());
        out.extend_from_slice(&uncomp_size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(payload);

        records.push(CdRecord {
            name: name_bytes.to_vec(),
            method,
            crc: checksum,
            comp_size,
            uncomp_size,
            local_offset,
        });
    }

    let cd_offset = out.len() as u32;
    for rec in &records {
        out.extend_from_slice(&SIG_CENTRAL_DIR.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0_u16.to_le_bytes()); // flags
        out.extend_from_slice(&rec.method.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        out.extend_from_slice(&rec.crc.to_le_bytes());
        out.extend_from_slice(&rec.comp_size.to_le_bytes());
        out.extend_from_slice(&rec.uncomp_size.to_le_bytes());
        out.extend_from_slice(&(rec.name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0_u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0_u16.to_le_bytes()); // disk start
        out.extend_from_slice(&0_u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&0_u32.to_le_bytes()); // external attrs
        out.extend_from_slice(&rec.local_offset.to_le_bytes());
        out.extend_from_slice(&rec.name);
    }
    let cd_size = out.len() as u32 - cd_offset;

    // End of central directory record (22 bytes).
    out.extend_from_slice(&SIG_EOCD.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0_u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&(records.len() as u16).to_le_bytes());
    out.extend_from_slice(&(records.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // comment len

    out
}

// ------------------------------------ Pure-Rust RFC 1951 DEFLATE Encoder -------------------------

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, nbits: u32) {
        self.buf |= u64::from(val) << self.bits;
        self.bits += nbits;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    fn write_huff(&mut self, code_msb: u32, nbits: u32) {
        // RFC 1951 Huffman codes are emitted MSB-first into LSB-first bitstream.
        let mut rev = 0_u32;
        for i in 0..nbits {
            rev = (rev << 1) | ((code_msb >> i) & 1);
        }
        self.write_bits(rev, nbits);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xff) as u8);
        }
        self.out
    }
}

fn write_fixed_litlen(bw: &mut BitWriter, sym: u32) {
    match sym {
        0..=143 => bw.write_huff(0b0011_0000 + sym, 8),
        144..=255 => bw.write_huff(0b1_1001_0000 + (sym - 144), 9),
        256..=279 => bw.write_huff(sym - 256, 7),
        280..=287 => bw.write_huff(0b1100_0000 + (sym - 280), 8),
        _ => unreachable!(),
    }
}

/// Compress `input` into a single final RFC 1951 fixed-Huffman DEFLATE block with LZ77 matching.
fn deflate_fixed(input: &[u8]) -> Vec<u8> {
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
    const HASH_BITS: usize = 13;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const HASH_MASK: usize = HASH_SIZE - 1;
    const MAX_DIST: usize = 32768;

    let mut bw = BitWriter::new(input.len() / 2 + 16);
    bw.write_bits(1, 1); // BFINAL = 1
    bw.write_bits(1, 2); // BTYPE = 01 (fixed Huffman)

    let mut head = vec![u32::MAX; HASH_SIZE];
    let n = input.len();
    let mut pos = 0_usize;

    let hash3 = |i: usize| -> usize {
        let a = usize::from(input[i]);
        let b = usize::from(input[i + 1]);
        let c = usize::from(input[i + 2]);
        ((a << 10) ^ (b << 5) ^ c) & HASH_MASK
    };

    while pos < n {
        let mut best_len = 0_usize;
        let mut best_dist = 0_usize;

        if pos + 3 <= n {
            let h = hash3(pos);
            let prev = head[h];
            head[h] = pos as u32;
            if prev != u32::MAX {
                let p = prev as usize;
                let dist = pos - p;
                if dist > 0 && dist <= MAX_DIST {
                    let max_len = (n - pos).min(258);
                    let mut len = 0;
                    while len < max_len && input[p + len] == input[pos + len] {
                        len += 1;
                    }
                    if len >= 3 {
                        best_len = len;
                        best_dist = dist;
                    }
                }
            }
        }

        if best_len >= 3 {
            let lidx = match LEN_BASE.binary_search(&best_len) {
                Ok(i) => i,
                Err(i) => i - 1,
            };
            write_fixed_litlen(&mut bw, 257 + lidx as u32);
            if LEN_EXTRA[lidx] > 0 {
                bw.write_bits((best_len - LEN_BASE[lidx]) as u32, LEN_EXTRA[lidx]);
            }

            let didx = match DIST_BASE.binary_search(&best_dist) {
                Ok(i) => i,
                Err(i) => i - 1,
            };
            bw.write_huff(didx as u32, 5);
            if DIST_EXTRA[didx] > 0 {
                bw.write_bits((best_dist - DIST_BASE[didx]) as u32, DIST_EXTRA[didx]);
            }

            // Insert skipped positions into hash table for better compression.
            let end = (pos + best_len).min(n.saturating_sub(2));
            for k in (pos + 1)..end {
                head[hash3(k)] = k as u32;
            }
            pos += best_len;
        } else {
            write_fixed_litlen(&mut bw, u32::from(input[pos]));
            pos += 1;
        }
    }

    write_fixed_litlen(&mut bw, 256); // end-of-block
    bw.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_and_zip_deflate_roundtrip() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);

        let payload = b"hello mujoco! hello mujoco! hello mujoco! ".repeat(50);
        let zip = build_zip_archive(&[
            ("model.xml".to_owned(), payload.clone()),
            ("sub/data.bin".to_owned(), vec![1, 2, 3, 4, 5]),
        ]);
        assert!(is_zip_bytes(&zip));
        let extracted = extract_zip_entries(&zip).expect("extract zip");
        assert_eq!(
            extracted.get("model.xml").map(Vec::as_slice),
            Some(payload.as_slice())
        );
        assert_eq!(
            extracted.get("sub/data.bin").map(Vec::as_slice),
            Some(&[1, 2, 3, 4, 5][..])
        );
    }

    #[test]
    fn rejects_zip_path_traversal() {
        assert!(sanitize_zip_member_name("../evil.xml").is_err());
        assert!(sanitize_zip_member_name("/etc/passwd").is_err());
        assert_eq!(
            sanitize_zip_member_name("sub\\a/../model.xml").unwrap(),
            "sub/model.xml"
        );
    }
}

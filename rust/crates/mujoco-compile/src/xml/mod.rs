// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust MuJoCo 4.1+ XML (MJCF), URDF, and MJZ (ZIP) parsers and serializers
//! (`src/xml/` port).
//!
//! Zero external dependencies (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]
#![allow(clippy::missing_errors_doc)]

pub mod dom;
pub mod mjcf_reader;
pub mod mjcf_writer;
pub mod mjz;
pub mod schema;
pub mod urdf_reader;

use std::path::Path;

use mujoco_engine::support::load_model_mjb;
use mujoco_types::MjModel;

use crate::ModelFormat;
use crate::compile::compile_spec;
use crate::defaults::SpecError;
use crate::spec::MjSpec;
use crate::vfs::{FilePath, MjVfs, load_resource_optional};

pub use dom::{MAX_XML_DEPTH, XmlDoc, XmlElement, XmlError, XmlNode};
pub use mjcf_reader::{parse_mjcf_file, parse_mjcf_str};
pub use mjcf_writer::{save_xml_file, save_xml_string};
pub use mjz::{
    build_zip_archive, crc32, extract_zip_entries, is_zip_bytes, parse_mjz_bytes, parse_mjz_file,
    save_mjz_bytes, save_mjz_file,
};
pub use schema::MjcfSchema;
pub use urdf_reader::{UrdfOptions, parse_urdf_file, parse_urdf_str, parse_urdf_str_with_options};

/// Detect the [`ModelFormat`] of an in-memory buffer and optional filename hint.
#[must_use]
pub fn detect_format(bytes: &[u8], path: Option<&str>) -> Option<ModelFormat> {
    if is_zip_bytes(bytes) {
        return Some(ModelFormat::Mjz);
    }
    if bytes.len() >= 20
        && i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            == mujoco_types::MJB_HEADER_ID
    {
        return Some(ModelFormat::Mjb);
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let trimmed = text.trim_start_matches('\u{feff}').trim_start();
        if let Some(root_tag) = sniff_xml_root_tag(trimmed) {
            if root_tag.eq_ignore_ascii_case("mujoco") {
                return Some(ModelFormat::Mjcf);
            }
            if root_tag.eq_ignore_ascii_case("robot") {
                return Some(ModelFormat::Urdf);
            }
        }
    }
    if let Some(p) = path {
        match FilePath::new(p).ext_lower().as_str() {
            ".mjz" | ".zip" => return Some(ModelFormat::Mjz),
            ".mjb" => return Some(ModelFormat::Mjb),
            ".urdf" => return Some(ModelFormat::Urdf),
            ".xml" | ".mjcf" => return Some(ModelFormat::Mjcf),
            _ => {}
        }
    }
    None
}

fn sniff_xml_root_tag(mut s: &str) -> Option<&str> {
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix("<?") {
            let end = rest.find("?>")?;
            s = &rest[end + 2..];
        } else if let Some(rest) = s.strip_prefix("<!--") {
            let end = rest.find("-->")?;
            s = &rest[end + 3..];
        } else if let Some(rest) = s
            .strip_prefix("<!DOCTYPE")
            .or_else(|| s.strip_prefix("<!doctype"))
        {
            let end = rest.find('>')?;
            s = &rest[end + 1..];
        } else if let Some(rest) = s.strip_prefix('<') {
            let len = rest
                .bytes()
                .take_while(|&b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':' | b'.')
                })
                .count();
            return (len > 0).then_some(&rest[..len]);
        } else {
            return None;
        }
    }
}

/// Parse an MJCF (`<mujoco>`) or URDF (`<robot>`) XML string into an [`MjSpec`]
/// (`mj_parseXMLString`).
pub fn parse_xml_str(xml: &str, vfs: Option<&MjVfs>) -> Result<MjSpec, XmlError> {
    parse_xml_str_with_context(xml, "", "", vfs)
}

pub(crate) fn parse_xml_str_with_context(
    xml: &str,
    modelfiledir: &str,
    filename: &str,
    vfs: Option<&MjVfs>,
) -> Result<MjSpec, XmlError> {
    let doc = XmlDoc::parse(xml)?;
    if doc.root.tag.eq_ignore_ascii_case("mujoco") {
        mjcf_reader::parse_mjcf_root(doc.root, modelfiledir, filename, vfs)
    } else if doc.root.tag.eq_ignore_ascii_case("robot") {
        urdf_reader::parse_urdf_root(&doc.root, modelfiledir, &UrdfOptions::default())
    } else {
        Err(XmlError::at_elem(
            &doc.root,
            format!("Unrecognized XML model type: '{}'", doc.root.tag),
        ))
    }
}

/// Parse an MJCF or URDF XML file from `vfs` or disk into an [`MjSpec`] (`mj_parseXML`).
pub fn parse_xml_file(path: impl AsRef<Path>, vfs: Option<&MjVfs>) -> Result<MjSpec, XmlError> {
    let raw_path = path.as_ref().to_string_lossy();
    let reduced = FilePath::new(&raw_path);
    let bytes = load_resource_optional(vfs, reduced.as_str())
        .map_err(|e| XmlError::new(format!("ParseXML: {e}")))?;
    if bytes.is_empty() {
        return Err(XmlError::new(format!(
            "ParseXML: empty file '{}'",
            reduced.as_str()
        )));
    }
    let xml = String::from_utf8(bytes).map_err(|e| {
        XmlError::new(format!(
            "ParseXML: invalid UTF-8 in '{}': {e}",
            reduced.as_str()
        ))
    })?;
    parse_xml_str_with_context(&xml, &reduced.dir(), reduced.as_str(), vfs)
}

/// Parse and compile an MJCF or URDF XML string into a runtime [`MjModel`].
pub fn load_model_xml_str(xml: &str, vfs: Option<&MjVfs>) -> Result<MjModel, SpecError> {
    let spec = parse_xml_str(xml, vfs)?;
    compile_spec(&spec, vfs)
}

/// Load and compile a model file (`.xml`, `.mjcf`, `.urdf`, `.mjz`, `.zip`, or `.mjb`)
/// from `vfs` or disk into a runtime [`MjModel`] (`mj_loadXML`).
pub fn load_model_xml(path: impl AsRef<Path>, vfs: Option<&MjVfs>) -> Result<MjModel, SpecError> {
    let p = path.as_ref();
    let raw_path = p.to_string_lossy();
    let reduced = FilePath::new(&raw_path);
    let bytes = load_resource_optional(vfs, reduced.as_str())
        .map_err(|e| SpecError::new(format!("load_model_xml: {e}")))?;

    match detect_format(&bytes, Some(reduced.as_str())) {
        Some(ModelFormat::Mjz) => load_model_mjz_bytes(&bytes, Some(reduced.as_str())),
        Some(ModelFormat::Mjb) => {
            load_model_mjb(&bytes).map_err(|e| SpecError::new(format!("MJB load failed: {e}")))
        }
        _ => {
            if bytes.is_empty() {
                return Err(SpecError::new(format!(
                    "ParseXML: empty file '{}'",
                    reduced.as_str()
                )));
            }
            let xml = String::from_utf8(bytes).map_err(|e| {
                SpecError::new(format!(
                    "ParseXML: invalid UTF-8 in '{}': {e}",
                    reduced.as_str()
                ))
            })?;
            let spec = parse_xml_str_with_context(&xml, &reduced.dir(), reduced.as_str(), vfs)?;
            compile_spec(&spec, vfs)
        }
    }
}

/// Parse and compile a URDF XML string into a runtime [`MjModel`].
pub fn load_model_urdf_str(xml: &str, vfs: Option<&MjVfs>) -> Result<MjModel, SpecError> {
    let spec = parse_urdf_str(xml)?;
    compile_spec(&spec, vfs)
}

/// Parse and compile a URDF file into a runtime [`MjModel`].
pub fn load_model_urdf(path: impl AsRef<Path>, vfs: Option<&MjVfs>) -> Result<MjModel, SpecError> {
    let spec = parse_urdf_file(path, vfs)?;
    compile_spec(&spec, vfs)
}

/// Extract, parse, and compile an `.mjz` (ZIP) archive from raw bytes into a runtime [`MjModel`].
pub fn load_model_mjz_bytes(
    bytes: &[u8],
    archive_name: Option<&str>,
) -> Result<MjModel, SpecError> {
    let (spec, vfs) = parse_mjz_bytes(bytes, archive_name)?;
    compile_spec(&spec, Some(&vfs))
}

/// Load, parse, and compile an `.mjz` (ZIP) archive from disk into a runtime [`MjModel`].
pub fn load_model_mjz(path: impl AsRef<Path>) -> Result<MjModel, SpecError> {
    let (spec, vfs) = parse_mjz_file(path)?;
    compile_spec(&spec, Some(&vfs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::loaders::decode_mesh_bytes;
    use crate::zlib_png::decode_png;

    #[test]
    fn malformed_inputs_return_typed_errors_without_panicking() {
        // 1. Malformed MJCF / XML strings.
        for bad_xml in [
            "",
            "   ",
            "<",
            "<mujoco><worldbody><body",
            "<mujoco><worldbody><geom type='box' size='nan'/></worldbody></mujoco>",
            "<mujoco><worldbody><geom type='mesh'/></worldbody></mujoco>",
            "<mujoco><include file='nonexistent_vfs_target.xml'/></mujoco>",
            "<mujoco><unknown_section/></mujoco>",
        ] {
            assert!(
                load_model_xml_str(bad_xml, None).is_err(),
                "expected Err for bad XML: {bad_xml:?}"
            );
        }

        // 2. Malformed URDF strings.
        for bad_urdf in [
            "",
            "<robot>",
            "<robot name='r'><joint name='j' type='revolute'/></robot>",
            "<robot name='r'><link name='a'><inertial><mass value='nan'/></inertial></link></robot>",
        ] {
            assert!(
                load_model_urdf_str(bad_urdf, None).is_err(),
                "expected Err for bad URDF: {bad_urdf:?}"
            );
        }

        // 3. Malformed binary buffers (MJZ, MJB via VFS, STL, OBJ, MSH, PLY, PNG).
        let garbage_cases: &[&[u8]] = &[
            b"",
            b"PK\x03\x04",
            b"PK\x05\x06\x00\x00\x00\x00\x00\x00\x00\x00",
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR",
            b"solid broken\nfacet normal 0 0 1\nouter loop\nvertex 0 0\nendloop",
            b"v 0 0 0\nf 1 2 99999999\n",
            b"ply\nformat binary_little_endian 1.0\nelement vertex 100\nproperty float x\nend_header\n",
            &[0xff_u8; 96],
        ];
        for (i, buf) in garbage_cases.iter().enumerate() {
            assert!(load_model_mjz_bytes(buf, Some("bad.mjz")).is_err());
            assert!(decode_png(buf).is_err());
            for ext in [".stl", ".obj", ".msh", ".ply"] {
                if let Ok(raw) = decode_mesh_bytes(ext, buf) {
                    assert!(
                        raw.vert.is_empty(),
                        "case {i} ext {ext} should fail or yield empty mesh"
                    );
                }
            }
            let mut vfs = MjVfs::new();
            let name = format!("bad_{i}.mjb");
            vfs.add_buffer(&name, (*buf).to_vec()).expect("add buffer");
            assert!(load_model_xml(&name, Some(&vfs)).is_err());
        }

        // 4. VFS-only in-memory XML loading works without touching the OS filesystem.
        let mut vfs = MjVfs::new();
        vfs.add_buffer(
            "mem/model.xml",
            b"<mujoco><worldbody><body pos='0 0 1'><freejoint/><geom type='sphere' size='0.1' mass='1'/></body></worldbody></mujoco>".to_vec(),
        )
        .expect("add mem model");
        let model = load_model_xml("mem/model.xml", Some(&vfs)).expect("compile from VFS");
        assert_eq!(model.nbody, 2);
    }
}

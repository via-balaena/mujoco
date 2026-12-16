// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust GMSH v4.1 and v2.2 (ASCII and binary) mesh decoder
//! (`plugin/gmsh_decoder/gmsh_decoder.cc` port).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::HashMap;

use crate::defaults::SpecError;

/// Decoded GMSH geometry matching `plugin/gmsh_decoder/gmsh_decoder.cc`.
#[derive(Clone, Debug, Default)]
pub(crate) struct DecodedGmsh {
    /// Element dimensionality (`2`: triangles, `3`: tetrahedra).
    pub dim: i32,
    /// Double-precision node coordinates (`3 * nnode`).
    pub node: Vec<f64>,
    /// Element connectivity (`(dim + 1) * nelem`, zero-based into `node`).
    pub elem: Vec<i32>,
    /// Extracted boundary surface vertices (`3 * nbvert`) for 3D meshes, or `node as f32` for 2D.
    pub surface_verts: Vec<f32>,
    /// Extracted boundary triangle faces (`3 * nbface`) for 3D meshes, or `elem` for 2D.
    pub surface_faces: Vec<i32>,
}

/// Return `true` when `bytes` begins with the GMSH `$MeshFormat` magic header.
#[must_use]
pub(crate) fn is_gmsh_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 11 && &bytes[..11] == b"$MeshFormat"
}

fn gmsh_err(msg: &str) -> SpecError {
    SpecError::new(format!("GMSH decoder: {msg}"))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, SpecError> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| gmsh_err("unexpected end of binary GMSH buffer"))?;
    Ok(u64::from_le_bytes(slice.try_into().expect("8 bytes")))
}

fn read_i32_le(buf: &[u8], off: usize) -> Result<i32, SpecError> {
    let slice = buf
        .get(off..off + 4)
        .ok_or_else(|| gmsh_err("unexpected end of binary GMSH buffer"))?;
    Ok(i32::from_le_bytes(slice.try_into().expect("4 bytes")))
}

fn read_f64_le(buf: &[u8], off: usize) -> Result<f64, SpecError> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| gmsh_err("unexpected end of binary GMSH buffer"))?;
    Ok(f64::from_le_bytes(slice.try_into().expect("8 bytes")))
}

/// Skip the single line break (`\n` or `\r\n`) immediately following a section marker.
fn section_start(bytes: &[u8], marker_pos: usize, marker_len: usize) -> usize {
    let mut pos = marker_pos + marker_len;
    if bytes.get(pos) == Some(&b'\r') {
        pos += 1;
    }
    if bytes.get(pos) == Some(&b'\n') {
        pos += 1;
    }
    pos
}

/// Parse an ASCII decimal integer line at the start of a binary GMSH 2.2 section.
/// Returns `(count, byte_offset_after_newline)`.
fn parse_v22_binary_count(section: &[u8], kind: &str) -> Result<(usize, usize), SpecError> {
    let nl = section
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| gmsh_err(&format!("Invalid {kind} header")))?;
    let line_bytes = if nl > 0 && section[nl - 1] == b'\r' {
        &section[..nl - 1]
    } else {
        &section[..nl]
    };
    let line = std::str::from_utf8(line_bytes)
        .map_err(|_| gmsh_err(&format!("Invalid {kind} header")))?
        .trim();
    if line.is_empty() || !line.bytes().all(|b| b.is_ascii_digit()) {
        return Err(gmsh_err(&format!("Invalid number of {kind}")));
    }
    let val: usize = line
        .parse()
        .map_err(|_| gmsh_err(&format!("Invalid number of {kind}")))?;
    Ok((val, nl + 1))
}

fn load_gmsh_41(
    bytes: &[u8],
    binary: i32,
    node_slice: &[u8],
    elem_slice: &[u8],
) -> Result<(i32, Vec<f64>, Vec<i32>), SpecError> {
    const HEADER_SIZE: usize = 52;
    let out_dim: i32;
    let min_node_tag: u64;
    let num_nodes: usize;
    let mut point: Vec<f64>;

    if binary == 0 {
        let text =
            std::str::from_utf8(node_slice).map_err(|_| gmsh_err("Error reading Nodes header"))?;
        let mut it = text.split_whitespace();
        let next_u64 =
            |it: &mut std::str::SplitWhitespace<'_>, msg: &str| -> Result<u64, SpecError> {
                it.next()
                    .ok_or_else(|| gmsh_err(msg))?
                    .parse::<u64>()
                    .map_err(|_| gmsh_err(msg))
            };
        let next_i32 =
            |it: &mut std::str::SplitWhitespace<'_>, msg: &str| -> Result<i32, SpecError> {
                it.next()
                    .ok_or_else(|| gmsh_err(msg))?
                    .parse::<i32>()
                    .map_err(|_| gmsh_err(msg))
            };
        let next_f64 =
            |it: &mut std::str::SplitWhitespace<'_>, msg: &str| -> Result<f64, SpecError> {
                it.next()
                    .ok_or_else(|| gmsh_err(msg))?
                    .parse::<f64>()
                    .map_err(|_| gmsh_err(msg))
            };

        let num_entity_blocks = next_u64(&mut it, "Error reading Nodes header")?;
        let num_nodes_u64 = next_u64(&mut it, "Error reading Nodes header")?;
        min_node_tag = next_u64(&mut it, "Error reading Nodes header")?;
        let max_node_tag = next_u64(&mut it, "Error reading Nodes header")?;
        let entity_dim = next_i32(&mut it, "Error reading Nodes header")?;
        let _entity_tag = next_i32(&mut it, "Error reading Nodes header")?;
        let _parametric = next_i32(&mut it, "Error reading Nodes header")?;
        let num_nodes_in_block = next_u64(&mut it, "Error reading Nodes header")?;

        if num_entity_blocks != 1 || num_nodes_u64 != num_nodes_in_block {
            return Err(gmsh_err("All nodes must be in single block"));
        }
        if max_node_tag != num_nodes_in_block {
            return Err(gmsh_err(
                "Maximum number of nodes must be equal to number of nodes in a block",
            ));
        }
        if !(1..=3).contains(&entity_dim) {
            return Err(gmsh_err("Entity must be 1D, 2D or 3D"));
        }
        if num_nodes_u64 >= (i32::MAX / 3) as u64 {
            return Err(gmsh_err("Invalid number of nodes."));
        }
        out_dim = entity_dim;
        num_nodes = num_nodes_u64 as usize;

        for i in 0..num_nodes {
            let tag = next_u64(&mut it, "Error reading node tags")?;
            if tag != (i as u64) + min_node_tag {
                return Err(gmsh_err("Node tags must be sequential"));
            }
        }

        point = Vec::with_capacity(3 * num_nodes);
        for _ in 0..3 * num_nodes {
            point.push(next_f64(&mut it, "Error reading node coordinates")?);
        }
    } else {
        if node_slice.len() < HEADER_SIZE {
            return Err(gmsh_err("Invalid nodes header"));
        }
        let num_entity_blocks = read_u64_le(node_slice, 0)?;
        let num_nodes_u64 = read_u64_le(node_slice, 8)?;
        min_node_tag = read_u64_le(node_slice, 16)?;
        let _max_node_tag = read_u64_le(node_slice, 24)?;
        let entity_dim = read_i32_le(node_slice, 32)?;
        let _entity_tag = read_i32_le(node_slice, 36)?;
        let _parametric = read_i32_le(node_slice, 40)?;
        let num_nodes_in_block = read_u64_le(node_slice, 44)?;

        if num_entity_blocks != 1 || num_nodes_u64 != num_nodes_in_block {
            return Err(gmsh_err("All nodes must be in single block"));
        }
        if num_nodes_u64 >= (i32::MAX / 3) as u64 {
            return Err(gmsh_err("Invalid number of nodes."));
        }
        if !(1..=3).contains(&entity_dim) {
            return Err(gmsh_err("Entity must be 1D, 2D or 3D"));
        }
        out_dim = entity_dim;
        num_nodes = num_nodes_u64 as usize;

        let needed = (HEADER_SIZE as u64)
            .checked_add(
                num_nodes_u64
                    .checked_mul(32)
                    .ok_or_else(|| gmsh_err("Insufficient byte size of Nodes"))?,
            )
            .ok_or_else(|| gmsh_err("Insufficient byte size of Nodes"))?;
        if (node_slice.len() as u64) < needed {
            return Err(gmsh_err("Insufficient byte size of Nodes"));
        }

        for i in 0..num_nodes {
            let tag = read_u64_le(node_slice, HEADER_SIZE + i * 8)?;
            if tag != (i as u64) + min_node_tag {
                return Err(gmsh_err("Node tags must be sequential"));
            }
        }

        point = Vec::with_capacity(3 * num_nodes);
        let p_off = HEADER_SIZE + 8 * num_nodes;
        for i in 0..3 * num_nodes {
            point.push(read_f64_le(node_slice, p_off + i * 8)?);
        }
    }

    let _ = bytes;
    let mut element: Vec<i32>;

    if binary == 0 {
        let text = std::str::from_utf8(elem_slice)
            .map_err(|_| gmsh_err("Error reading Elements header"))?;
        let mut it = text.split_whitespace();
        let next_u64 =
            |it: &mut std::str::SplitWhitespace<'_>, msg: &str| -> Result<u64, SpecError> {
                it.next()
                    .ok_or_else(|| gmsh_err(msg))?
                    .parse::<u64>()
                    .map_err(|_| gmsh_err(msg))
            };
        let next_i32 =
            |it: &mut std::str::SplitWhitespace<'_>, msg: &str| -> Result<i32, SpecError> {
                it.next()
                    .ok_or_else(|| gmsh_err(msg))?
                    .parse::<i32>()
                    .map_err(|_| gmsh_err(msg))
            };

        let num_entity_blocks = next_u64(&mut it, "Error reading Elements header")?;
        let num_elements_u64 = next_u64(&mut it, "Error reading Elements header")?;
        let _min_elem_tag = next_u64(&mut it, "Error reading Elements header")?;
        let _max_elem_tag = next_u64(&mut it, "Error reading Elements header")?;
        let entity_dim = next_i32(&mut it, "Error reading Elements header")?;
        let _entity_tag = next_i32(&mut it, "Error reading Elements header")?;
        let elem_type = next_i32(&mut it, "Error reading Elements header")?;
        let num_elements_in_block = next_u64(&mut it, "Error reading Elements header")?;

        if num_entity_blocks != 1 || num_elements_u64 != num_elements_in_block {
            return Err(gmsh_err("All elements must be in single block"));
        }
        if entity_dim != out_dim {
            return Err(gmsh_err("Inconsistent dimensionality in Elements"));
        }
        if num_elements_u64 >= (i32::MAX / 4) as u64 {
            return Err(gmsh_err("Invalid numElements."));
        }
        if (entity_dim == 1 && elem_type != 1)
            || (entity_dim == 2 && elem_type != 2)
            || (entity_dim == 3 && elem_type != 4)
        {
            return Err(gmsh_err("Element type inconsistent with dimensionality"));
        }

        let num_elements = num_elements_u64 as usize;
        element = Vec::with_capacity((entity_dim as usize + 1) * num_elements);
        for _ in 0..num_elements {
            let _tag = next_u64(&mut it, "Error reading Elements")?;
            for _ in 0..=entity_dim {
                let nid = next_u64(&mut it, "Error reading Elements")?;
                if nid < min_node_tag || nid - min_node_tag >= num_nodes as u64 {
                    return Err(gmsh_err("Invalid node index in element"));
                }
                element.push((nid - min_node_tag) as i32);
            }
        }
    } else {
        if elem_slice.len() < HEADER_SIZE {
            return Err(gmsh_err("Invalid elements header"));
        }
        let num_entity_blocks = read_u64_le(elem_slice, 0)?;
        let num_elements_u64 = read_u64_le(elem_slice, 8)?;
        let _min_elem_tag = read_u64_le(elem_slice, 16)?;
        let _max_elem_tag = read_u64_le(elem_slice, 24)?;
        let entity_dim = read_i32_le(elem_slice, 32)?;
        let _entity_tag = read_i32_le(elem_slice, 36)?;
        let elem_type = read_i32_le(elem_slice, 40)?;
        let num_elements_in_block = read_u64_le(elem_slice, 44)?;

        if num_entity_blocks != 1 || num_elements_u64 != num_elements_in_block {
            return Err(gmsh_err("All elements must be in single block"));
        }
        if entity_dim != out_dim {
            return Err(gmsh_err("Inconsistent dimensionality in Elements"));
        }
        if (entity_dim == 1 && elem_type != 1)
            || (entity_dim == 2 && elem_type != 2)
            || (entity_dim == 3 && elem_type != 4)
        {
            return Err(gmsh_err("Element type inconsistent with dimensionality"));
        }
        if num_elements_u64 >= (i32::MAX / 4) as u64 {
            return Err(gmsh_err("Invalid numElements."));
        }

        let comps = (entity_dim as u64) + 2;
        let elem_bytes = comps * 8;
        let needed = (HEADER_SIZE as u64)
            .checked_add(
                num_elements_u64
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| gmsh_err("Insufficient byte size of Elements"))?,
            )
            .ok_or_else(|| gmsh_err("Insufficient byte size of Elements"))?;
        if (elem_slice.len() as u64) < needed {
            return Err(gmsh_err("Insufficient byte size of Elements"));
        }

        let num_elements = num_elements_u64 as usize;
        element = Vec::with_capacity((entity_dim as usize + 1) * num_elements);
        let mut off = HEADER_SIZE;
        for _ in 0..num_elements {
            off += 8; // skip element tag
            for _ in 0..=entity_dim {
                let eid = read_u64_le(elem_slice, off)?;
                if eid < min_node_tag || eid - min_node_tag >= num_nodes as u64 {
                    return Err(gmsh_err("Invalid node index in element"));
                }
                element.push((eid - min_node_tag) as i32);
                off += 8;
            }
        }
    }

    Ok((out_dim, point, element))
}

fn load_gmsh_22(
    binary: i32,
    node_slice: &[u8],
    elem_slice: &[u8],
) -> Result<(i32, Vec<f64>, Vec<i32>), SpecError> {
    let num_nodes: usize;
    let mut point: Vec<f64>;

    if binary == 0 {
        let text = std::str::from_utf8(node_slice).map_err(|_| gmsh_err("Invalid node header"))?;
        let first_line = text
            .lines()
            .next()
            .ok_or_else(|| gmsh_err("Invalid node header"))?
            .trim_end_matches('\r');
        if first_line.is_empty() || !first_line.bytes().all(|b| b.is_ascii_digit()) {
            return Err(gmsh_err("Invalid node header"));
        }
        let mut it = text.split_whitespace();
        let max_node_tag: u64 = it
            .next()
            .ok_or_else(|| gmsh_err("Error reading Nodes header"))?
            .parse()
            .map_err(|_| gmsh_err("Error reading Nodes header"))?;
        if max_node_tag >= (i32::MAX / 3) as u64 {
            return Err(gmsh_err("Invalid number of nodes."));
        }
        num_nodes = max_node_tag as usize;

        point = Vec::with_capacity(3 * num_nodes);
        for _ in 0..num_nodes {
            let _tag: u64 = it
                .next()
                .ok_or_else(|| gmsh_err("Error reading node tags"))?
                .parse()
                .map_err(|_| gmsh_err("Error reading node tags"))?;
            for _ in 0..3 {
                let x: f64 = it
                    .next()
                    .ok_or_else(|| gmsh_err("Error reading node coordinates"))?
                    .parse()
                    .map_err(|_| gmsh_err("Error reading node coordinates"))?;
                point.push(x);
            }
        }
    } else {
        let (max_node_tag, hdr_end) = parse_v22_binary_count(node_slice, "nodes")?;
        if max_node_tag >= (i32::MAX / 3) as usize {
            return Err(gmsh_err("Invalid number of nodes."));
        }
        num_nodes = max_node_tag;
        let node_data_size = 4 + 3 * 8;
        let avail = node_slice.len().saturating_sub(hdr_end) as u64;
        let needed = (num_nodes as u64)
            .checked_mul(node_data_size as u64)
            .ok_or_else(|| gmsh_err("Insufficient byte size of Nodes"))?;
        if avail < needed {
            return Err(gmsh_err("Insufficient byte size of Nodes"));
        }
        point = Vec::with_capacity(3 * num_nodes);
        for i in 0..num_nodes {
            let off = hdr_end + i * node_data_size;
            let _tag = read_i32_le(node_slice, off)?;
            for k in 0..3 {
                point.push(read_f64_le(node_slice, off + 4 + 8 * k)?);
            }
        }
    }

    let out_dim: i32;
    let mut element: Vec<i32>;

    if binary == 0 {
        let text =
            std::str::from_utf8(elem_slice).map_err(|_| gmsh_err("Invalid elements header"))?;
        let first_line = text
            .lines()
            .next()
            .ok_or_else(|| gmsh_err("Invalid elements header"))?
            .trim_end_matches('\r');
        if first_line.is_empty() || !first_line.bytes().all(|b| b.is_ascii_digit()) {
            return Err(gmsh_err("Invalid elements header"));
        }
        let mut it = text.split_whitespace();
        let next_i32 =
            |it: &mut std::str::SplitWhitespace<'_>, msg: &str| -> Result<i32, SpecError> {
                it.next()
                    .ok_or_else(|| gmsh_err(msg))?
                    .parse::<i32>()
                    .map_err(|_| gmsh_err(msg))
            };
        let num_elements_u64: u64 = it
            .next()
            .ok_or_else(|| gmsh_err("Error reading Elements header"))?
            .parse()
            .map_err(|_| gmsh_err("Error reading Elements header"))?;
        if num_elements_u64 >= (i32::MAX / 4) as u64 {
            return Err(gmsh_err("Invalid number of elements."));
        }
        let num_elements = num_elements_u64 as usize;

        let _tag0 = next_i32(&mut it, "Error reading Elements")?;
        let elem_type = next_i32(&mut it, "Error reading Elements")?;
        let mut num_tags = next_i32(&mut it, "Error reading Elements")?;

        let (entity_dim, num_node_tags) = match elem_type {
            2 => (2_i32, 3_usize),
            4 => (3_i32, 4_usize),
            _ => return Err(gmsh_err("Invalid number of node tags")),
        };
        out_dim = entity_dim;

        element = Vec::with_capacity(num_node_tags * num_elements);
        for i in 0..num_elements {
            if i != 0 {
                let _tag = next_i32(&mut it, "Error reading Elements")?;
                let _etype = next_i32(&mut it, "Error reading Elements")?;
                num_tags = next_i32(&mut it, "Error reading Elements")?;
            }
            if num_tags > 0 {
                for _ in 0..num_tags.max(2) {
                    let _ = next_i32(&mut it, "Error reading Elements")?;
                }
            }
            for _ in 0..num_node_tags {
                let nt = next_i32(&mut it, "Error reading Elements")?;
                if nt < 1 || (nt as usize) > num_nodes {
                    return Err(gmsh_err("Invalid node tag"));
                }
                element.push(nt - 1);
            }
        }
    } else {
        let (num_elements, hdr_end) = parse_v22_binary_count(elem_slice, "elements")?;
        if num_elements < 1 || num_elements >= (i32::MAX / 4) as usize {
            return Err(gmsh_err("Invalid number of elements"));
        }
        let buf = &elem_slice[hdr_end..];
        let avail = buf.len() as u64;
        if avail < 16 {
            return Err(gmsh_err("Insufficient byte size of Elements"));
        }
        let elem_type = read_i32_le(buf, 0)?;
        let num_tags = read_i32_le(buf, 8)?;
        let _tag0 = read_i32_le(buf, 12)?;

        let (entity_dim, num_node_tags) = match elem_type {
            2 => (2_i32, 3_usize),
            4 => (3_i32, 4_usize),
            _ => return Err(gmsh_err("Invalid number of node tags")),
        };
        out_dim = entity_dim;

        let comp_sz: u64 = 4;
        let n_comp_ftw: u64 = 5;
        let n_comp_app: u64 = 4 + 2 + num_node_tags as u64;
        let need_ftw =
            comp_sz * (4 + num_node_tags as u64) + (num_elements as u64 - 1) * n_comp_ftw * comp_sz;
        let need_app = (num_elements as u64) * n_comp_app * comp_sz;
        if avail < need_ftw {
            return Err(gmsh_err("Insufficient byte size of Elements"));
        }

        element = Vec::with_capacity(num_node_tags * num_elements);
        if num_tags > 0 {
            if avail < need_app {
                return Err(gmsh_err("Insufficient byte size of Elements"));
            }
            let stride = (n_comp_app * comp_sz) as usize;
            for i in 0..num_elements {
                let off = i * stride;
                for k in 0..num_node_tags {
                    let nt = read_i32_le(buf, off + 4 * (6 + k))?;
                    if nt < 1 || (nt as usize) > num_nodes {
                        return Err(gmsh_err("Invalid node tag"));
                    }
                    element.push(nt - 1);
                }
            }
        } else {
            for k in 0..num_node_tags {
                let nt = read_i32_le(buf, 4 * (4 + k))?;
                if nt < 1 || (nt as usize) > num_nodes {
                    return Err(gmsh_err("Invalid node tag"));
                }
                element.push(nt - 1);
            }
            let stride = (n_comp_ftw * comp_sz) as usize;
            for i in 0..num_elements - 1 {
                let off = 4 * 6 + i * stride;
                for k in 0..num_node_tags {
                    let nt = read_i32_le(buf, off + 4 * (3 + k))?;
                    if nt < 1 || (nt as usize) > num_nodes {
                        return Err(gmsh_err("Invalid node tag"));
                    }
                    element.push(nt - 1);
                }
            }
        }
    }

    Ok((out_dim, point, element))
}

/// Extract outward boundary triangle faces and compact boundary vertices from 4-node tetrahedra
/// (`ExtractBoundaryFaces` in `plugin/gmsh_decoder/gmsh_decoder.cc`).
pub(crate) fn extract_boundary_faces(point: &[f64], element: &[i32]) -> (Vec<f32>, Vec<i32>) {
    let num_tets = element.len() / 4;
    let mut candidates: Vec<([i32; 3], bool)> = Vec::with_capacity(num_tets * 4);
    let mut face_map: HashMap<[i32; 3], usize> = HashMap::with_capacity(num_tets * 4);

    for i in 0..num_tets {
        let mut v0 = element[4 * i];
        let mut v1 = element[4 * i + 1];
        let v2 = element[4 * i + 2];
        let v3 = element[4 * i + 3];

        let p0 = &point[3 * v0 as usize..3 * v0 as usize + 3];
        let p1 = &point[3 * v1 as usize..3 * v1 as usize + 3];
        let p2 = &point[3 * v2 as usize..3 * v2 as usize + 3];
        let p3 = &point[3 * v3 as usize..3 * v3 as usize + 3];

        let d1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let d2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let d3 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
        let cr = [
            d1[1] * d2[2] - d1[2] * d2[1],
            d1[2] * d2[0] - d1[0] * d2[2],
            d1[0] * d2[1] - d1[1] * d2[0],
        ];
        let vol = cr[0] * d3[0] + cr[1] * d3[1] + cr[2] * d3[2];
        if vol < 0.0 {
            core::mem::swap(&mut v0, &mut v1);
        }

        let faces = [[v1, v2, v3], [v0, v3, v2], [v0, v1, v3], [v0, v2, v1]];
        for [a, b, c] in faces {
            let mut key = [a, b, c];
            key.sort_unstable();
            if let Some(&idx) = face_map.get(&key) {
                candidates[idx].1 = false;
            } else {
                let idx = candidates.len();
                candidates.push(([a, b, c], true));
                face_map.insert(key, idx);
            }
        }
    }

    let num_nodes = point.len() / 3;
    let mut is_boundary = vec![false; num_nodes];
    for &(tri, bnd) in &candidates {
        if bnd {
            is_boundary[tri[0] as usize] = true;
            is_boundary[tri[1] as usize] = true;
            is_boundary[tri[2] as usize] = true;
        }
    }

    let mut old_to_new = vec![-1_i32; num_nodes];
    let mut boundary_verts = Vec::new();
    for i in 0..num_nodes {
        if is_boundary[i] {
            old_to_new[i] = (boundary_verts.len() / 3) as i32;
            boundary_verts.push(point[3 * i] as f32);
            boundary_verts.push(point[3 * i + 1] as f32);
            boundary_verts.push(point[3 * i + 2] as f32);
        }
    }

    let mut boundary_faces = Vec::new();
    for &(tri, bnd) in &candidates {
        if bnd {
            boundary_faces.push(old_to_new[tri[0] as usize]);
            boundary_faces.push(old_to_new[tri[1] as usize]);
            boundary_faces.push(old_to_new[tri[2] as usize]);
        }
    }

    (boundary_verts, boundary_faces)
}

/// Decode a GMSH v4.1 or v2.2 (ASCII or binary) byte buffer.
///
/// # Errors
/// Returns [`SpecError`] if the header, version, sections, counts, or indices are invalid.
pub(crate) fn decode_gmsh(bytes: &[u8]) -> Result<DecodedGmsh, SpecError> {
    if bytes.is_empty() {
        return Err(gmsh_err("Empty GMSH file"));
    }
    if !is_gmsh_bytes(bytes) {
        return Err(gmsh_err("GMSH file must begin with $MeshFormat"));
    }

    // Parse the ASCII version/binary line immediately after `$MeshFormat` without requiring
    // subsequent binary payload bytes to be valid UTF-8.
    let mut pos = 11_usize;
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let line_end = bytes[pos..]
        .iter()
        .position(|&b| b == b'\n' || b == b'\r')
        .map_or(bytes.len(), |off| pos + off);
    let hdr_str = std::str::from_utf8(&bytes[pos..line_end.min(pos + 64)])
        .map_err(|_| gmsh_err("Could not read GMSH file header"))?;
    let mut hdr_it = hdr_str.split_whitespace();
    let version: f64 = hdr_it
        .next()
        .ok_or_else(|| gmsh_err("Could not read GMSH file header"))?
        .parse()
        .map_err(|_| gmsh_err("Could not read GMSH file header"))?;
    let binary: i32 = hdr_it
        .next()
        .ok_or_else(|| gmsh_err("Could not read GMSH file header"))?
        .parse()
        .map_err(|_| gmsh_err("Could not read GMSH file header"))?;

    let ver_code = (100.0 * version).round() as i32;
    if ver_code != 220 && ver_code != 410 {
        return Err(gmsh_err(
            "Only GMSH file format versions 4.1 and 2.2 are supported",
        ));
    }

    let node_marker =
        find_bytes(bytes, b"$Nodes").ok_or_else(|| gmsh_err("GMSH file missing $Nodes"))?;
    let node_end = find_bytes(bytes, b"$EndNodes")
        .ok_or_else(|| gmsh_err("GMSH file missing $EndNodes after $Nodes"))?;
    let elem_marker =
        find_bytes(bytes, b"$Elements").ok_or_else(|| gmsh_err("GMSH file missing $Elements"))?;
    let elem_end = find_bytes(bytes, b"$EndElements")
        .ok_or_else(|| gmsh_err("GMSH file missing $EndElements after $Elements"))?;

    let node_begin = section_start(bytes, node_marker, b"$Nodes".len());
    let elem_begin = section_start(bytes, elem_marker, b"$Elements".len());

    if node_end < node_begin {
        return Err(gmsh_err("GMSH file missing $EndNodes after $Nodes"));
    }
    if elem_end < elem_begin {
        return Err(gmsh_err("GMSH file missing $EndElements after $Elements"));
    }

    let node_slice = &bytes[node_begin..node_end];
    let elem_slice = &bytes[elem_begin..elem_end];

    let (dim, node, elem) = if ver_code == 410 {
        load_gmsh_41(bytes, binary, node_slice, elem_slice)?
    } else {
        load_gmsh_22(binary, node_slice, elem_slice)?
    };

    if dim == 1 {
        return Err(gmsh_err("1D meshes are not supported"));
    }

    let (surface_verts, surface_faces) = if dim == 3 {
        extract_boundary_faces(&node, &elem)
    } else {
        (node.iter().map(|&v| v as f32).collect(), elem.clone())
    };

    Ok(DecodedGmsh {
        dim,
        node,
        elem,
        surface_verts,
        surface_faces,
    })
}

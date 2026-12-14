//! Mesh file decoders (binary STL, Wavefront OBJ, binary MSH, plus ASCII STL and PLY behind
//! `extensions`) and MuJoCo 4.1+ procedural builtin mesh generators (`src/user/user_mesh.cc`,
//! `plugin/stl_decoder`, `plugin/obj_decoder` port).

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

use std::collections::{BTreeMap, HashMap};

use super::{MeshError, MeshInertia};

/// Maximum STL face count matching `plugin/stl_decoder/stl_decoder.cc`.
const MAX_STL_FACES: usize = 200_000;
/// Maximum allowed STL coordinate magnitude (`2^30`).
const MAX_STL_COORD: f32 = 1_073_741_824.0;
/// Safe upper bound on total builtin vertex/face buffer entries (`D-MESH-BUILTIN-UNCHECKED`).
const MAX_BUILTIN_ELEMS: usize = 50_000_000;

/// Raw decoded mesh geometry prior to `mjCMesh::Process()`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RawMeshData {
    /// Vertex positions (`3 * nvert`).
    pub vert: Vec<f32>,
    /// Vertex/face normals (`3 * nnormal`), optional.
    pub normal: Vec<f32>,
    /// Texture coordinates (`2 * ntexcoord`), optional.
    pub texcoord: Vec<f32>,
    /// Triangle vertex indices (`3 * nface`), optional (hull faces used if empty).
    pub face: Vec<i32>,
    /// Per-face-corner normal indices (`3 * nface`), optional.
    pub facenormal: Vec<i32>,
    /// Per-face-corner texcoord indices (`3 * nface`), optional.
    pub facetexcoord: Vec<i32>,
    /// Suggested inertia mode override (e.g., `Plate` defaults to `MeshInertia::Shell`).
    pub suggested_inertia: Option<MeshInertia>,
    /// Whether this mesh originated from an OBJ file (relaxes texcoord count check).
    pub is_obj: bool,
}

/// Supported procedural builtin mesh primitives (`mjtMeshBuiltin` in `mjspec.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshBuiltin {
    /// Quad-projected unit hemisphere with optional cap (`params = [res]`, `0..=10`).
    Hemisphere,
    /// Subdivided icosahedron unit sphere (`params = [subdiv]`, `0..=4`).
    Sphere,
    /// Superellipsoid (`params = [res, e, n]`).
    Supersphere,
    /// Supertoroid (`params = [res, radius, s, t]`).
    Supertorus,
    /// Spherical tactile wedge (`params = [res_x, res_y, fov_x, fov_y, gamma]`).
    Wedge,
    /// Subdivided flat plate in `z = -1` plane (`params = [res_x, res_y]`).
    Plate,
    /// Discrete cone / frustum (`params = [nedge, top_radius]`).
    Cone,
}

#[inline]
fn check_finite_int_param(name: &'static str, val: f64) -> Result<i32, MeshError> {
    if !val.is_finite() || val < f64::from(i32::MIN) || val > f64::from(i32::MAX) {
        return Err(MeshError::InvalidBuiltinParam(format!(
            "{name} must be a finite integer-range value (got {val})"
        )));
    }
    Ok(val as i32)
}

#[inline]
fn check_finite_f64_param(name: &'static str, val: f64) -> Result<f64, MeshError> {
    if !val.is_finite() {
        return Err(MeshError::InvalidBuiltinParam(format!(
            "{name} must be finite (got {val})"
        )));
    }
    Ok(val)
}

#[inline]
fn checked_buf_len(count: usize, stride: usize, label: &'static str) -> Result<usize, MeshError> {
    let total = count
        .checked_mul(stride)
        .ok_or_else(|| MeshError::InvalidBuiltinParam(format!("{label} size overflowed usize")))?;
    if total > MAX_BUILTIN_ELEMS || i32::try_from(total).is_err() {
        return Err(MeshError::InvalidBuiltinParam(format!(
            "{label} size ({total}) exceeds safe limit"
        )));
    }
    Ok(total)
}

#[inline]
fn read_le_i32(bytes: &[u8], off: usize) -> Result<i32, MeshError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| MeshError::ParseError("unexpected EOF reading i32".to_owned()))?;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_le_f32(bytes: &[u8], off: usize) -> Result<f32, MeshError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| MeshError::ParseError("unexpected EOF reading f32".to_owned()))?;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Decode a binary STL buffer (`plugin/stl_decoder/stl_decoder.cc`).
///
/// When compiled with the `extensions` feature, ASCII STL files (`solid ... facet normal ...`)
/// are also accepted automatically if the binary header/size check does not match.
///
/// # Errors
/// Returns [`MeshError::ParseError`] if the buffer is truncated, invalid, or exceeds bounds.
pub fn decode_stl(bytes: &[u8]) -> Result<RawMeshData, MeshError> {
    if bytes.is_empty() {
        return Err(MeshError::ParseError("STL file is empty".to_owned()));
    }

    #[cfg(feature = "extensions")]
    if is_ascii_stl(bytes) {
        return decode_ascii_stl(bytes);
    }

    if bytes.len() < 84 {
        return Err(MeshError::ParseError(
            "invalid header in binary STL file".to_owned(),
        ));
    }
    let nfaces_raw = read_le_i32(bytes, 80)?;
    if nfaces_raw < 1 || nfaces_raw as usize > MAX_STL_FACES {
        return Err(MeshError::ParseError(format!(
            "number of faces ({nfaces_raw}) must be between 1 and {MAX_STL_FACES} in binary STL"
        )));
    }
    let nfaces = nfaces_raw as usize;
    if nfaces.checked_mul(50) != Some(bytes.len() - 84) {
        return Err(MeshError::ParseError(
            "binary STL file has wrong byte size for its face count".to_owned(),
        ));
    }

    let mut vert: Vec<f32> = Vec::new();
    let mut face = vec![0_i32; 3 * nfaces];
    let mut vert_map: BTreeMap<(i32, i32, i32), i32> = BTreeMap::new();

    for i in 0..nfaces {
        let base = 84 + 50 * i;
        for j in 0..3 {
            let vbase = base + 12 * (j + 1);
            let vx = read_le_f32(bytes, vbase)?;
            let vy = read_le_f32(bytes, vbase + 4)?;
            let vz = read_le_f32(bytes, vbase + 8)?;
            if !vx.is_finite()
                || !vy.is_finite()
                || !vz.is_finite()
                || vx.abs() > MAX_STL_COORD
                || vy.abs() > MAX_STL_COORD
                || vz.abs() > MAX_STL_COORD
            {
                return Err(MeshError::ParseError(
                    "vertex in STL file is non-finite or exceeds maximum bounds".to_owned(),
                ));
            }
            let key = (
                vx.to_bits() as i32,
                vy.to_bits() as i32,
                vz.to_bits() as i32,
            );
            let idx = *vert_map.entry(key).or_insert_with(|| {
                let id = (vert.len() / 3) as i32;
                vert.push(vx);
                vert.push(vy);
                vert.push(vz);
                id
            });
            face[3 * i + j] = idx;
        }
    }

    Ok(RawMeshData {
        vert,
        face,
        ..RawMeshData::default()
    })
}

#[cfg(feature = "extensions")]
fn is_ascii_stl(bytes: &[u8]) -> bool {
    let trimmed = bytes.iter().skip_while(|b| b.is_ascii_whitespace());
    let prefix: Vec<u8> = trimmed.take(5).copied().collect();
    if !prefix.eq_ignore_ascii_case(b"solid") {
        return false;
    }
    // Disambiguate binary STL whose 80-byte comment happens to start with "solid".
    if bytes.len() >= 84 {
        let nfaces = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if (1..=MAX_STL_FACES).contains(&nfaces) && nfaces.checked_mul(50) == Some(bytes.len() - 84)
        {
            return false;
        }
    }
    true
}

#[cfg(feature = "extensions")]
fn decode_ascii_stl(bytes: &[u8]) -> Result<RawMeshData, MeshError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| MeshError::ParseError("ASCII STL is not valid UTF-8".to_owned()))?;
    let mut vert: Vec<f32> = Vec::new();
    let mut face: Vec<i32> = Vec::new();
    let mut vert_map: BTreeMap<(i32, i32, i32), i32> = BTreeMap::new();
    let mut loop_verts: Vec<i32> = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        let mut parts = line.split_whitespace();
        let Some(kw) = parts.next() else {
            continue;
        };
        if kw.eq_ignore_ascii_case("vertex") {
            let parse = |tok: Option<&str>| -> Result<f32, MeshError> {
                let v: f32 = tok
                    .ok_or_else(|| MeshError::ParseError("incomplete ASCII STL vertex".to_owned()))?
                    .parse()
                    .map_err(|_| MeshError::ParseError("invalid float in ASCII STL".to_owned()))?;
                if !v.is_finite() || v.abs() > MAX_STL_COORD {
                    return Err(MeshError::ParseError(
                        "ASCII STL vertex is non-finite or out of bounds".to_owned(),
                    ));
                }
                Ok(v)
            };
            let vx = parse(parts.next())?;
            let vy = parse(parts.next())?;
            let vz = parse(parts.next())?;
            let key = (
                vx.to_bits() as i32,
                vy.to_bits() as i32,
                vz.to_bits() as i32,
            );
            let idx = *vert_map.entry(key).or_insert_with(|| {
                let id = (vert.len() / 3) as i32;
                vert.push(vx);
                vert.push(vy);
                vert.push(vz);
                id
            });
            loop_verts.push(idx);
        } else if kw.eq_ignore_ascii_case("endloop") {
            if loop_verts.len() != 3 {
                return Err(MeshError::ParseError(format!(
                    "ASCII STL facet loop expected 3 vertices, got {}",
                    loop_verts.len()
                )));
            }
            face.extend_from_slice(&loop_verts);
            loop_verts.clear();
        }
    }

    if face.is_empty() {
        return Err(MeshError::ParseError(
            "ASCII STL contains no faces".to_owned(),
        ));
    }

    Ok(RawMeshData {
        vert,
        face,
        ..RawMeshData::default()
    })
}

#[inline]
fn resolve_obj_index(raw: i32, count: usize) -> Option<i32> {
    match raw.cmp(&0) {
        core::cmp::Ordering::Greater => {
            let idx = (raw - 1) as usize;
            (idx < count).then_some(idx as i32)
        }
        core::cmp::Ordering::Less => {
            let back = raw.unsigned_abs() as usize;
            (back <= count).then_some((count - back) as i32)
        }
        core::cmp::Ordering::Equal => None,
    }
}

type ObjFaceCorner = (i32, Option<i32>, Option<i32>);

/// Decode a Wavefront OBJ mesh buffer (`plugin/obj_decoder/obj_decoder.cc`).
///
/// Supports `v`, `vn`, `vt` (with MuJoCo's `1 - v` UV flip), tri/quad `f` faces, and `l`
/// polyline segments encoded as `(i1, i2, i2)` for 1D flexcomp meshes.
///
/// # Errors
/// Returns [`MeshError::ParseError`] on syntax errors, unsupported polygons (`n < 3` or `n > 4`),
/// or out-of-range vertex indices.
pub fn decode_obj(bytes: &[u8]) -> Result<RawMeshData, MeshError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| MeshError::ParseError("OBJ file is not valid UTF-8".to_owned()))?;

    let mut vert: Vec<f32> = Vec::new();
    let mut normal: Vec<f32> = Vec::new();
    let mut texcoord: Vec<f32> = Vec::new();
    let mut raw_faces: Vec<Vec<ObjFaceCorner>> = Vec::new();
    let mut raw_lines: Vec<Vec<i32>> = Vec::new();
    let mut saw_first_shape = false;
    let mut stopped_after_first_shape = false;

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "v" => {
                let mut coords = [0.0_f32; 3];
                for c in &mut coords {
                    *c = parts
                        .next()
                        .ok_or_else(|| MeshError::ParseError("incomplete OBJ vertex".to_owned()))?
                        .parse()
                        .map_err(|_| MeshError::ParseError("invalid float in OBJ v".to_owned()))?;
                }
                vert.extend_from_slice(&coords);
            }
            "vn" => {
                let mut coords = [0.0_f32; 3];
                for c in &mut coords {
                    *c = parts
                        .next()
                        .ok_or_else(|| MeshError::ParseError("incomplete OBJ normal".to_owned()))?
                        .parse()
                        .map_err(|_| MeshError::ParseError("invalid float in OBJ vn".to_owned()))?;
                }
                normal.extend_from_slice(&coords);
            }
            "vt" => {
                let u: f32 = parts
                    .next()
                    .ok_or_else(|| MeshError::ParseError("incomplete OBJ texcoord".to_owned()))?
                    .parse()
                    .map_err(|_| MeshError::ParseError("invalid float in OBJ vt".to_owned()))?;
                let v: f32 = parts
                    .next()
                    .unwrap_or("0")
                    .parse()
                    .map_err(|_| MeshError::ParseError("invalid float in OBJ vt".to_owned()))?;
                texcoord.push(u);
                texcoord.push(v);
            }
            "o" | "g" => {
                // `obj_decoder.cc` reads only `shapes[0]` once faces/lines have been collected.
                if saw_first_shape && (!raw_faces.is_empty() || !raw_lines.is_empty()) {
                    stopped_after_first_shape = true;
                }
                saw_first_shape = true;
            }
            "f" if !stopped_after_first_shape => {
                saw_first_shape = true;
                let nv = vert.len() / 3;
                let nn = normal.len() / 3;
                let nt = texcoord.len() / 2;
                let mut poly = Vec::new();
                for tok in parts {
                    let mut segs = tok.split('/');
                    let v_raw: i32 = segs
                        .next()
                        .ok_or_else(|| MeshError::ParseError("empty OBJ face token".to_owned()))?
                        .parse()
                        .map_err(|_| {
                            MeshError::ParseError("invalid OBJ vertex index".to_owned())
                        })?;
                    let vi = resolve_obj_index(v_raw, nv).ok_or_else(|| {
                        MeshError::ParseError(format!("OBJ vertex index {v_raw} out of bounds"))
                    })?;
                    let ti = match segs.next() {
                        Some(s) if !s.is_empty() => {
                            let t_raw: i32 = s.parse().map_err(|_| {
                                MeshError::ParseError("invalid OBJ texcoord index".to_owned())
                            })?;
                            resolve_obj_index(t_raw, nt)
                        }
                        _ => None,
                    };
                    let ni = match segs.next() {
                        Some(s) if !s.is_empty() => {
                            let n_raw: i32 = s.parse().map_err(|_| {
                                MeshError::ParseError("invalid OBJ normal index".to_owned())
                            })?;
                            resolve_obj_index(n_raw, nn)
                        }
                        _ => None,
                    };
                    poly.push((vi, ti, ni));
                }
                if poly.len() < 3 || poly.len() > 4 {
                    return Err(MeshError::ParseError(
                        "OBJ decoder supports only tri or quad faces".to_owned(),
                    ));
                }
                raw_faces.push(poly);
            }
            "l" if !stopped_after_first_shape => {
                saw_first_shape = true;
                let nv = vert.len() / 3;
                let mut line_verts = Vec::new();
                for tok in parts {
                    let v_str = tok.split('/').next().unwrap_or("");
                    let v_raw: i32 = v_str
                        .parse()
                        .map_err(|_| MeshError::ParseError("invalid OBJ line index".to_owned()))?;
                    let vi = resolve_obj_index(v_raw, nv).ok_or_else(|| {
                        MeshError::ParseError(format!("OBJ line vertex {v_raw} out of bounds"))
                    })?;
                    line_verts.push(vi);
                }
                if line_verts.len() >= 2 {
                    raw_lines.push(line_verts);
                }
            }
            _ => {}
        }
    }

    let mut face: Vec<i32> = Vec::new();
    let mut facenormal: Vec<i32> = Vec::new();
    let mut facetexcoord: Vec<i32> = Vec::new();
    let mut keep_texcoord = !texcoord.is_empty();
    let has_normals = !normal.is_empty();

    if !raw_faces.is_empty() {
        let mut push_corner = |c: (i32, Option<i32>, Option<i32>)| {
            face.push(c.0);
            if has_normals {
                facenormal.push(c.2.unwrap_or(-1));
            }
            if keep_texcoord {
                if let Some(ti) = c.1 {
                    facetexcoord.push(ti);
                } else {
                    keep_texcoord = false;
                    texcoord.clear();
                    facetexcoord.clear();
                }
            }
        };

        for poly in &raw_faces {
            push_corner(poly[0]);
            push_corner(poly[1]);
            push_corner(poly[2]);
            if poly.len() == 4 {
                push_corner(poly[0]);
                push_corner(poly[2]);
                push_corner(poly[3]);
            }
        }
    } else if !raw_lines.is_empty() {
        for line in &raw_lines {
            for w in line.windows(2) {
                face.push(w[0]);
                face.push(w[1]);
                face.push(w[1]);
            }
        }
    }

    // Flip V texture coordinate matching `obj_decoder.cc:161`.
    for i in 0..(texcoord.len() / 2) {
        texcoord[2 * i + 1] = 1.0 - texcoord[2 * i + 1];
    }

    // Discard invalid `facenormal` entries if any corner lacked a normal index.
    if facenormal.contains(&-1) {
        normal.clear();
        facenormal.clear();
    }

    Ok(RawMeshData {
        vert,
        normal,
        texcoord,
        face,
        facenormal,
        facetexcoord,
        suggested_inertia: None,
        is_obj: true,
    })
}

/// Decode a MuJoCo binary `.msh` mesh buffer (`mjCMesh::LoadMSH`).
///
/// # Errors
/// Returns [`MeshError::ParseError`] if header counts or payload size are invalid.
pub fn decode_msh(bytes: &[u8]) -> Result<RawMeshData, MeshError> {
    if bytes.is_empty() {
        return Err(MeshError::ParseError("MSH file is empty".to_owned()));
    }
    if bytes.len() < 16 {
        return Err(MeshError::ParseError(
            "missing header in MSH file".to_owned(),
        ));
    }

    let nvbuf = read_le_i32(bytes, 0)?;
    let nnbuf = read_le_i32(bytes, 4)?;
    let ntbuf = read_le_i32(bytes, 8)?;
    let nfbuf = read_le_i32(bytes, 12)?;

    if nvbuf < 4
        || nfbuf < 0
        || nnbuf < 0
        || ntbuf < 0
        || (nnbuf > 0 && nnbuf != nvbuf)
        || (ntbuf > 0 && ntbuf != nvbuf)
    {
        return Err(MeshError::ParseError(
            "invalid sizes in MSH file".to_owned(),
        ));
    }

    let nv = nvbuf as usize;
    let nn = nnbuf as usize;
    let nt = ntbuf as usize;
    let nf = nfbuf as usize;

    let expected = 16_usize
        .checked_add(
            nv.checked_mul(12)
                .ok_or_else(|| MeshError::ParseError("MSH vert overflow".to_owned()))?,
        )
        .and_then(|n| n.checked_add(nn.checked_mul(12)?))
        .and_then(|n| n.checked_add(nt.checked_mul(8)?))
        .and_then(|n| n.checked_add(nf.checked_mul(12)?))
        .ok_or_else(|| MeshError::ParseError("MSH size overflow".to_owned()))?;
    if bytes.len() != expected {
        return Err(MeshError::ParseError(format!(
            "unexpected MSH file size {} (expected {expected})",
            bytes.len()
        )));
    }

    let mut off = 16_usize;
    let mut vert = Vec::with_capacity(3 * nv);
    for _ in 0..(3 * nv) {
        vert.push(read_le_f32(bytes, off)?);
        off += 4;
    }

    let mut normal = Vec::with_capacity(3 * nn);
    for _ in 0..(3 * nn) {
        normal.push(read_le_f32(bytes, off)?);
        off += 4;
    }

    let mut texcoord = Vec::with_capacity(2 * nt);
    for _ in 0..(2 * nt) {
        texcoord.push(read_le_f32(bytes, off)?);
        off += 4;
    }

    let mut face = Vec::with_capacity(3 * nf);
    for _ in 0..(3 * nf) {
        face.push(read_le_i32(bytes, off)?);
        off += 4;
    }

    let facenormal = if !face.is_empty() && !normal.is_empty() {
        face.clone()
    } else {
        Vec::new()
    };
    let facetexcoord = if !face.is_empty() && !texcoord.is_empty() {
        face.clone()
    } else {
        Vec::new()
    };

    Ok(RawMeshData {
        vert,
        normal,
        texcoord,
        face,
        facenormal,
        facetexcoord,
        ..RawMeshData::default()
    })
}

/// Decode an ASCII PLY triangle mesh (available behind the `extensions` Cargo feature).
///
/// # Errors
/// Returns [`MeshError::ParseError`] if header or vertex/face payload is malformed.
#[cfg(feature = "extensions")]
pub fn decode_ply(bytes: &[u8]) -> Result<RawMeshData, MeshError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| MeshError::ParseError("PLY file must be valid UTF-8 ASCII".to_owned()))?;
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("ply") {
        return Err(MeshError::ParseError(
            "missing 'ply' magic header".to_owned(),
        ));
    }

    let mut nvert = 0_usize;
    let mut nface = 0_usize;
    let mut is_ascii = false;
    let mut ended = false;

    for raw in &mut lines {
        let line = raw.trim();
        if line == "end_header" {
            ended = true;
            break;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() >= 2 && toks[0] == "format" && toks[1] == "ascii" {
            is_ascii = true;
        } else if toks.len() >= 3 && toks[0] == "element" && toks[1] == "vertex" {
            nvert = toks[2]
                .parse()
                .map_err(|_| MeshError::ParseError("invalid PLY vertex count".to_owned()))?;
        } else if toks.len() >= 3 && toks[0] == "element" && toks[1] == "face" {
            nface = toks[2]
                .parse()
                .map_err(|_| MeshError::ParseError("invalid PLY face count".to_owned()))?;
        }
    }
    if !ended || !is_ascii {
        return Err(MeshError::ParseError(
            "only ASCII PLY files with end_header are supported".to_owned(),
        ));
    }

    let mut vert = Vec::with_capacity(checked_buf_len(nvert, 3, "PLY vert")?);
    for _ in 0..nvert {
        let line = lines
            .next()
            .ok_or_else(|| MeshError::ParseError("truncated PLY vertex section".to_owned()))?;
        let mut parts = line.split_whitespace();
        for _ in 0..3 {
            let v: f32 = parts
                .next()
                .ok_or_else(|| MeshError::ParseError("incomplete PLY vertex row".to_owned()))?
                .parse()
                .map_err(|_| MeshError::ParseError("invalid float in PLY vertex".to_owned()))?;
            vert.push(v);
        }
    }

    let mut face = Vec::with_capacity(nface * 3);
    for _ in 0..nface {
        let line = lines
            .next()
            .ok_or_else(|| MeshError::ParseError("truncated PLY face section".to_owned()))?;
        let mut parts = line.split_whitespace();
        let count: usize = parts
            .next()
            .ok_or_else(|| MeshError::ParseError("empty PLY face row".to_owned()))?
            .parse()
            .map_err(|_| MeshError::ParseError("invalid PLY face vertex count".to_owned()))?;
        if count < 3 {
            continue;
        }
        let mut poly = Vec::with_capacity(count);
        for _ in 0..count {
            let idx: i32 = parts
                .next()
                .ok_or_else(|| MeshError::ParseError("incomplete PLY face indices".to_owned()))?
                .parse()
                .map_err(|_| MeshError::ParseError("invalid PLY face index".to_owned()))?;
            poly.push(idx);
        }
        for k in 1..(count - 1) {
            face.push(poly[0]);
            face.push(poly[k]);
            face.push(poly[k + 1]);
        }
    }

    Ok(RawMeshData {
        vert,
        face,
        ..RawMeshData::default()
    })
}

/// Decode a mesh from bytes based on lowercase file extension (`.stl`, `.obj`, `.msh`, and `.ply`
/// under `extensions`).
///
/// # Errors
/// Returns [`MeshError::ParseError`] if the format is unsupported or malformed.
pub fn decode_mesh_bytes(ext_lower: &str, bytes: &[u8]) -> Result<RawMeshData, MeshError> {
    match ext_lower {
        ".stl" => decode_stl(bytes),
        ".obj" => decode_obj(bytes),
        ".msh" => decode_msh(bytes),
        #[cfg(feature = "extensions")]
        ".ply" => decode_ply(bytes),
        _ => Err(MeshError::ParseError(format!(
            "unsupported mesh file extension '{ext_lower}'"
        ))),
    }
}

// ------------------------------ Procedural builtin meshes ------------------------------

#[inline]
fn aux_c(omega: f64, m: f64) -> f64 {
    let c = omega.cos();
    c.abs().powf(m).copysign(c)
}

#[inline]
fn aux_s(omega: f64, m: f64) -> f64 {
    let s = omega.sin();
    s.abs().powf(m).copysign(s)
}

#[inline]
fn fovea(x: f64, gamma: f64) -> f64 {
    if gamma == 0.0 {
        return x;
    }
    let g = gamma.clamp(0.0, 1.0);
    g * x.powi(5) + (1.0 - g) * x
}

fn linspace(lower: f64, upper: f64, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    let inc = if n > 1 {
        (upper - lower) / ((n - 1) as f64)
    } else {
        0.0
    };
    let mut cur = lower;
    for _ in 0..n {
        out.push(cur);
        cur += inc;
    }
    out
}

/// Generate a procedural builtin mesh (`mjs_makeMesh`, `src/user/user_mesh.cc`) with full
/// finite/integer-range/64-bit buffer-size validation (`D-MESH-BUILTIN-UNCHECKED`).
///
/// # Errors
/// Returns [`MeshError::InvalidBuiltinParam`] if parameter counts, bounds, or buffer sizes are
/// invalid.
pub fn make_builtin_mesh(builtin: MeshBuiltin, params: &[f64]) -> Result<RawMeshData, MeshError> {
    match builtin {
        MeshBuiltin::Hemisphere => {
            if params.len() != 1 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Hemisphere mesh type requires 1 parameter".to_owned(),
                ));
            }
            let res = check_finite_int_param("res", params[0])?;
            if !(0..=10).contains(&res) {
                return Err(MeshError::InvalidBuiltinParam(
                    "Hemisphere resolution must be in [0, 10]".to_owned(),
                ));
            }
            Ok(make_hemisphere(res as usize, true, true))
        }
        MeshBuiltin::Sphere => {
            if params.len() != 1 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Sphere mesh type requires 1 parameter".to_owned(),
                ));
            }
            let subdiv = check_finite_int_param("subdiv", params[0])?;
            if !(0..=4).contains(&subdiv) {
                return Err(MeshError::InvalidBuiltinParam(
                    "Sphere subdivision must be in [0, 4]".to_owned(),
                ));
            }
            Ok(make_sphere(subdiv as usize, true))
        }
        MeshBuiltin::Supersphere => {
            if params.len() != 3 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Supersphere mesh type requires 3 parameters".to_owned(),
                ));
            }
            let res = check_finite_int_param("res", params[0])?;
            if res < 3 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Supersphere resolution must be greater than 2".to_owned(),
                ));
            }
            let e = check_finite_f64_param("e", params[1])?;
            let n = check_finite_f64_param("n", params[2])?;
            if e < 0.0 || n < 0.0 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Supersphere 'e' and 'n' cannot be negative".to_owned(),
                ));
            }
            make_supersphere(res as usize, e, n)
        }
        MeshBuiltin::Supertorus => {
            if params.len() != 4 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Supertorus mesh type requires 4 parameters".to_owned(),
                ));
            }
            let res = check_finite_int_param("res", params[0])?;
            if res < 3 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Supertorus resolution must be greater than 2".to_owned(),
                ));
            }
            let radius = check_finite_f64_param("radius", params[1])?;
            let s = check_finite_f64_param("s", params[2])?;
            let t = check_finite_f64_param("t", params[3])?;
            if radius <= 0.0 || radius > 1.0 || s <= 0.0 || t <= 0.0 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Supertorus requires radius in (0, 1] and s, t > 0".to_owned(),
                ));
            }
            make_supertorus(res as usize, radius, s, t)
        }
        MeshBuiltin::Wedge => {
            if params.len() != 5 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Wedge mesh type requires 5 parameters".to_owned(),
                ));
            }
            let rx = check_finite_int_param("resolution[0]", params[0])?;
            let ry = check_finite_int_param("resolution[1]", params[1])?;
            let fov0 = check_finite_f64_param("fov[0]", params[2])?;
            let fov1 = check_finite_f64_param("fov[1]", params[3])?;
            let gamma = check_finite_f64_param("gamma", params[4])?;
            if rx <= 0 || ry <= 0 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Wedge resolutions must be positive".to_owned(),
                ));
            }
            if fov0 <= 0.0 || fov0 > 180.0 || fov1 <= 0.0 || fov1 > 90.0 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Wedge fov must satisfy 0 < fov[0] <= 180 and 0 < fov[1] <= 90".to_owned(),
                ));
            }
            if !(0.0..=1.0).contains(&gamma) {
                return Err(MeshError::InvalidBuiltinParam(
                    "Wedge gamma must be in [0, 1]".to_owned(),
                ));
            }
            make_wedge([rx as usize, ry as usize], [fov0, fov1], gamma)
        }
        MeshBuiltin::Plate => {
            if params.len() != 2 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Plate mesh type requires 2 parameters".to_owned(),
                ));
            }
            let rx = check_finite_int_param("resolution[0]", params[0])?;
            let ry = check_finite_int_param("resolution[1]", params[1])?;
            if rx <= 0 || ry <= 0 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Plate resolutions must be positive".to_owned(),
                ));
            }
            make_rect([rx as usize, ry as usize])
        }
        MeshBuiltin::Cone => {
            if params.len() != 2 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Cone mesh type requires 2 parameters".to_owned(),
                ));
            }
            let nedge = check_finite_int_param("nedge", params[0])?;
            let radius = check_finite_f64_param("radius", params[1])?;
            if nedge < 3 {
                return Err(MeshError::InvalidBuiltinParam(
                    "Cone nedge must be at least 3".to_owned(),
                ));
            }
            if !(0.0..=1.0).contains(&radius) {
                return Err(MeshError::InvalidBuiltinParam(
                    "Cone radius must be in [0, 1]".to_owned(),
                ));
            }
            make_cone(nedge as usize, radius)
        }
    }
}

fn make_hemisphere(res: usize, make_faces: bool, make_cap: bool) -> RawMeshData {
    const NORTH: [f64; 3] = [0.0, 0.0, 1.0];
    const EQUATOR: [[f64; 3]; 4] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];

    let nvert = 1 + 2 * (res + 1) * (res + 2) + usize::from(make_cap && make_faces);
    let mut vert = vec![0.0_f32; 3 * nvert];
    vert[0] = NORTH[0] as f32;
    vert[1] = NORTH[1] as f32;
    vert[2] = NORTH[2] as f32;

    let mut v = 1_usize;
    for row in 0..=res {
        for side in 0..4 {
            let factor = ((row + 1) as f64) / ((res + 1) as f64);
            let mut start = [0.0_f64; 3];
            let mut end = [0.0_f64; 3];
            for i in 0..3 {
                start[i] = NORTH[i] + factor * (EQUATOR[side][i] - NORTH[i]);
                end[i] = NORTH[i] + factor * (EQUATOR[(side + 1) % 4][i] - NORTH[i]);
            }
            let delta = [
                (end[0] - start[0]) / ((row + 1) as f64),
                (end[1] - start[1]) / ((row + 1) as f64),
                (end[2] - start[2]) / ((row + 1) as f64),
            ];
            for i in 0..=row {
                let p = [
                    start[0] + (i as f64) * delta[0],
                    start[1] + (i as f64) * delta[1],
                    start[2] + (i as f64) * delta[2],
                ];
                let norm = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                vert[3 * v] = (p[0] / norm) as f32;
                vert[3 * v + 1] = (p[1] / norm) as f32;
                vert[3 * v + 2] = (p[2] / norm) as f32;
                v += 1;
            }
        }
    }

    let mut face = Vec::new();
    if make_faces {
        let nface = 4 * (res + 1) * (res + 1) + usize::from(make_cap) * (4 * (res + 1));
        face.reserve(3 * nface);
        face.extend_from_slice(&[0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1]);

        for row in 0..res {
            let start_curr = 2 * row * (row + 1) + 1;
            let count_curr = 4 * (row + 1);
            let start_next = start_curr + count_curr;
            let count_next = 4 * (row + 2);

            for side in 0..4 {
                for i in 0..(row + 2) {
                    let v_curr = i + (row + 1) * side;
                    let v_next = i + (row + 2) * side;
                    face.push((start_curr + v_curr % count_curr) as i32);
                    face.push((start_next + v_next % count_next) as i32);
                    face.push((start_next + (v_next + 1) % count_next) as i32);
                    if i < row + 1 {
                        face.push((start_curr + v_curr % count_curr) as i32);
                        face.push((start_next + (v_next + 1) % count_next) as i32);
                        face.push((start_curr + (v_curr + 1) % count_curr) as i32);
                    }
                }
            }
        }

        if make_cap {
            let start = 2 * res * (res + 1) + 1;
            let count = 4 * (res + 1);
            for i in 0..count {
                face.push((start + i) as i32);
                face.push((nvert - 1) as i32);
                face.push((start + (i + 1) % count) as i32);
            }
        }
    }

    RawMeshData {
        vert,
        face,
        ..RawMeshData::default()
    }
}

fn make_sphere(subdiv: usize, make_faces: bool) -> RawMeshData {
    let phi = f64::midpoint(1.0_f64, 5.0_f64.sqrt()) as f32;
    let mut vert: Vec<f32> = vec![
        -1.0, phi, 0.0, 1.0, phi, 0.0, -1.0, -phi, 0.0, 1.0, -phi, 0.0, 0.0, -1.0, phi, 0.0, 1.0,
        phi, 0.0, -1.0, -phi, 0.0, 1.0, -phi, phi, 0.0, -1.0, phi, 0.0, 1.0, -phi, 0.0, -1.0, -phi,
        0.0, 1.0,
    ];
    let norm = (1.0_f64 + f64::from(phi) * f64::from(phi)).sqrt();
    for v in &mut vert {
        *v = (f64::from(*v) / norm) as f32;
    }

    let mut face: Vec<i32> = vec![
        0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7,
        1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9,
        8, 1,
    ];

    for _ in 0..subdiv {
        let mut cache: HashMap<(i32, i32), i32> = HashMap::new();
        let mut new_face = Vec::with_capacity(face.len() * 4);

        let mut get_mid = |a: i32, b: i32, vert: &mut Vec<f32>| -> i32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = cache.get(&key) {
                return idx;
            }
            let ia = a as usize;
            let ib = b as usize;
            let mut mx = f32::midpoint(vert[3 * ia], vert[3 * ib]);
            let mut my = f32::midpoint(vert[3 * ia + 1], vert[3 * ib + 1]);
            let mut mz = f32::midpoint(vert[3 * ia + 2], vert[3 * ib + 2]);
            let mnorm = (mx * mx + my * my + mz * mz).sqrt();
            mx /= mnorm;
            my /= mnorm;
            mz /= mnorm;
            let idx = (vert.len() / 3) as i32;
            vert.extend_from_slice(&[mx, my, mz]);
            cache.insert(key, idx);
            idx
        };

        for chunk in face.chunks_exact(3) {
            let (v1, v2, v3) = (chunk[0], chunk[1], chunk[2]);
            let m12 = get_mid(v1, v2, &mut vert);
            let m23 = get_mid(v2, v3, &mut vert);
            let m31 = get_mid(v3, v1, &mut vert);
            new_face.extend_from_slice(&[v1, m12, m31, v2, m23, m12, v3, m31, m23, m12, m23, m31]);
        }
        face = new_face;
    }

    RawMeshData {
        vert,
        face: if make_faces { face } else { Vec::new() },
        ..RawMeshData::default()
    }
}

fn make_supersphere(res: usize, e: f64, n: f64) -> Result<RawMeshData, MeshError> {
    let nvert = (res - 1)
        .checked_mul(res)
        .and_then(|v| v.checked_add(2))
        .ok_or_else(|| MeshError::InvalidBuiltinParam("supersphere vertex overflow".to_owned()))?;
    let nface = res
        .checked_mul(res - 1)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| MeshError::InvalidBuiltinParam("supersphere face overflow".to_owned()))?;
    let vert_len = checked_buf_len(nvert, 3, "supersphere vert")?;
    let face_len = checked_buf_len(nface, 3, "supersphere face")?;

    let mut vert = Vec::with_capacity(vert_len);
    let mut face = Vec::with_capacity(face_len);

    vert.extend_from_slice(&[0.0_f32, 0.0, -1.0]);
    for i in 1..res {
        let v = -core::f64::consts::FRAC_PI_2 + (i as f64) * core::f64::consts::PI / (res as f64);
        for j in 0..res {
            let u =
                -core::f64::consts::PI + (j as f64) * 2.0 * core::f64::consts::PI / (res as f64);
            vert.push((aux_c(v, n) * aux_c(u, e)) as f32);
            vert.push((aux_c(v, n) * aux_s(u, e)) as f32);
            vert.push(aux_s(v, n) as f32);
        }
    }
    vert.extend_from_slice(&[0.0_f32, 0.0, 1.0]);

    for j in 0..res {
        let v2 = (1 + j) as i32;
        let v3 = (1 + (j + 1) % res) as i32;
        face.extend_from_slice(&[0, v3, v2]);
    }
    for i in 0..(res - 2) {
        for j in 0..res {
            let v1 = (1 + i * res + j) as i32;
            let v2 = (1 + i * res + (j + 1) % res) as i32;
            let v4 = (1 + (i + 1) * res + j) as i32;
            let v3 = (1 + (i + 1) * res + (j + 1) % res) as i32;
            face.extend_from_slice(&[v1, v2, v4, v2, v3, v4]);
        }
    }
    let north = (nvert - 1) as i32;
    let last_ring = 1 + (res - 2) * res;
    for j in 0..res {
        let v1 = (last_ring + j) as i32;
        let v2 = (last_ring + (j + 1) % res) as i32;
        face.extend_from_slice(&[v1, v2, north]);
    }

    Ok(RawMeshData {
        vert,
        face,
        ..RawMeshData::default()
    })
}

fn make_supertorus(res: usize, radius: f64, s: f64, t: f64) -> Result<RawMeshData, MeshError> {
    let nvert = res
        .checked_mul(res)
        .ok_or_else(|| MeshError::InvalidBuiltinParam("supertorus vertex overflow".to_owned()))?;
    let nface = nvert
        .checked_mul(2)
        .ok_or_else(|| MeshError::InvalidBuiltinParam("supertorus face overflow".to_owned()))?;
    let vert_len = checked_buf_len(nvert, 3, "supertorus vert")?;
    let face_len = checked_buf_len(nface, 3, "supertorus face")?;

    let mut vert = vec![0.0_f32; vert_len];
    let mut face = vec![0_i32; face_len];

    for i in 0..res {
        for j in 0..res {
            let u = 2.0 * core::f64::consts::PI * (i as f64) / (res as f64);
            let v = 2.0 * core::f64::consts::PI * (j as f64) / (res as f64);
            let vidx = i * res + j;
            vert[3 * vidx] = ((1.0 + radius * aux_c(v, s)) * aux_c(u, t)) as f32;
            vert[3 * vidx + 1] = ((1.0 + radius * aux_c(v, s)) * aux_s(u, t)) as f32;
            vert[3 * vidx + 2] = (radius * aux_s(v, s)) as f32;
        }
    }

    let mut fidx = 0_usize;
    for i in 0..res {
        for j in 0..res {
            let inx = (i + 1) % res;
            let jnx = (j + 1) % res;
            let v1 = (i * res + j) as i32;
            let v2 = (inx * res + j) as i32;
            let v3 = (inx * res + jnx) as i32;
            let v4 = (i * res + jnx) as i32;
            face[3 * fidx] = v1;
            face[3 * fidx + 1] = v2;
            face[3 * fidx + 2] = v4;
            fidx += 1;
            face[3 * fidx] = v2;
            face[3 * fidx + 1] = v3;
            face[3 * fidx + 2] = v4;
            fidx += 1;
        }
    }

    Ok(RawMeshData {
        vert,
        face,
        ..RawMeshData::default()
    })
}

fn make_wedge(resolution: [usize; 2], fov: [f64; 2], gamma: f64) -> Result<RawMeshData, MeshError> {
    let nvert = resolution[0]
        .checked_mul(resolution[1])
        .ok_or_else(|| MeshError::InvalidBuiltinParam("wedge vertex overflow".to_owned()))?;
    let vert_len = checked_buf_len(nvert, 3, "wedge vert")?;
    let norm_len = checked_buf_len(nvert, 9, "wedge normal")?;

    let mut x_edges = linspace(-1.0, 1.0, resolution[0] + 1);
    let mut y_edges = linspace(-1.0, 1.0, resolution[1] + 1);
    let sx = fov[0] * core::f64::consts::PI / 180.0;
    let sy = fov[1] * core::f64::consts::PI / 180.0;
    for x in &mut x_edges {
        *x = fovea(*x, gamma) * sx;
    }
    for y in &mut y_edges {
        *y = fovea(*y, gamma) * sy;
    }

    let mut vert = vec![0.0_f32; vert_len];
    let mut normal = vec![0.0_f32; norm_len];

    for i in 0..resolution[0] {
        for j in 0..resolution[1] {
            let a = 0.5 * (x_edges[i + 1] + x_edges[i]);
            let e = 0.5 * (y_edges[j + 1] + y_edges[j]);
            let vidx = i * resolution[1] + j;
            vert[3 * vidx] = (e.cos() * a.sin()) as f32;
            vert[3 * vidx + 1] = e.sin() as f32;
            vert[3 * vidx + 2] = (-e.cos() * a.cos()) as f32;

            let mut ta = [e.cos() * a.cos(), 0.0, e.cos() * a.sin()];
            let mut te = [-e.sin() * a.sin(), e.cos(), e.sin() * a.cos()];
            let tanorm = (ta[0] * ta[0] + ta[1] * ta[1] + ta[2] * ta[2]).sqrt();
            if tanorm > 0.0 {
                for c in &mut ta {
                    *c /= tanorm;
                }
            }
            let tenorm = (te[0] * te[0] + te[1] * te[1] + te[2] * te[2]).sqrt();
            if tenorm > 0.0 {
                for c in &mut te {
                    *c /= tenorm;
                }
            }
            let nrm = [
                te[1] * ta[2] - te[2] * ta[1],
                te[2] * ta[0] - te[0] * ta[2],
                te[0] * ta[1] - te[1] * ta[0],
            ];
            let base = 9 * vidx;
            for k in 0..3 {
                normal[base + k] = nrm[k] as f32;
                normal[base + 3 + k] = ta[k] as f32;
                normal[base + 6 + k] = te[k] as f32;
            }
        }
    }

    Ok(RawMeshData {
        vert,
        normal,
        ..RawMeshData::default()
    })
}

fn make_rect(resolution: [usize; 2]) -> Result<RawMeshData, MeshError> {
    let nvert = resolution[0]
        .checked_mul(resolution[1])
        .ok_or_else(|| MeshError::InvalidBuiltinParam("plate vertex overflow".to_owned()))?;
    let ncell = (resolution[0] - 1)
        .checked_mul(resolution[1] - 1)
        .ok_or_else(|| MeshError::InvalidBuiltinParam("plate cell overflow".to_owned()))?;
    let vert_len = checked_buf_len(nvert, 3, "plate vert")?;
    let norm_len = checked_buf_len(nvert, 9, "plate normal")?;
    let face_len = checked_buf_len(ncell, 6, "plate face")?;

    let mut vert = vec![0.0_f32; vert_len];
    let mut normal = vec![0.0_f32; norm_len];
    let mut face = vec![0_i32; face_len];

    let dx = 2.0 / (resolution[0] as f64);
    let dy = 2.0 / (resolution[1] as f64);
    for i in 0..resolution[0] {
        for j in 0..resolution[1] {
            let vidx = i * resolution[1] + j;
            vert[3 * vidx] = (-1.0 + (i as f64 + 0.5) * dx) as f32;
            vert[3 * vidx + 1] = (-1.0 + (j as f64 + 0.5) * dy) as f32;
            vert[3 * vidx + 2] = -1.0;
            normal[9 * vidx] = 1.0;
            normal[9 * vidx + 4] = 1.0;
            normal[9 * vidx + 8] = 1.0;

            if i > 0 && j > 0 {
                let cell = (i - 1) * (resolution[1] - 1) + (j - 1);
                face[6 * cell] = ((i - 1) * resolution[1] + (j - 1)) as i32;
                face[6 * cell + 1] = (i * resolution[1] + (j - 1)) as i32;
                face[6 * cell + 2] = ((i - 1) * resolution[1] + j) as i32;
                face[6 * cell + 3] = (i * resolution[1] + j) as i32;
                face[6 * cell + 4] = ((i - 1) * resolution[1] + j) as i32;
                face[6 * cell + 5] = (i * resolution[1] + (j - 1)) as i32;
            }
        }
    }

    Ok(RawMeshData {
        vert,
        normal,
        face,
        suggested_inertia: Some(MeshInertia::Shell),
        ..RawMeshData::default()
    })
}

fn make_cone(nedge: usize, radius: f64) -> Result<RawMeshData, MeshError> {
    let nvert = nedge
        .checked_add(if radius > 0.0 { nedge } else { 1 })
        .ok_or_else(|| MeshError::InvalidBuiltinParam("cone vertex overflow".to_owned()))?;
    let vert_len = checked_buf_len(nvert, 3, "cone vert")?;
    let mut vert = vec![0.0_f32; vert_len];

    for i in 0..nedge {
        let ang = 2.0 * (i as f64) * core::f64::consts::PI / (nedge as f64);
        vert[3 * i] = ang.cos() as f32;
        vert[3 * i + 1] = ang.sin() as f32;
        vert[3 * i + 2] = -1.0;
    }

    if radius > 0.0 {
        for i in nedge..(2 * nedge) {
            let ang = 2.0 * (i as f64) * core::f64::consts::PI / (nedge as f64);
            vert[3 * i] = (radius * ang.cos()) as f32;
            vert[3 * i + 1] = (radius * ang.sin()) as f32;
            vert[3 * i + 2] = 1.0;
        }
    } else {
        vert[3 * nedge + 2] = 1.0;
    }

    Ok(RawMeshData {
        vert,
        ..RawMeshData::default()
    })
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Mesh compilation pipeline mirroring `mjCMesh::Process()` (`src/user/user_mesh.cc`),
//! including STL/OBJ/MSH loaders, procedural builtin meshes, convex hull graph & polygon
//! extraction, inertia/principal-axis reorientation, BVH, 4.1 SDF octree, and SIMD hull blocks.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

pub mod loaders;
pub mod octree;

use core::fmt;
use std::collections::BTreeMap;

use mujoco_types::{Real, f64_to_real};

#[cfg(feature = "extensions")]
pub use loaders::decode_ply;
pub use loaders::{
    MeshBuiltin, RawMeshData, decode_mesh_bytes, decode_msh, decode_obj, decode_stl,
    make_builtin_mesh,
};
pub use octree::{MeshBvh, MeshOctree, MeshPseudonormals};

/// Minimum mesh vertex count to enable hill-climbing hull blocks (`mjMESH_HILLCLIMB_MIN`).
pub const MJ_MESH_HILLCLIMB_MIN: usize = 10;

/// Mesh inertia computation mode mirroring `mjtMeshInertia` (`include/mujoco/mjspec.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum MeshInertia {
    /// Compute volume and inertia from the convex hull (`mjMESH_INERTIA_CONVEX`).
    Convex = 0,
    /// Exact signed-tetrahedron volume/inertia requiring consistent winding (`mjMESH_INERTIA_EXACT`).
    Exact = 1,
    /// Unsigned-tetrahedron legacy volume/inertia (`mjMESH_INERTIA_LEGACY`).
    #[default]
    Legacy = 2,
    /// Surface-shell inertia (`mjMESH_INERTIA_SHELL`).
    Shell = 3,
}

/// `mjMINVAL` threshold in `f64` for mesh geometry compilation.
const MJ_MINVAL_F64: f64 = 1e-15;
/// `mjEPS` threshold used for Newell normal check.
const MJ_EPS_F64: f64 = 1e-14;

/// Errors returned during mesh decoding, builtin generation, or compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshError {
    /// Mesh file syntax, header, or payload error.
    ParseError(String),
    /// Invalid procedural builtin parameter or unsafe buffer size (`D-MESH-BUILTIN-UNCHECKED`).
    InvalidBuiltinParam(String),
    /// Invalid `maxhullvert` (`!= -1 && < 4`; `D-CODE-BUILT`).
    InvalidMaxHullVert(i32),
    /// Convex hull construction failed or produced no hull when required (`D-MESH-HULL-WARNING`).
    HullError(String),
    /// Geometry validation, inconsistent winding, or degenerate inertia/volume error.
    CompileError(String),
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParseError(msg) => write!(f, "mesh parse error: {msg}"),
            Self::InvalidBuiltinParam(msg) => write!(f, "invalid builtin mesh parameter: {msg}"),
            Self::InvalidMaxHullVert(v) => {
                write!(f, "maxhullvert must be larger than 3 (got {v})")
            }
            Self::HullError(msg) => write!(f, "mesh convex hull error: {msg}"),
            Self::CompileError(msg) => write!(f, "mesh compile error: {msg}"),
        }
    }
}

impl std::error::Error for MeshError {}

/// Input specification for compiling a mesh (`mjCMesh` / `mjsMesh` fields).
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct MeshCompileInput {
    /// Mesh name (used in diagnostics).
    pub name: String,
    /// Raw geometry (from file decoder, builtin generator, or user arrays).
    pub raw: RawMeshData,
    /// User reference offset subtracted before rotation/scaling (`refpos`).
    pub refpos: [f64; 3],
    /// User reference orientation quaternion `[w, x, y, z]` (`refquat`).
    pub refquat: [f64; 4],
    /// Per-axis scale (`scale`; negative determinant triggers winding flip).
    pub scale: [f64; 3],
    /// Inertia computation mode (`Convex`, `Exact`, `Legacy`, `Shell`).
    pub inertia: MeshInertia,
    /// Smooth vertex normals across sharp creases (`smoothnormal`).
    pub smoothnormal: bool,
    /// Force convex hull graph construction even if faces exist (`needhull`).
    pub needhull: bool,
    /// Build 4.1 SDF octree (`needsdf`).
    pub needsdf: bool,
    /// Maximum convex hull vertices (`None` or `Some(-1)` for unlimited, `Some(k >= 4)`).
    pub maxhullvert: Option<i32>,
    /// Reorient mesh to principal axes of inertia (`true` for standard meshes).
    pub needreorient: bool,
    /// Maximum octree subdivision depth when `needsdf` is `true` (default `6`).
    pub octree_max_depth: i32,
    /// Laplacian smoothing passes for octree SDF coefficients (default `0`).
    pub octree_smoothing: usize,
}

impl Default for MeshCompileInput {
    fn default() -> Self {
        Self {
            name: String::new(),
            raw: RawMeshData::default(),
            refpos: [0.0, 0.0, 0.0],
            refquat: [1.0, 0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            inertia: MeshInertia::Legacy,
            smoothnormal: false,
            needhull: true,
            needsdf: false,
            maxhullvert: None,
            needreorient: true,
            octree_max_depth: 6,
            octree_smoothing: 0,
        }
    }
}

/// 4-wide SoA edge blocks for SIMD hill-climbing (`mesh_hullblk`, `mesh_hulledge_*`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshHullBlocks {
    /// Number of hull vertices (`0` when `nvert < MJ_MESH_HILLCLIMB_MIN` or no hull).
    pub nhullvert: usize,
    /// Number of 4-wide edge blocks (`nhullblk`).
    pub nhullblk: usize,
    /// Per-hull-vertex `[start_blk, end_blk]` ranges (`2 * nhullvert`).
    pub hullblk: Vec<i32>,
    /// 4-wide SoA neighbor coordinates `[x0..3, y0..3, z0..3]` per block (`12 * nhullblk`).
    pub hulledge_vert: Vec<f32>,
    /// 4-wide neighbor local hull vertex IDs per block (`4 * nhullblk`).
    pub hulledge_id: Vec<i32>,
}

/// Compiled mesh ready to pack into `MjModel` arrays (`mjCMesh` post-`Process()`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledMesh {
    /// Center-of-mass translation subtracted during reorientation (`mesh_pos`).
    pub pos: [Real; 3],
    /// Principal-axis rotation quaternion `[w, x, y, z]` (`mesh_quat`).
    pub quat: [Real; 4],
    /// Equivalent inertia box half-sizes (`boxsz`).
    pub boxsz: [f64; 3],
    /// Volume (or surface area for `MeshInertia::Shell`).
    pub volume: f64,
    /// Axis-aligned bounding box `[xmin, ymin, zmin, xmax, ymax, zmax]` in mesh frame.
    pub aamm: [f64; 6],
    /// Reoriented `f32` vertices (`mesh_vert`, `3 * nvert`).
    pub vert: Vec<f32>,
    /// Reoriented `f32` vertex normals (`mesh_normal`, `3 * nnormal`).
    pub normal: Vec<f32>,
    /// Texture coordinates (`mesh_texcoord`, `2 * ntexcoord`).
    pub texcoord: Vec<f32>,
    /// Triangle vertex indices (`mesh_face`, `3 * nface`).
    pub face: Vec<i32>,
    /// Triangle normal indices (`mesh_facenormal`, `3 * nface`).
    pub facenormal: Vec<i32>,
    /// Triangle texcoord indices (`mesh_facetexcoord`, `3 * nface`).
    pub facetexcoord: Vec<i32>,
    /// Flat MuJoCo convex hull graph (`mesh_graph`, empty if no hull).
    pub graph: Vec<i32>,
    /// 27-direction extrema local hull vertex IDs (`mesh_extrema`, `-1` if no hull).
    pub extrema: [i32; 27],
    /// 4-wide SoA SIMD hill-climbing blocks.
    pub hull_blocks: MeshHullBlocks,
    /// Merged convex hull polygons (`polygons[p]` = CCW vertex indices).
    pub polygons: Vec<Vec<i32>>,
    /// Unit outward normal for each polygon (`mesh_polynormal`, `3 * npoly`).
    pub polygon_normals: Vec<Real>,
    /// Per-vertex incident polygon list (`mesh_polymap*`, length `nvert`).
    pub polygon_map: Vec<Vec<i32>>,
    /// Face triangle BVH.
    pub bvh: MeshBvh,
    /// Optional 4.1 SDF octree (`noct == 0` when `needsdf == false`).
    pub octree: MeshOctree,
}

// ------------------------------ Math & eig3 helpers (`user_util.cc`) ------------------------------

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3_mut(v: &mut [f64; 3]) -> f64 {
    let n = dot3(*v, *v).sqrt();
    if n > MJ_MINVAL_F64 {
        v[0] /= n;
        v[1] /= n;
        v[2] /= n;
    }
    n
}

#[inline]
fn norm4_mut(q: &mut [f64; 4]) {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > MJ_MINVAL_F64 {
        q[0] /= n;
        q[1] /= n;
        q[2] /= n;
        q[3] /= n;
    } else {
        *q = [1.0, 0.0, 0.0, 0.0];
    }
}

#[inline]
fn quat2mat(q: [f64; 4]) -> [f64; 9] {
    let (q00, q01, q02, q03) = (q[0] * q[0], q[0] * q[1], q[0] * q[2], q[0] * q[3]);
    let (q11, q12, q13) = (q[1] * q[1], q[1] * q[2], q[1] * q[3]);
    let (q22, q23, q33) = (q[2] * q[2], q[2] * q[3], q[3] * q[3]);
    [
        q00 + q11 - q22 - q33,
        2.0 * (q12 - q03),
        2.0 * (q13 + q02),
        2.0 * (q12 + q03),
        q00 - q11 + q22 - q33,
        2.0 * (q23 - q01),
        2.0 * (q13 - q02),
        2.0 * (q23 + q01),
        q00 - q11 - q22 + q33,
    ]
}

#[inline]
fn mul_quat(qa: [f64; 4], qb: [f64; 4]) -> [f64; 4] {
    [
        qa[0] * qb[0] - qa[1] * qb[1] - qa[2] * qb[2] - qa[3] * qb[3],
        qa[0] * qb[1] + qa[1] * qb[0] + qa[2] * qb[3] - qa[3] * qb[2],
        qa[0] * qb[2] - qa[1] * qb[3] + qa[2] * qb[0] + qa[3] * qb[1],
        qa[0] * qb[3] + qa[1] * qb[2] - qa[2] * qb[1] + qa[3] * qb[0],
    ]
}

#[inline]
fn mul_mat3(a: [f64; 9], b: [f64; 9]) -> [f64; 9] {
    let mut r = [0.0_f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
        }
    }
    r
}

#[inline]
fn transpose3(m: [f64; 9]) -> [f64; 9] {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

#[inline]
fn mul_mat_vec3(m: [f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

#[inline]
fn mul_mat_t_vec3(m: [f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

/// Eigenvalue decomposition of symmetric 3×3 matrix matching `mjuu_eig3` (`src/user/user_util.cc`).
///
/// Returns `(eigval, eigvec, quat)` with eigenvalues sorted descending and `quat` storing the
/// right-handed eigenvector frame rotation.
pub fn eig3(mat: [f64; 9], reltol: f64) -> ([f64; 3], [f64; 9], [f64; 4]) {
    const K_EIG_TOL: f64 = 4e-15;
    const K_EIG_EPS: f64 = 1e-12;

    let mut scale = 0.0_f64;
    for &v in &mat {
        scale = scale.max(v.abs());
    }
    let tol = scale * reltol.max(K_EIG_TOL);

    let mut quat = [1.0_f64, 0.0, 0.0, 0.0];
    let mut eigval = [0.0_f64; 3];
    let mut eigvec;

    for _ in 0..500 {
        eigvec = quat2mat(quat);
        let d = mul_mat3(mul_mat3(transpose3(eigvec), mat), eigvec);
        eigval = [d[0], d[4], d[8]];

        let (rk, ck, rotk) = if d[1].abs() > d[2].abs() && d[1].abs() > d[5].abs() {
            (0_usize, 1_usize, 2_usize)
        } else if d[2].abs() > d[5].abs() {
            (0_usize, 2_usize, 1_usize)
        } else {
            (1_usize, 2_usize, 0_usize)
        };

        if d[3 * rk + ck].abs() <= tol {
            break;
        }

        let tau = (d[4 * ck] - d[4 * rk]) / (2.0 * d[3 * rk + ck]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let h = t / (1.0 + (1.0 + t * t).sqrt());
        let mut qstep = [0.0_f64; 4];
        qstep[0] = 1.0 / (1.0 + h * h).sqrt();
        qstep[rotk + 1] = (if rotk == 1 { h } else { -h }) * qstep[0];

        quat = mul_quat(quat, qstep);
        norm4_mut(&mut quat);
    }

    let eps = scale * reltol.max(K_EIG_EPS);
    for j in 0..3 {
        let j1 = j % 2;
        if eigval[j1] + eps < eigval[j1 + 1] {
            eigval.swap(j1, j1 + 1);
            let mut qrot = [0.0_f64; 4];
            #[allow(clippy::approx_constant)]
            {
                qrot[0] = 0.707_106_781_186_548;
            }
            qrot[(j1 + 2) % 3 + 1] = qrot[0];
            quat = mul_quat(quat, qrot);
            norm4_mut(&mut quat);
        }
    }

    eigvec = quat2mat(quat);
    (eigval, eigvec, quat)
}

#[inline]
fn triangle_area_normal_center(
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    let center = [
        (v1[0] + v2[0] + v3[0]) / 3.0,
        (v1[1] + v2[1] + v3[1]) / 3.0,
        (v1[2] + v2[2] + v3[2]) / 3.0,
    ];
    let b = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
    let c = [v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2]];
    let mut n = cross3(b, c);
    let len = dot3(n, n).sqrt();
    if len < MJ_MINVAL_F64 {
        return (0.0, [0.0; 3], center);
    }
    n[0] /= len;
    n[1] /= len;
    n[2] /= len;
    (0.5 * len, n, center)
}

#[inline]
fn face_normal_and_twice_area(dvert: &[f64], f: &[i32]) -> ([f64; 3], f64) {
    let i0 = f[0] as usize;
    let i1 = f[1] as usize;
    let i2 = f[2] as usize;
    let v01 = [
        dvert[3 * i1] - dvert[3 * i0],
        dvert[3 * i1 + 1] - dvert[3 * i0 + 1],
        dvert[3 * i1 + 2] - dvert[3 * i0 + 2],
    ];
    let v02 = [
        dvert[3 * i2] - dvert[3 * i0],
        dvert[3 * i2 + 1] - dvert[3 * i0 + 1],
        dvert[3 * i2 + 2] - dvert[3 * i0 + 2],
    ];
    let mut nrm = cross3(v01, v02);
    let len = norm3_mut(&mut nrm);
    (nrm, len)
}

// ------------------------------ Coplanar polygon merger (`MeshPolygon`) ------------------------------

struct MeshPolygon {
    edges: Vec<(i32, i32)>,
    islands: Vec<usize>,
    island_verts: Vec<Vec<i32>>,
    normal: [f64; 3],
}

impl MeshPolygon {
    fn new(v1i: i32, v2i: i32, v3i: i32, theta: f64, phi: f64) -> Self {
        Self {
            edges: vec![(v1i, v2i), (v2i, v3i), (v3i, v1i)],
            islands: vec![0, 0, 0],
            island_verts: vec![vec![v1i, v2i, v3i]],
            normal: [theta.cos() * phi.sin(), theta.sin() * phi.sin(), phi.cos()],
        }
    }

    fn combine_islands(&mut self, island1: &mut usize, island2: &mut usize) {
        if *island2 < *island1 {
            core::mem::swap(island1, island2);
        }
        let i1 = *island1;
        let i2 = *island2;
        for isl in &mut self.islands {
            if *isl == i2 {
                *isl = i1;
            } else if *isl > i2 {
                *isl -= 1;
            }
        }
        let moved = self.island_verts.remove(i2);
        self.island_verts[i1].extend_from_slice(&moved);
    }

    fn insert_face(&mut self, v1: i32, v2: i32, v3: i32) {
        let mut add = [true; 3];
        let mut island: Option<usize> = None;
        let query = [(v2, v1), (v3, v2), (v1, v3)];

        for (eidx, &(a, b)) in query.iter().enumerate() {
            if let Some(pos) = self.edges.iter().position(|&(ea, eb)| ea == a && eb == b) {
                let mut isl2 = self.islands[pos];
                add[eidx] = false;
                self.edges.remove(pos);
                self.islands.remove(pos);
                if let Some(mut isl1) = island {
                    if isl2 != isl1 {
                        self.combine_islands(&mut isl1, &mut isl2);
                        island = Some(isl1);
                    }
                } else {
                    island = Some(isl2);
                }
            }
        }

        let isl = if let Some(i) = island {
            i
        } else {
            let i = self.island_verts.len();
            self.island_verts.push(Vec::new());
            i
        };
        self.island_verts[isl].extend_from_slice(&[v1, v2, v3]);

        let tri_edges = [(v1, v2), (v2, v3), (v3, v1)];
        for (eidx, &edge) in tri_edges.iter().enumerate() {
            if add[eidx] {
                self.edges.push(edge);
                self.islands.push(isl);
            }
        }
    }

    fn paths(&self) -> (Vec<Vec<i32>>, Vec<Vec<i32>>) {
        let mut paths = Vec::new();
        let mut verts = Vec::new();
        for isl in 0..self.island_verts.len() {
            let mut path = Vec::new();
            for j in 0..self.edges.len() {
                if self.islands[j] == isl {
                    path.push(self.edges[j].0);
                    path.push(self.edges[j].1);
                    break;
                }
            }
            if path.is_empty() {
                continue;
            }
            let Some(&mut_start) = path.last() else {
                continue;
            };
            let mut next = mut_start;
            for _ in 0..self.edges.len() {
                let mut finished = false;
                for k in 0..self.edges.len() {
                    if self.islands[k] == isl && self.edges[k].0 == next {
                        next = self.edges[k].1;
                        if next == path[0] {
                            paths.push(path.clone());
                            verts.push(self.island_verts[isl].clone());
                            finished = true;
                            break;
                        }
                        path.push(next);
                        break;
                    }
                }
                if finished {
                    break;
                }
            }
        }
        (paths, verts)
    }
}

fn mesh_polygon_key(
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
    angle_tol: f64,
) -> Option<(i64, i64)> {
    let d12 = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
    let d13 = [v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2]];
    let mut n = cross3(d12, d13);
    let norm = dot3(n, n).sqrt();
    if norm < MJ_MINVAL_F64 {
        return None;
    }
    n[0] /= norm;
    n[1] /= norm;
    n[2] /= norm;

    if n[2].abs() > 1.0 - 1e-7 {
        let rphi = if n[2] < 0.0 {
            (core::f64::consts::PI / angle_tol).round() as i64
        } else {
            0
        };
        return Some((0, rphi));
    }

    let mut rtheta = (n[1].atan2(n[0]) / angle_tol).round() as i64;
    let rphi = (n[2].clamp(-1.0, 1.0).acos() / angle_tol).round() as i64;
    let rpole = (core::f64::consts::PI / angle_tol).round() as i64;
    if rtheta == -rpole {
        rtheta = rpole;
    }
    Some((rtheta, rphi))
}

fn make_polygons(
    dvert: &[f64],
    graph: &[i32],
    nvert: usize,
) -> (Vec<Vec<i32>>, Vec<f64>, Vec<Vec<i32>>) {
    const K_ANGLE_TOL: f64 = 0.01;
    let mut map: BTreeMap<(i64, i64), MeshPolygon> = BTreeMap::new();
    let mut polygons = Vec::new();
    let mut poly_normals = Vec::new();
    let mut poly_map = vec![Vec::new(); nvert];

    if graph.len() < 2 {
        return (polygons, poly_normals, poly_map);
    }
    let numvert = graph[0] as usize;
    let numface = graph[1] as usize;
    let faces = &graph[2 + 3 * numvert + 3 * numface..];

    for i in 0..numface {
        let vi1 = faces[3 * i];
        let vi2 = faces[3 * i + 1];
        let vi3 = faces[3 * i + 2];
        let v1 = [
            dvert[3 * (vi1 as usize)],
            dvert[3 * (vi1 as usize) + 1],
            dvert[3 * (vi1 as usize) + 2],
        ];
        let v2 = [
            dvert[3 * (vi2 as usize)],
            dvert[3 * (vi2 as usize) + 1],
            dvert[3 * (vi2 as usize) + 2],
        ];
        let v3 = [
            dvert[3 * (vi3 as usize)],
            dvert[3 * (vi3 as usize) + 1],
            dvert[3 * (vi3 as usize) + 2],
        ];
        let Some(key) = mesh_polygon_key(v1, v2, v3, K_ANGLE_TOL) else {
            continue;
        };
        if let Some(poly) = map.get_mut(&key) {
            poly.insert_face(vi1, vi2, vi3);
        } else {
            let theta = K_ANGLE_TOL * (key.0 as f64);
            let phi = K_ANGLE_TOL * (key.1 as f64);
            map.insert(key, MeshPolygon::new(vi1, vi2, vi3, theta, phi));
        }
    }

    for poly in map.values() {
        let (paths, mut verts) = poly.paths();
        for i in 0..paths.len() {
            if paths[i].len() < 3 {
                continue;
            }
            verts[i].sort_unstable();
            verts[i].dedup();
            let poly_id = polygons.len() as i32;
            for &v in &verts[i] {
                poly_map[v as usize].push(poly_id);
            }
            polygons.push(paths[i].clone());
            poly_normals.extend_from_slice(&poly.normal);
        }
    }

    (polygons, poly_normals, poly_map)
}

fn make_polygon_normals(dvert: &[f64], polygons: &[Vec<i32>]) -> Vec<Real> {
    let mut out = vec![0.0 as Real; 3 * polygons.len()];
    for (i, poly) in polygons.iter().enumerate() {
        let mut n = [0.0_f64; 3];
        let nv = poly.len();
        for j in 0..nv {
            let i0 = poly[j] as usize;
            let i1 = poly[(j + 1) % nv] as usize;
            let v0 = [dvert[3 * i0], dvert[3 * i0 + 1], dvert[3 * i0 + 2]];
            let v1 = [dvert[3 * i1], dvert[3 * i1 + 1], dvert[3 * i1 + 2]];
            n[0] += (v0[1] - v1[1]) * (v0[2] + v1[2]);
            n[1] += (v0[2] - v1[2]) * (v0[0] + v1[0]);
            n[2] += (v0[0] - v1[0]) * (v0[1] + v1[1]);
        }
        let nrm = dot3(n, n).sqrt();
        if nrm < MJ_EPS_F64 {
            out[3 * i] = 1.0;
            out[3 * i + 1] = 0.0;
            out[3 * i + 2] = 0.0;
        } else {
            out[3 * i] = f64_to_real(n[0] / nrm);
            out[3 * i + 1] = f64_to_real(n[1] / nrm);
            out[3 * i + 2] = f64_to_real(n[2] / nrm);
        }
    }
    out
}

/// Build 27-direction extrema and 4-wide SoA edge blocks (`user_model.cc:3430-3492`).
fn build_extrema_and_hull_blocks(vert: &[f32], graph: &[i32]) -> ([i32; 27], MeshHullBlocks) {
    let mut extrema = [-1_i32; 27];
    if graph.len() < 2 {
        return (extrema, MeshHullBlocks::default());
    }
    let numvert = graph[0] as usize;
    let vert_edgeadr = &graph[2..2 + numvert];
    let vert_globalid = &graph[2 + numvert..2 + 2 * numvert];
    let edge_localid = &graph[2 + 2 * numvert..];

    let mut max_val = [f32::NEG_INFINITY; 27];
    for local_id in 0..numvert {
        let g = vert_globalid[local_id] as usize;
        let x = vert[3 * g];
        let y = vert[3 * g + 1];
        let z = vert[3 * g + 2];
        let mut k = 0_usize;
        for cx in -1..=1_i32 {
            for cy in -1..=1_i32 {
                for cz in -1..=1_i32 {
                    let dot = x * (cx as f32) + y * (cy as f32) + z * (cz as f32);
                    if dot > max_val[k] {
                        max_val[k] = dot;
                        extrema[k] = local_id as i32;
                    }
                    k += 1;
                }
            }
        }
    }

    let nvert = vert.len() / 3;
    if nvert < MJ_MESH_HILLCLIMB_MIN {
        return (extrema, MeshHullBlocks::default());
    }

    let mut nhullblk = 0_usize;
    for local_id in 0..numvert {
        let e0 = vert_edgeadr[local_id] as usize;
        let mut deg = 0_usize;
        while edge_localid[e0 + deg] >= 0 {
            deg += 1;
        }
        nhullblk += (deg + 3) >> 2;
    }

    let mut hullblk = vec![0_i32; 2 * numvert];
    let mut hulledge_vert = vec![0.0_f32; 12 * nhullblk];
    let mut hulledge_id = vec![0_i32; 4 * nhullblk];
    let mut blk_adr = 0_usize;

    for local_id in 0..numvert {
        let b0 = blk_adr;
        let e0 = vert_edgeadr[local_id] as usize;
        let mut deg = 0_usize;
        while edge_localid[e0 + deg] >= 0 {
            deg += 1;
        }
        let ug = vert_globalid[local_id] as usize;
        let (ux, uy, uz) = (vert[3 * ug], vert[3 * ug + 1], vert[3 * ug + 2]);

        let mut off = 0_usize;
        while off < deg {
            let ev_base = 12 * blk_adr;
            let ei_base = 4 * blk_adr;
            for k in 0..4 {
                if off + k < deg {
                    let nb = edge_localid[e0 + off + k] as usize;
                    let ng = vert_globalid[nb] as usize;
                    hulledge_vert[ev_base + k] = vert[3 * ng];
                    hulledge_vert[ev_base + 4 + k] = vert[3 * ng + 1];
                    hulledge_vert[ev_base + 8 + k] = vert[3 * ng + 2];
                    hulledge_id[ei_base + k] = nb as i32;
                } else {
                    hulledge_vert[ev_base + k] = ux;
                    hulledge_vert[ev_base + 4 + k] = uy;
                    hulledge_vert[ev_base + 8 + k] = uz;
                    hulledge_id[ei_base + k] = local_id as i32;
                }
            }
            blk_adr += 1;
            off += 4;
        }
        hullblk[2 * local_id] = b0 as i32;
        hullblk[2 * local_id + 1] = blk_adr as i32;
    }

    (
        extrema,
        MeshHullBlocks {
            nhullvert: numvert,
            nhullblk,
            hullblk,
            hulledge_vert,
            hulledge_id,
        },
    )
}

/// Compile a [`MeshCompileInput`] into a [`CompiledMesh`] (`mjCMesh::Compile` + `Process`).
///
/// Enforces safety fixes `D-CODE-BUILT`, `D-MESH-HULL-WARNING`, and `D-MESH-SPLIT`.
///
/// # Errors
/// Returns [`MeshError`] on invalid `maxhullvert`, inconsistent winding (`Exact`), missing hull,
/// non-finite coordinates, or degenerate volume/inertia.
pub fn compile_mesh(input: &MeshCompileInput) -> Result<CompiledMesh, MeshError> {
    // 1. Validate `maxhullvert` (`D-CODE-BUILT`).
    if let Some(mhv) = input.maxhullvert
        && mhv != -1
        && mhv < 4
    {
        return Err(MeshError::InvalidMaxHullVert(mhv));
    }

    let raw = &input.raw;
    if raw.vert.len() < 12 {
        return Err(MeshError::CompileError(format!(
            "mesh '{}' requires at least 4 vertices",
            input.name
        )));
    }
    if !raw.vert.len().is_multiple_of(3)
        || !raw.normal.len().is_multiple_of(3)
        || !raw.texcoord.len().is_multiple_of(2)
        || !raw.face.len().is_multiple_of(3)
    {
        return Err(MeshError::CompileError(format!(
            "mesh '{}' has misaligned vertex/normal/texcoord/face array lengths",
            input.name
        )));
    }

    let nvert = raw.vert.len() / 3;
    if !raw.texcoord.is_empty()
        && raw.texcoord.len() != 2 * nvert
        && raw.facetexcoord.is_empty()
        && !raw.is_obj
    {
        return Err(MeshError::CompileError(format!(
            "mesh '{}' texcoord must be 2*nvert when facetexcoord is absent",
            input.name
        )));
    }
    for (idx, &vi) in raw.face.iter().enumerate() {
        if vi < 0 || (vi as usize) >= nvert {
            return Err(MeshError::CompileError(format!(
                "mesh '{}' face {} references out-of-range vertex {vi}",
                input.name,
                idx / 3
            )));
        }
    }

    let mut dvert: Vec<f64> = raw.vert.iter().map(|&v| f64::from(v)).collect();
    let mut normal = raw.normal.clone();
    let texcoord = raw.texcoord.clone();
    let mut face = raw.face.clone();
    let mut facenormal = raw.facenormal.clone();
    let mut facetexcoord = raw.facetexcoord.clone();
    let inertia = input.inertia;

    // 2. Half-edge orientation check for `Exact` inertia mode.
    if !face.is_empty() && inertia == MeshInertia::Exact {
        let mut halfedges: Vec<(i32, i32)> = Vec::with_capacity(face.len());
        for tri in face.as_chunks::<3>().0 {
            let v0 = tri[0] as usize;
            let v1 = tri[1] as usize;
            let v2 = tri[2] as usize;
            let (area, _, _) = triangle_area_normal_center(
                [dvert[3 * v0], dvert[3 * v0 + 1], dvert[3 * v0 + 2]],
                [dvert[3 * v1], dvert[3 * v1 + 1], dvert[3 * v1 + 2]],
                [dvert[3 * v2], dvert[3 * v2 + 1], dvert[3 * v2 + 2]],
            );
            if area > MJ_MINVAL_F64.sqrt() {
                halfedges.push((tri[0], tri[1]));
                halfedges.push((tri[1], tri[2]));
                halfedges.push((tri[2], tri[0]));
            }
        }
        halfedges.sort_unstable();
        if let Some(dup) = halfedges.windows(2).find(|w| w[0] == w[1]) {
            return Err(MeshError::CompileError(format!(
                "faces of mesh '{}' have inconsistent orientation on edge ({}, {})",
                input.name,
                dup[0].0 + 1,
                dup[0].1 + 1
            )));
        }
    }

    // 3. Convex hull graph (`MakeGraph` + `D-MESH-HULL-WARNING`).
    let need_hull = input.needhull || face.is_empty() || inertia == MeshInertia::Convex;
    let mut graph: Vec<i32> = if need_hull {
        match mujoco_qhull::build_convex_hull_graph(&dvert, input.maxhullvert) {
            Ok(Some(hull)) => hull.graph,
            Ok(None) => Vec::new(),
            Err(err) => return Err(MeshError::HullError(err.to_string())),
        }
    } else {
        Vec::new()
    };

    if graph.is_empty() && (face.is_empty() || inertia == MeshInertia::Convex) {
        return Err(MeshError::HullError(format!(
            "mesh '{}' requires a valid convex hull graph (`D-MESH-HULL-WARNING`)",
            input.name
        )));
    }

    // 4. Copy hull faces when input faces were omitted (`CopyGraph`).
    if face.is_empty() {
        let numvert = graph[0] as usize;
        let numface = graph[1] as usize;
        let face_start = 2 + 3 * numvert + 3 * numface;
        face.extend_from_slice(&graph[face_start..face_start + 3 * numface]);
    }
    let nface = face.len() / 3;

    // 5. Compute vertex normals when absent (`MakeNormal`).
    if normal.is_empty() {
        normal.resize(3 * nvert, 0.0_f32);
        if facenormal.is_empty() {
            facenormal.resize(3 * nface, 0);
        }
        for i in 0..nface {
            let tri = &face[3 * i..3 * i + 3];
            let (nrm, area) = face_normal_and_twice_area(&dvert, tri);
            for j in 0..3 {
                let vid = tri[j] as usize;
                for k in 0..3 {
                    normal[3 * vid + k] += (nrm[k] * area) as f32;
                }
                facenormal[3 * i + j] = tri[j];
            }
        }

        if !input.smoothnormal {
            let mut nremove = vec![0.0_f32; normal.len()];
            for i in 0..nface {
                let tri = &face[3 * i..3 * i + 3];
                let (nrm, area) = face_normal_and_twice_area(&dvert, tri);
                for j in 0..3 {
                    let vid = tri[j] as usize;
                    let mut vnrm = [
                        f64::from(normal[3 * vid]),
                        f64::from(normal[3 * vid + 1]),
                        f64::from(normal[3 * vid + 2]),
                    ];
                    let _ = norm3_mut(&mut vnrm);
                    if dot3(nrm, vnrm) < 0.8 {
                        for k in 0..3 {
                            nremove[3 * vid + k] += (nrm[k] * area) as f32;
                        }
                    }
                }
            }
            for i in 0..normal.len() {
                normal[i] -= nremove[i];
            }
        }

        for i in 0..(normal.len() / 3) {
            let len = (normal[3 * i] * normal[3 * i]
                + normal[3 * i + 1] * normal[3 * i + 1]
                + normal[3 * i + 2] * normal[3 * i + 2])
                .sqrt();
            if f64::from(len) > MJ_MINVAL_F64 {
                normal[3 * i] /= len;
                normal[3 * i + 1] /= len;
                normal[3 * i + 2] /= len;
            } else {
                normal[3 * i] = 0.0;
                normal[3 * i + 1] = 0.0;
                normal[3 * i + 2] = 1.0;
            }
        }
    }

    if !facenormal.is_empty() && facenormal.len() != face.len() {
        return Err(MeshError::CompileError(
            "face data must have the same size as face normal data".to_owned(),
        ));
    }
    if !facetexcoord.is_empty() {
        if texcoord.is_empty() {
            return Err(MeshError::CompileError(
                "facetexcoord specified without texcoord".to_owned(),
            ));
        }
        if facetexcoord.len() != face.len() {
            return Err(MeshError::CompileError(
                "face data must have the same size as face texcoord data".to_owned(),
            ));
        }
        let nt = (texcoord.len() / 2) as i32;
        if let Some(&bad) = facetexcoord.iter().find(|&&ti| ti < 0 || ti >= nt) {
            return Err(MeshError::CompileError(format!(
                "facetexcoord index {bad} out of bounds (ntexcoord={nt})"
            )));
        }
    }
    if facetexcoord.is_empty() && !texcoord.is_empty() {
        facetexcoord.clone_from(&face);
    }
    if facenormal.is_empty() {
        let normal_per_vert = (normal.len() / raw.vert.len()).max(1) as i32;
        facenormal = face.iter().map(|&f| normal_per_vert * f).collect();
    }

    // 6. Merge coplanar hull triangles into convex polygons (`MakePolygons`).
    let (mut polygons, _raw_poly_nrm, polygon_map) = if graph.is_empty() {
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        make_polygons(&dvert, &graph, nvert)
    };

    // 7. Flip winding if scale is left-handed.
    if input.scale[0] * input.scale[1] * input.scale[2] < 0.0 {
        for tri in face.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
        for tri in facenormal.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
        for tri in facetexcoord.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
        if graph.len() >= 2 {
            let numvert = graph[0] as usize;
            let numface = graph[1] as usize;
            let fbase = 2 + 3 * numvert + 3 * numface;
            for f in 0..numface {
                graph.swap(fbase + 3 * f + 1, fbase + 3 * f + 2);
            }
            for poly in &mut polygons {
                if poly.len() > 1 {
                    poly[1..].reverse();
                }
            }
        }
    }

    // 8. Apply `refpos`, `refquat`, and `scale` transformations (`ApplyTransformations`).
    if input.refpos != [0.0, 0.0, 0.0] {
        for i in 0..nvert {
            dvert[3 * i] -= input.refpos[0];
            dvert[3 * i + 1] -= input.refpos[1];
            dvert[3 * i + 2] -= input.refpos[2];
        }
    }
    if input.refquat != [1.0, 0.0, 0.0, 0.0] {
        let mut q = input.refquat;
        norm4_mut(&mut q);
        let mat = quat2mat(q);
        for i in 0..nvert {
            let p = mul_mat_t_vec3(mat, [dvert[3 * i], dvert[3 * i + 1], dvert[3 * i + 2]]);
            dvert[3 * i..3 * i + 3].copy_from_slice(&p);
        }
        for i in 0..(normal.len() / 3) {
            let n1 = mul_mat_t_vec3(
                mat,
                [
                    f64::from(normal[3 * i]),
                    f64::from(normal[3 * i + 1]),
                    f64::from(normal[3 * i + 2]),
                ],
            );
            normal[3 * i] = n1[0] as f32;
            normal[3 * i + 1] = n1[1] as f32;
            normal[3 * i + 2] = n1[2] as f32;
        }
    }
    if input.scale != [1.0, 1.0, 1.0] {
        for i in 0..nvert {
            dvert[3 * i] *= input.scale[0];
            dvert[3 * i + 1] *= input.scale[1];
            dvert[3 * i + 2] *= input.scale[2];
        }
        for i in 0..(normal.len() / 3) {
            normal[3 * i] = (f64::from(normal[3 * i]) / input.scale[0]) as f32;
            normal[3 * i + 1] = (f64::from(normal[3 * i + 1]) / input.scale[1]) as f32;
            normal[3 * i + 2] = (f64::from(normal[3 * i + 2]) / input.scale[2]) as f32;
        }
    }
    for i in 0..(normal.len() / 3) {
        let len_sq = normal[3 * i] * normal[3 * i]
            + normal[3 * i + 1] * normal[3 * i + 1]
            + normal[3 * i + 2] * normal[3 * i + 2];
        if f64::from(len_sq) > MJ_MINVAL_F64 {
            let inv = 1.0 / len_sq.sqrt();
            normal[3 * i] *= inv;
            normal[3 * i + 1] *= inv;
            normal[3 * i + 2] *= inv;
        } else {
            normal[3 * i] = 0.0;
            normal[3 * i + 1] = 0.0;
            normal[3 * i + 2] = 1.0;
        }
    }

    // 9. Compute face centroid, CoM, volume/area, inertia, and principal axes.
    let mut facecen = [0.0_f64; 3];
    let mut total_area = 0.0_f64;
    for tri in face.as_chunks::<3>().0 {
        let v0 = tri[0] as usize;
        let v1 = tri[1] as usize;
        let v2 = tri[2] as usize;
        let (area, _, cen) = triangle_area_normal_center(
            [dvert[3 * v0], dvert[3 * v0 + 1], dvert[3 * v0 + 2]],
            [dvert[3 * v1], dvert[3 * v1 + 1], dvert[3 * v1 + 2]],
            [dvert[3 * v2], dvert[3 * v2 + 1], dvert[3 * v2 + 2]],
        );
        facecen[0] += area * cen[0];
        facecen[1] += area * cen[1];
        facecen[2] += area * cen[2];
        total_area += area;
    }
    if total_area < MJ_MINVAL_F64 {
        return Err(MeshError::CompileError(format!(
            "mesh '{}' surface area is too small",
            input.name
        )));
    }
    facecen[0] /= total_area;
    facecen[1] /= total_area;
    facecen[2] /= total_area;

    let inert_faces: &[i32] = if inertia == MeshInertia::Convex {
        let numvert = graph[0] as usize;
        let numface = graph[1] as usize;
        let fbase = 2 + 3 * numvert + 3 * numface;
        &graph[fbase..fbase + 3 * numface]
    } else {
        &face
    };

    let mut com = [0.0_f64; 3];
    let mut vol_or_area = 0.0_f64;
    for tri in inert_faces.as_chunks::<3>().0 {
        let v0 = tri[0] as usize;
        let v1 = tri[1] as usize;
        let v2 = tri[2] as usize;
        let (area, nrm, cen) = triangle_area_normal_center(
            [dvert[3 * v0], dvert[3 * v0 + 1], dvert[3 * v0 + 2]],
            [dvert[3 * v1], dvert[3 * v1 + 1], dvert[3 * v1 + 2]],
            [dvert[3 * v2], dvert[3 * v2 + 1], dvert[3 * v2 + 2]],
        );
        let contrib = if inertia == MeshInertia::Shell {
            area
        } else {
            let vec = [
                cen[0] - facecen[0],
                cen[1] - facecen[1],
                cen[2] - facecen[2],
            ];
            let v = dot3(vec, nrm) * area / 3.0;
            if inertia == MeshInertia::Legacy {
                v.abs()
            } else {
                v
            }
        };
        vol_or_area += contrib;
        com[0] += contrib * (cen[0] * 0.75 + facecen[0] * 0.25);
        com[1] += contrib * (cen[1] * 0.75 + facecen[1] * 0.25);
        com[2] += contrib * (cen[2] * 0.75 + facecen[2] * 0.25);
    }
    if vol_or_area < MJ_MINVAL_F64 {
        if vol_or_area < 0.0 {
            return Err(MeshError::CompileError(format!(
                "mesh '{}' volume is negative (misoriented triangles)",
                input.name
            )));
        }
        return Err(MeshError::CompileError(format!(
            "mesh '{}' volume/area is too small",
            input.name
        )));
    }
    com[0] /= vol_or_area;
    com[1] /= vol_or_area;
    com[2] /= vol_or_area;

    // Products of inertia about CoM (`ComputeInertia`).
    let k_pair: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
    let mut prod = [0.0_f64; 6];
    let mut total_vol = 0.0_f64;
    let c_div = if inertia == MeshInertia::Shell {
        12.0_f64
    } else {
        20.0_f64
    };
    for tri in inert_faces.as_chunks::<3>().0 {
        let v0 = tri[0] as usize;
        let v1 = tri[1] as usize;
        let v2 = tri[2] as usize;
        let d = [
            dvert[3 * v0] - com[0],
            dvert[3 * v0 + 1] - com[1],
            dvert[3 * v0 + 2] - com[2],
        ];
        let e = [
            dvert[3 * v1] - com[0],
            dvert[3 * v1 + 1] - com[1],
            dvert[3 * v1 + 2] - com[2],
        ];
        let f = [
            dvert[3 * v2] - com[0],
            dvert[3 * v2 + 1] - com[1],
            dvert[3 * v2 + 2] - com[2],
        ];
        let (area, nrm, cen) = triangle_area_normal_center(d, e, f);
        let mut vol = if inertia == MeshInertia::Shell {
            area
        } else {
            dot3(cen, nrm) * area / 3.0
        };
        if inertia == MeshInertia::Legacy {
            vol = vol.abs();
        }
        total_vol += vol;
        for j in 0..6 {
            let (a, b) = (k_pair[j][0], k_pair[j][1]);
            prod[j] += (vol / c_div)
                * (2.0 * (d[a] * d[b] + e[a] * e[b] + f[a] * f[b])
                    + d[a] * e[b]
                    + d[b] * e[a]
                    + d[a] * f[b]
                    + d[b] * f[a]
                    + e[a] * f[b]
                    + e[b] * f[a]);
        }
    }
    let inert = [
        prod[1] + prod[2],
        prod[0] + prod[2],
        prod[0] + prod[1],
        -prod[3],
        -prod[4],
        -prod[5],
    ];
    let full = [
        inert[0], inert[3], inert[4], inert[3], inert[1], inert[5], inert[4], inert[5], inert[2],
    ];
    let (eigval, _eigvec, mut quattmp) = eig3(full, 1e-7);

    if eigval[2] <= 0.0 {
        return Err(MeshError::CompileError(format!(
            "eigenvalue of mesh '{}' inertia must be positive",
            input.name
        )));
    }
    let atol = 1e-9_f64;
    let rtol = 1e-6_f64;
    if eigval[0] + eigval[1] < eigval[2] * (1.0 - rtol) - atol
        || eigval[0] + eigval[2] < eigval[1] * (1.0 - rtol) - atol
        || eigval[1] + eigval[2] < eigval[0] * (1.0 - rtol) - atol
    {
        return Err(MeshError::CompileError(format!(
            "eigenvalues of mesh '{}' inertia violate triangle inequality",
            input.name
        )));
    }

    let boxsz = [
        0.5 * ((6.0 * (eigval[1] + eigval[2] - eigval[0]) / total_vol).max(0.0)).sqrt(),
        0.5 * ((6.0 * (eigval[0] + eigval[2] - eigval[1]) / total_vol).max(0.0)).sqrt(),
        0.5 * ((6.0 * (eigval[0] + eigval[1] - eigval[2]) / total_vol).max(0.0)).sqrt(),
    ];

    if !input.needreorient {
        com = [0.0, 0.0, 0.0];
        quattmp = [1.0, 0.0, 0.0, 0.0];
    }

    // 10. Translate to CoM and rotate by `quat^-1`, computing `aamm`.
    let neg_q = [quattmp[0], -quattmp[1], -quattmp[2], -quattmp[3]];
    let rot_mat = quat2mat(neg_q);
    let mut aamm = [
        1e10_f64, 1e10_f64, 1e10_f64, -1e10_f64, -1e10_f64, -1e10_f64,
    ];
    for i in 0..nvert {
        let shifted = [
            dvert[3 * i] - com[0],
            dvert[3 * i + 1] - com[1],
            dvert[3 * i + 2] - com[2],
        ];
        let rotated = mul_mat_vec3(rot_mat, shifted);
        dvert[3 * i..3 * i + 3].copy_from_slice(&rotated);
        aamm[0] = aamm[0].min(rotated[0]);
        aamm[1] = aamm[1].min(rotated[1]);
        aamm[2] = aamm[2].min(rotated[2]);
        aamm[3] = aamm[3].max(rotated[0]);
        aamm[4] = aamm[4].max(rotated[1]);
        aamm[5] = aamm[5].max(rotated[2]);
    }
    for i in 0..(normal.len() / 3) {
        let r = mul_mat_vec3(
            rot_mat,
            [
                f64::from(normal[3 * i]),
                f64::from(normal[3 * i + 1]),
                f64::from(normal[3 * i + 2]),
            ],
        );
        normal[3 * i] = r[0] as f32;
        normal[3 * i + 1] = r[1] as f32;
        normal[3 * i + 2] = r[2] as f32;
    }

    // 11. Face circumcenters with `D-MESH-SPLIT` finite centroid fallback for zero-area faces.
    let mut centers = vec![0.0_f64; 3 * nface];
    for i in 0..nface {
        let i0 = face[3 * i] as usize;
        let i1 = face[3 * i + 1] as usize;
        let i2 = face[3 * i + 2] as usize;
        let v0 = [dvert[3 * i0], dvert[3 * i0 + 1], dvert[3 * i0 + 2]];
        let v1 = [dvert[3 * i1], dvert[3 * i1 + 1], dvert[3 * i1 + 2]];
        let v2 = [dvert[3 * i2], dvert[3 * i2 + 1], dvert[3 * i2 + 2]];
        let a = [v0[0] - v2[0], v0[1] - v2[1], v0[2] - v2[2]];
        let b = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]];
        let nrm = cross3(a, b);
        let area_sq = dot3(nrm, nrm);
        if area_sq <= MJ_MINVAL_F64 * MJ_MINVAL_F64 {
            // `D-MESH-SPLIT`: avoid 0/0 NaN circumcenter on degenerate triangles.
            centers[3 * i] = (v0[0] + v1[0] + v2[0]) / 3.0;
            centers[3 * i + 1] = (v0[1] + v1[1] + v2[1]) / 3.0;
            centers[3 * i + 2] = (v0[2] + v1[2] + v2[2]) / 3.0;
        } else {
            let na2 = dot3(a, a);
            let nb2 = dot3(b, b);
            let vec = [
                na2 * b[0] - nb2 * a[0],
                na2 * b[1] - nb2 * a[1],
                na2 * b[2] - nb2 * a[2],
            ];
            let res = cross3(vec, nrm);
            let denom = 2.0 * area_sq;
            centers[3 * i] = res[0] / denom + v2[0];
            centers[3 * i + 1] = res[1] / denom + v2[1];
            centers[3 * i + 2] = res[2] / denom + v2[2];
        }
    }

    // 12. Polygon normals, BVH, optional SDF octree, and SIMD hull blocks.
    let polygon_normals = make_polygon_normals(&dvert, &polygons);
    let bvh = MeshBvh::build_for_mesh(&dvert, &face, &centers);
    let octree = if input.needsdf {
        MeshOctree::build_for_mesh(
            &dvert,
            &face,
            aamm,
            &bvh,
            input.octree_max_depth,
            input.octree_smoothing,
        )
    } else {
        MeshOctree::default()
    };

    let vert_f32: Vec<f32> = dvert.iter().map(|&v| v as f32).collect();
    let (extrema, hull_blocks) = build_extrema_and_hull_blocks(&vert_f32, &graph);

    Ok(CompiledMesh {
        pos: [
            f64_to_real(com[0]),
            f64_to_real(com[1]),
            f64_to_real(com[2]),
        ],
        quat: [
            f64_to_real(quattmp[0]),
            f64_to_real(quattmp[1]),
            f64_to_real(quattmp[2]),
            f64_to_real(quattmp[3]),
        ],
        boxsz,
        volume: total_vol,
        aamm,
        vert: vert_f32,
        normal,
        texcoord,
        face,
        facenormal,
        facetexcoord,
        graph,
        extrema,
        hull_blocks,
        polygons,
        polygon_normals,
        polygon_map,
        bvh,
        octree,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_builtin_sphere_and_octree_produces_exact_volume_and_sdf() {
        let raw = make_builtin_mesh(MeshBuiltin::Sphere, &[2.0]).expect("sphere subdiv=2");
        let input = MeshCompileInput {
            name: "ico_sphere".to_owned(),
            raw,
            inertia: MeshInertia::Exact,
            needhull: true,
            needsdf: true,
            octree_max_depth: 3,
            ..MeshCompileInput::default()
        };
        let compiled = compile_mesh(&input).expect("compile sphere");
        // Unit icosahedron subdivided twice has 162 verts, 320 faces, volume near 4*pi/3 ~ 4.189.
        assert_eq!(compiled.vert.len(), 162 * 3);
        assert_eq!(compiled.face.len(), 320 * 3);
        assert!((compiled.volume - 4.0 * core::f64::consts::PI / 3.0).abs() < 0.15);
        assert_ne!(compiled.graph, [] as [i32; 0]);
        assert_eq!(compiled.hull_blocks.nhullvert, 162);
        assert!(compiled.hull_blocks.nhullblk > 0);
        assert!(compiled.bvh.nbvh >= 320);
        assert!(compiled.octree.noct > 1);
    }

    #[test]
    fn zero_area_triangle_and_bad_builtin_params_are_handled_safely() {
        // `D-MESH-SPLIT`: tetrahedron + extra zero-area degenerate face must not produce NaN.
        let raw = RawMeshData {
            vert: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            face: vec![
                0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3, 0, 0, 1, // zero-area face
            ],
            ..RawMeshData::default()
        };
        let compiled = compile_mesh(&MeshCompileInput {
            name: "degen_tri".to_owned(),
            raw,
            ..MeshCompileInput::default()
        })
        .expect("zero-area triangle handled safely");
        assert!(compiled.bvh.aabb.iter().all(|v| v.is_finite()));

        // `D-CODE-BUILT`: maxhullvert in 0..4 rejected.
        assert_eq!(
            compile_mesh(&MeshCompileInput {
                maxhullvert: Some(2),
                ..MeshCompileInput::default()
            }),
            Err(MeshError::InvalidMaxHullVert(2))
        );

        // `D-MESH-BUILTIN-UNCHECKED`: NaN / huge overflow parameters rejected cleanly.
        assert!(make_builtin_mesh(MeshBuiltin::Supersphere, &[f64::NAN, 1.0, 1.0]).is_err());
        assert!(make_builtin_mesh(MeshBuiltin::Supertorus, &[1e9, 0.5, 1.0, 1.0]).is_err());
        assert!(make_builtin_mesh(MeshBuiltin::Cone, &[f64::INFINITY, 0.5]).is_err());
    }
}

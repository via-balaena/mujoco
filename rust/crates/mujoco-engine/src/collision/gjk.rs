// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Gilbert-Johnson-Keerthi (GJK) signed distance subalgorithm, Expanding Polytope Algorithm (EPA)
//! penetration recovery, and Sutherland-Hodgman polygon-clipping multi-contact generation
//! (`src/engine/engine_collision_gjk.h` and `src/engine/engine_collision_gjk.c` port).

#![allow(
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use std::cell::RefCell;

use mujoco_types::{
    GeomType, InvalidEnumDiscriminant, MJ_MAXCONPAIR, MJ_MINVAL, Real, i32_to_real,
};

use crate::math::{add_scl3, add3, dot3, mul_mat_vec3, norm3, normalize3, scl3, sub3};
use crate::scratch::reuse_zero;
use crate::spatial::cross;

use super::convex::{CcdObj, SupportKind};

/// Maximum finite floating-point distance limit (`mjMAX_LIMIT`).
#[cfg(not(feature = "single-precision"))]
pub const MJ_MAX_LIMIT: Real = f64::MAX;

/// Maximum finite floating-point distance limit (`mjMAX_LIMIT`).
#[cfg(feature = "single-precision")]
pub const MJ_MAX_LIMIT: Real = f32::MAX;

/// Cosine threshold for normal alignment of two faces (~5.1 deg, `mjFACE_TOL`).
pub const MJ_FACE_TOL: Real = 0.996;

/// Sine threshold for edge-face alignment (~5.1 deg, `mjEDGE_TOL`).
pub const MJ_EDGE_TOL: Real = 0.0888;

const MJ_MINVAL2: Real = MJ_MINVAL * MJ_MINVAL;

/// Cap EPA iterations to stay within 10-bit vertex index packing (`0x3FF`, `mjEPA_MAXITER`).
const MJ_EPA_MAXITER: usize = 1000;

#[cfg(feature = "single-precision")]
const MJ_MINDIST2: Real = 1e-17;
#[cfg(feature = "single-precision")]
const MJ_MINDIST3: Real = 1e-17;
#[cfg(feature = "single-precision")]
const MJ_MINDIST4: Real = 1e-17;
#[cfg(feature = "single-precision")]
const MJ_MINEPATOL: Real = 1e-7;

#[cfg(not(feature = "single-precision"))]
const MJ_MINDIST2: Real = MJ_MINVAL2;
#[cfg(not(feature = "single-precision"))]
const MJ_MINDIST3: Real = MJ_MINVAL2;
#[cfg(not(feature = "single-precision"))]
const MJ_MINDIST4: Real = MJ_MINVAL2;
#[cfg(not(feature = "single-precision"))]
const MJ_MINEPATOL: Real = MJ_MINVAL;

const MJ_MINEPATOL2: Real = MJ_MINEPATOL * MJ_MINEPATOL;

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
const fn to_i32(i: usize) -> i32 {
    i as i32
}

#[inline]
#[allow(clippy::cast_lossless, clippy::unnecessary_cast)]
const fn f32_to_real(x: f32) -> Real {
    x as Real
}

#[inline]
const fn align8(size: usize) -> usize {
    (size + 7) & !7
}

#[inline]
const fn get_supp3(buf: &[Real; 12], slot: usize) -> [Real; 3] {
    [buf[3 * slot], buf[3 * slot + 1], buf[3 * slot + 2]]
}

#[inline]
fn set_supp3(buf: &mut [Real; 12], slot: usize, val: &[Real; 3]) {
    buf[3 * slot] = val[0];
    buf[3 * slot + 1] = val[1];
    buf[3 * slot + 2] = val[2];
}

#[inline]
fn det3(v1: &[Real; 3], v2: &[Real; 3], v3: &[Real; 3]) -> Real {
    v1[0] * (v2[1] * v3[2] - v2[2] * v3[1])
        + v1[1] * (v2[2] * v3[0] - v2[0] * v3[2])
        + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0])
}

/// Status code returned by an Expanding Polytope Algorithm run (`mjEPAStatus`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EpaStatus {
    /// No penetrating contact recovered (`mjEPA_NOCONTACT = -1`).
    #[default]
    NoContact = -1,
    /// Penetration depth and witness points recovered (`mjEPA_SUCCESS = 0`).
    Success = 0,
    /// `polytope2` produced invalid faces (`mjEPA_P2_INVALID_FACES = 1`).
    P2InvalidFaces = 1,
    /// `polytope2` hexahedron was non-convex (`mjEPA_P2_NONCONVEX = 2`).
    P2NonConvex = 2,
    /// Origin lay on a `polytope2` face (`mjEPA_P2_ORIGIN_ON_FACE = 3`).
    P2OriginOnFace = 3,
    /// Degenerate 2-simplex normal in `polytope3` (`mjEPA_P3_BAD_NORMAL = 4`).
    P3BadNormal = 4,
    /// Positive normal support `v4` intersected 2-simplex (`mjEPA_P3_INVALID_V4 = 5`).
    P3InvalidV4 = 5,
    /// Negative normal support `v5` intersected 2-simplex (`mjEPA_P3_INVALID_V5 = 6`).
    P3InvalidV5 = 6,
    /// Origin lay outside `polytope3` (`mjEPA_P3_MISSING_ORIGIN = 7`).
    P3MissingOrigin = 7,
    /// Origin lay on a `polytope3` face (`mjEPA_P3_ORIGIN_ON_FACE = 8`).
    P3OriginOnFace = 8,
    /// Origin lay outside `polytope4` tetrahedron (`mjEPA_P4_MISSING_ORIGIN = 9`).
    P4MissingOrigin = 9,
}

impl From<EpaStatus> for i32 {
    #[inline]
    fn from(value: EpaStatus) -> Self {
        value as Self
    }
}

impl TryFrom<i32> for EpaStatus {
    type Error = InvalidEnumDiscriminant;

    #[inline]
    fn try_from(value: i32) -> Result<Self, InvalidEnumDiscriminant> {
        match value {
            -1 => Ok(Self::NoContact),
            0 => Ok(Self::Success),
            1 => Ok(Self::P2InvalidFaces),
            2 => Ok(Self::P2NonConvex),
            3 => Ok(Self::P2OriginOnFace),
            4 => Ok(Self::P3BadNormal),
            5 => Ok(Self::P3InvalidV4),
            6 => Ok(Self::P3InvalidV5),
            7 => Ok(Self::P3MissingOrigin),
            8 => Ok(Self::P3OriginOnFace),
            9 => Ok(Self::P4MissingOrigin),
            _ => Err(InvalidEnumDiscriminant {
                enum_name: "EpaStatus",
                value,
            }),
        }
    }
}

/// Configuration parameters for general convex collision detection (`mjCCDConfig`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CcdConfig {
    /// Maximum number of iterations for GJK and EPA.
    pub max_iterations: usize,
    /// Convergence tolerance used by GJK and EPA.
    pub tolerance: Real,
    /// Maximum number of contact points to recover (`0` for distance-only queries).
    pub max_contacts: usize,
    /// Maximum separation distance to recover (`0` for penetration-only queries).
    pub dist_cutoff: Real,
    /// Maximum number of vertices in a mesh polygon.
    pub npolygonmax: usize,
    /// Maximum number of edges adjacent to a mesh vertex.
    pub nmeshdegmax: usize,
}

/// Witness points, signed distances, normal, and iteration diagnostics produced by GJK/EPA
/// (`mjCCDStatus`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcdStatus {
    /// True if geoms were verified to be separated.
    pub separated: bool,
    /// Signed distances between witness point pairs (negative indicates penetration).
    pub dist: [Real; MJ_MAXCONPAIR],
    /// Witness points on object 1 in world coordinates.
    pub x1: [[Real; 3]; MJ_MAXCONPAIR],
    /// Witness points on object 2 in world coordinates.
    pub x2: [[Real; 3]; MJ_MAXCONPAIR],
    /// Contact normal pointing from object 1 to object 2.
    pub normal: [Real; 3],
    /// Number of valid witness point pairs (`0..=MJ_MAXCONPAIR`).
    pub nx: usize,
    /// Maximum GJK/EPA iteration count used.
    pub max_iterations: usize,
    /// Convergence tolerance used.
    pub tolerance: Real,
    /// Clamped maximum contact count (`<= MJ_MAXCONPAIR`).
    pub max_contacts: usize,
    /// Separation cutoff distance used.
    pub dist_cutoff: Real,
    /// Number of iterations executed by GJK.
    pub gjk_iterations: usize,
    /// Number of iterations executed by EPA (`0` if EPA did not run).
    pub epa_iterations: usize,
    /// Diagnostic status of the EPA run.
    pub epa_status: EpaStatus,
}

impl Default for CcdStatus {
    fn default() -> Self {
        Self {
            separated: false,
            dist: [0.0; MJ_MAXCONPAIR],
            x1: [[0.0; 3]; MJ_MAXCONPAIR],
            x2: [[0.0; 3]; MJ_MAXCONPAIR],
            normal: [0.0; 3],
            nx: 0,
            max_iterations: 0,
            tolerance: 0.0,
            max_contacts: 0,
            dist_cutoff: 0.0,
            gjk_iterations: 0,
            epa_iterations: 0,
            epa_status: EpaStatus::NoContact,
        }
    }
}

// ------------------------------------ Internal EPA Structures ------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Vertex {
    vert: [Real; 3],
    vert1: [Real; 3],
    vert2: [Real; 3],
    index1: i32,
    index2: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Face {
    verts: i32,
    adj: [i32; 3],
    v: [Real; 3],
    dist2: Real,
    index: i32,
}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn epa_vert_expand(packed: i32) -> [usize; 3] {
    [
        (packed & 0x3FF) as usize,
        ((packed >> 10) & 0x3FF) as usize,
        ((packed >> 20) & 0x3FF) as usize,
    ]
}

#[inline]
const fn epa_vert_pack(v1: usize, v2: usize, v3: usize) -> i32 {
    to_i32(v1 + (v2 << 10) + (v3 << 20))
}

struct Polytope {
    verts: Vec<Vertex>,
    nverts: usize,
    faces: Vec<Face>,
    nfaces: usize,
    maxfaces: usize,
    center: [Real; 3],
    map: Vec<usize>,
    nmap: usize,
    horizon_indices: Vec<i32>,
    horizon_edges: Vec<i32>,
    horizon_nedges: usize,
    horizon_maxedges: usize,
    horizon_w: [Real; 3],
}

impl Polytope {
    const fn empty() -> Self {
        Self {
            verts: Vec::new(),
            nverts: 0,
            faces: Vec::new(),
            nfaces: 0,
            maxfaces: 0,
            center: [0.0; 3],
            map: Vec::new(),
            nmap: 0,
            horizon_indices: Vec::new(),
            horizon_edges: Vec::new(),
            horizon_nedges: 0,
            horizon_maxedges: 0,
            horizon_w: [0.0; 3],
        }
    }

    fn reset(&mut self, iterations: usize) {
        let maxfaces = 6 * iterations;
        let maxedges = 24 + iterations.saturating_sub(35);
        // Reserve at least 12 faces and 6 vertices so initial polytope2/3/4 construction is safe
        // even when `iterations == 0`, while preserving exact `maxfaces` / `maxedges` thresholds.
        let vert_cap = (5 + iterations).max(6) + 1;
        let face_cap = maxfaces.max(12);
        reuse_zero(&mut self.verts, vert_cap);
        self.nverts = 0;
        reuse_zero(&mut self.faces, face_cap);
        self.nfaces = 0;
        self.maxfaces = maxfaces;
        self.center = [0.0; 3];
        reuse_zero(&mut self.map, face_cap);
        self.nmap = 0;
        reuse_zero(&mut self.horizon_indices, maxedges);
        reuse_zero(&mut self.horizon_edges, maxedges);
        self.horizon_nedges = 0;
        self.horizon_maxedges = maxedges;
        self.horizon_w = [0.0; 3];
    }

    #[inline]
    fn alloc_vertex_slot(&mut self) -> usize {
        let n = self.nverts;
        self.nverts += 1;
        if n >= self.verts.len() {
            self.verts.push(Vertex::default());
        }
        n
    }

    #[inline]
    fn alloc_face_slot(&mut self) -> usize {
        let n = self.nfaces;
        self.nfaces += 1;
        if n >= self.faces.len() {
            self.faces.push(Face::default());
        }
        if n >= self.map.len() {
            self.map.push(0);
        }
        n
    }
}

/// Reusable thread-local scratch buffers for EPA polytope expansion and `MultiCCD` polygon clipping.
struct GjkScratch {
    polytope: Polytope,
    idx1: Vec<i32>,
    idx2: Vec<i32>,
    n1: Vec<[Real; 3]>,
    n2: Vec<[Real; 3]>,
    edge: Vec<[Real; 3]>,
    endverts: Vec<[Real; 3]>,
    face1: Vec<[Real; 3]>,
    face2: Vec<[Real; 3]>,
    polygon: Vec<[Real; 3]>,
    clipped: Vec<[Real; 3]>,
    pn: Vec<[Real; 3]>,
}

impl GjkScratch {
    const fn empty() -> Self {
        Self {
            polytope: Polytope::empty(),
            idx1: Vec::new(),
            idx2: Vec::new(),
            n1: Vec::new(),
            n2: Vec::new(),
            edge: Vec::new(),
            endverts: Vec::new(),
            face1: Vec::new(),
            face2: Vec::new(),
            polygon: Vec::new(),
            clipped: Vec::new(),
            pn: Vec::new(),
        }
    }
}

thread_local! {
    static GJK_SCRATCH: RefCell<GjkScratch> = const { RefCell::new(GjkScratch::empty()) };
}

#[inline]
fn with_gjk_scratch<R>(f: impl FnOnce(&mut GjkScratch) -> R) -> R {
    GJK_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = GjkScratch::empty();
            f(&mut fallback)
        }
    })
}

// ---------------------------------------------- GJK ----------------------------------------------

/// True when `obj` is a discrete polytope (or shrunk point/line) with zero margin (`discreteGeom`).
#[inline]
fn discrete_geom(obj: &CcdObj<'_>) -> bool {
    if obj.margin != 0.0 {
        return false;
    }
    if matches!(obj.support_kind, SupportKind::Point | SupportKind::Line) {
        return true;
    }
    obj.geom_type == (GeomType::Mesh as i32)
        || obj.geom_type == (GeomType::Box as i32)
        || obj.geom_type == (GeomType::Hfield as i32)
}

/// True when `obj` is a geom or site carrying a shape margin (`hasShapeMargin`).
#[inline]
const fn has_shape_margin(obj: &CcdObj<'_>) -> bool {
    obj.geom >= 0 || obj.site >= 0
}

#[inline]
fn minkowski_support(
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    dir: &[Real; 3],
    dir_neg: &[Real; 3],
) -> ([Real; 3], [Real; 3], [Real; 3], i32, i32) {
    let mut vert1 = obj1.support(dir);
    if obj1.margin > 0.0 && has_shape_margin(obj1) {
        let margin = obj1.margin / 2.0;
        vert1[0] += dir[0] * margin;
        vert1[1] += dir[1] * margin;
        vert1[2] += dir[2] * margin;
    }

    let mut vert2 = obj2.support(dir_neg);
    if obj2.margin > 0.0 && has_shape_margin(obj2) {
        let margin = obj2.margin / 2.0;
        vert2[0] += dir_neg[0] * margin;
        vert2[1] += dir_neg[1] * margin;
        vert2[2] += dir_neg[2] * margin;
    }

    let vert = sub3(&vert1, &vert2);
    (vert, vert1, vert2, obj1.vertindex, obj2.vertindex)
}

#[inline]
fn gjk_support(
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    x_k: &[Real; 3],
    x_norm: Real,
) -> ([Real; 3], [Real; 3], [Real; 3], i32, i32) {
    let dir_neg = scl3(x_k, 1.0 / x_norm);
    let dir = scl3(&dir_neg, -1.0);
    minkowski_support(obj1, obj2, &dir, &dir_neg)
}

fn epa_support(
    pt: &mut Polytope,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    d: &[Real; 3],
    dnorm: Real,
) -> usize {
    let mut dir: [Real; 3] = [1.0, 0.0, 0.0];
    let mut dir_neg: [Real; 3] = [-1.0, 0.0, 0.0];
    if dnorm > MJ_MINVAL {
        dir = [d[0] / dnorm, d[1] / dnorm, d[2] / dnorm];
        dir_neg = scl3(&dir, -1.0);
    }

    let (vert, vert1, vert2, index1, index2) = minkowski_support(obj1, obj2, &dir, &dir_neg);
    let slot = pt.alloc_vertex_slot();
    pt.verts[slot] = Vertex {
        vert,
        vert1,
        vert2,
        index1,
        index2,
    };
    slot
}

#[inline]
fn lincomb(
    coef: &[Real],
    n: usize,
    v1: &[Real; 3],
    v2: &[Real; 3],
    v3: &[Real; 3],
    v4: &[Real; 3],
) -> [Real; 3] {
    match n {
        1 => [coef[0] * v1[0], coef[0] * v1[1], coef[0] * v1[2]],
        2 => [
            coef[0] * v1[0] + coef[1] * v2[0],
            coef[0] * v1[1] + coef[1] * v2[1],
            coef[0] * v1[2] + coef[1] * v2[2],
        ],
        3 => [
            coef[0] * v1[0] + coef[1] * v2[0] + coef[2] * v3[0],
            coef[0] * v1[1] + coef[1] * v2[1] + coef[2] * v3[1],
            coef[0] * v1[2] + coef[1] * v2[2] + coef[2] * v3[2],
        ],
        4 => [
            coef[0] * v1[0] + coef[1] * v2[0] + coef[2] * v3[0] + coef[3] * v4[0],
            coef[0] * v1[1] + coef[1] * v2[1] + coef[2] * v3[1] + coef[3] * v4[1],
            coef[0] * v1[2] + coef[1] * v2[2] + coef[2] * v3[2] + coef[3] * v4[2],
        ],
        _ => [0.0; 3],
    }
}

/// Project origin onto the plane defined by `(v1, v2, v3)`, returning `false` on success or `true`
/// if degenerate (`projectOriginPlane`).
fn project_origin_plane(
    res: &mut [Real; 3],
    v1: &[Real; 3],
    v2: &[Real; 3],
    v3: &[Real; 3],
) -> bool {
    let diff21 = sub3(v2, v1);
    let diff31 = sub3(v3, v1);
    let diff32 = sub3(v3, v2);

    let d1 = dot3(v1, v1);
    let d2 = dot3(v2, v2);
    let d3 = dot3(v3, v3);
    let vmin = if d1 <= d2 && d1 <= d3 {
        v1
    } else if d2 <= d3 {
        v2
    } else {
        v3
    };

    let mut n = cross(&diff32, &diff21);
    let mut nv = dot3(&n, vmin);
    let mut nn = dot3(&n, &n);
    if nn == 0.0 {
        return true;
    }
    if nv != 0.0 && nn > MJ_MINVAL {
        *res = scl3(&n, nv / nn);
        return false;
    }

    n = cross(&diff21, &diff31);
    nv = dot3(&n, vmin);
    nn = dot3(&n, &n);
    if nn == 0.0 {
        return true;
    }
    if nv != 0.0 && nn > MJ_MINVAL {
        *res = scl3(&n, nv / nn);
        return false;
    }

    n = cross(&diff31, &diff32);
    nv = dot3(&n, vmin);
    nn = dot3(&n, &n);
    if nn == 0.0 {
        return true;
    }
    *res = scl3(&n, nv / nn);
    false
}

/// Project origin onto the line defined by `(v1, v2)`, returning `false` on success or `true` if
/// degenerate (`projectOriginLine`).
#[inline]
fn project_origin_line(res: &mut [Real; 3], v1: &[Real; 3], v2: &[Real; 3]) -> bool {
    let diff = sub3(v2, v1);
    let dd = dot3(&diff, &diff);
    if dd < MJ_MINVAL2 {
        return true;
    }
    let vmin = if dot3(v1, v1) <= dot3(v2, v2) { v1 } else { v2 };
    let temp = scl3(&cross(vmin, &diff), 1.0 / dd);
    *res = cross(&diff, &temp);
    false
}

#[inline]
fn same_sign2(a: Real, b: Real) -> i32 {
    if a > 0.0 && b > 0.0 {
        1
    } else if a < 0.0 && b < 0.0 {
        -1
    } else {
        0
    }
}

#[inline]
fn s1d(lambda: &mut [Real; 2], p_out: &mut [Real; 3], s1: &[Real; 3], s2: &[Real; 3]) -> usize {
    let mut p_o: [Real; 3] = [0.0; 3];
    if project_origin_line(&mut p_o, s1, s2) {
        lambda[0] = 0.0;
        lambda[1] = 1.0;
        return 0;
    }

    let mut mu = s1[0] - s2[0];
    let mut mu_max = mu;
    let mut index = 0_usize;

    mu = s1[1] - s2[1];
    if mu.abs() >= mu_max.abs() {
        mu_max = mu;
        index = 1;
    }

    mu = s1[2] - s2[2];
    if mu.abs() >= mu_max.abs() {
        mu_max = mu;
        index = 2;
    }

    let c1 = p_o[index] - s2[index];
    let c2 = s1[index] - p_o[index];

    let comp1 = same_sign2(mu_max, c1);
    let comp2 = same_sign2(mu_max, c2);
    if comp1 != 0 && comp2 != 0 {
        lambda[0] = c1 / mu_max;
        lambda[1] = c2 / mu_max;
        *p_out = p_o;
        return 2;
    }
    if comp1 == 0 {
        lambda[0] = 0.0;
        lambda[1] = 1.0;
    } else {
        lambda[0] = 1.0;
        lambda[1] = 0.0;
    }
    0
}

fn s2d(
    lambda: &mut [Real; 3],
    p_out: &mut [Real; 3],
    s1: &[Real; 3],
    s2: &[Real; 3],
    s3: &[Real; 3],
) -> usize {
    let mut comp1 = 0;
    let mut comp2 = 0;
    let mut comp3 = 0;

    let mut p_o: [Real; 3] = [0.0; 3];
    let proj_err = project_origin_plane(&mut p_o, s1, s2, s3);

    if !proj_err {
        let d21 = [s2[0] - s1[0], s2[1] - s1[1], s2[2] - s1[2]];
        let d31 = [s3[0] - s1[0], s3[1] - s1[1], s3[2] - s1[2]];
        let m_14 = d21[1] * d31[2] - d21[2] * d31[1];
        let m_24 = d21[0] * d31[2] - d21[2] * d31[0];
        let m_34 = d21[0] * d31[1] - d21[1] * d31[0];

        let mu1 = m_14.abs();
        let mu2 = m_24.abs();
        let mu3 = m_34.abs();
        let (m_max, s1_2d, s2_2d, s3_2d, p_o_2d) = if mu1 >= mu2 && mu1 >= mu3 {
            (
                m_14,
                [s1[1], s1[2]],
                [s2[1], s2[2]],
                [s3[1], s3[2]],
                [p_o[1], p_o[2]],
            )
        } else if mu2 >= mu3 {
            (
                m_24,
                [s1[0], s1[2]],
                [s2[0], s2[2]],
                [s3[0], s3[2]],
                [p_o[0], p_o[2]],
            )
        } else {
            (
                m_34,
                [s1[0], s1[1]],
                [s2[0], s2[1]],
                [s3[0], s3[1]],
                [p_o[0], p_o[1]],
            )
        };

        let d1 = [s1_2d[0] - p_o_2d[0], s1_2d[1] - p_o_2d[1]];
        let d2 = [s2_2d[0] - p_o_2d[0], s2_2d[1] - p_o_2d[1]];
        let d3 = [s3_2d[0] - p_o_2d[0], s3_2d[1] - p_o_2d[1]];

        let c31 = d2[0] * d3[1] - d3[0] * d2[1];
        let c32 = d3[0] * d1[1] - d1[0] * d3[1];
        let c33 = d1[0] * d2[1] - d2[0] * d1[1];

        comp1 = same_sign2(m_max, c31);
        comp2 = same_sign2(m_max, c32);
        comp3 = same_sign2(m_max, c33);

        if comp1 != 0 && comp2 != 0 && comp3 != 0 {
            let m_det = c31 + c32 + c33;
            lambda[0] = c31 / m_det;
            lambda[1] = c32 / m_det;
            lambda[2] = c33 / m_det;
            *p_out = p_o;
            return 3;
        }
    }

    let zero: [Real; 3] = [0.0; 3];
    let mut dmin = MJ_MAX_LIMIT;
    let mut best_dim = 0_usize;
    let mut best_p: [Real; 3] = [0.0; 3];

    if comp1 == 0 {
        let mut lambda_1d: [Real; 2] = [0.0; 2];
        let mut p_1d: [Real; 3] = [0.0; 3];
        let p_dim = s1d(&mut lambda_1d, &mut p_1d, s2, s3);
        let x = lincomb(&lambda_1d, 2, s2, s3, &zero, &zero);
        let d = dot3(&x, &x);
        lambda[0] = 0.0;
        lambda[1] = lambda_1d[0];
        lambda[2] = lambda_1d[1];
        dmin = d;
        best_dim = p_dim;
        if p_dim != 0 {
            best_p = p_1d;
        }
    }

    if comp2 == 0 {
        let mut lambda_1d: [Real; 2] = [0.0; 2];
        let mut p_1d: [Real; 3] = [0.0; 3];
        let p_dim = s1d(&mut lambda_1d, &mut p_1d, s1, s3);
        let x = lincomb(&lambda_1d, 2, s1, s3, &zero, &zero);
        let d = dot3(&x, &x);
        if d < dmin {
            lambda[0] = lambda_1d[0];
            lambda[1] = 0.0;
            lambda[2] = lambda_1d[1];
            dmin = d;
            best_dim = p_dim;
            if p_dim != 0 {
                best_p = p_1d;
            }
        }
    }

    if comp3 == 0 {
        let mut lambda_1d: [Real; 2] = [0.0; 2];
        let mut p_1d: [Real; 3] = [0.0; 3];
        let p_dim = s1d(&mut lambda_1d, &mut p_1d, s1, s2);
        let x = lincomb(&lambda_1d, 2, s1, s2, &zero, &zero);
        let d = dot3(&x, &x);
        if d < dmin {
            lambda[0] = lambda_1d[0];
            lambda[1] = lambda_1d[1];
            lambda[2] = 0.0;
            best_dim = p_dim;
            if p_dim != 0 {
                best_p = p_1d;
            }
        }
    }

    if best_dim != 0 {
        *p_out = best_p;
    }
    best_dim
}

fn s3d(
    lambda: &mut [Real; 4],
    p_out: &mut [Real; 3],
    s1: &[Real; 3],
    s2: &[Real; 3],
    s3: &[Real; 3],
    s4: &[Real; 3],
) -> usize {
    let c41 = -det3(s2, s3, s4);
    let c42 = det3(s1, s3, s4);
    let c43 = -det3(s1, s2, s4);
    let c44 = det3(s1, s2, s3);

    let m_det = c41 + c42 + c43 + c44;

    let comp1 = same_sign2(m_det, c41);
    let comp2 = same_sign2(m_det, c42);
    let comp3 = same_sign2(m_det, c43);
    let comp4 = same_sign2(m_det, c44);

    if comp1 != 0 && comp2 != 0 && comp3 != 0 && comp4 != 0 {
        lambda[0] = c41 / m_det;
        lambda[1] = c42 / m_det;
        lambda[2] = c43 / m_det;
        lambda[3] = c44 / m_det;
        return 0;
    }

    let zero: [Real; 3] = [0.0; 3];
    let mut dmin = MJ_MAX_LIMIT;
    let mut best_dim = 0_usize;
    let mut best_p: [Real; 3] = [0.0; 3];

    if comp1 == 0 {
        let mut lambda_2d: [Real; 3] = [0.0; 3];
        let mut p_2d: [Real; 3] = [0.0; 3];
        let p_dim = s2d(&mut lambda_2d, &mut p_2d, s2, s3, s4);
        let x = lincomb(&lambda_2d, 3, s2, s3, s4, &zero);
        let d = dot3(&x, &x);
        lambda[0] = 0.0;
        lambda[1] = lambda_2d[0];
        lambda[2] = lambda_2d[1];
        lambda[3] = lambda_2d[2];
        dmin = d;
        best_dim = p_dim;
        if p_dim != 0 {
            best_p = p_2d;
        }
    }

    if comp2 == 0 {
        let mut lambda_2d: [Real; 3] = [0.0; 3];
        let mut p_2d: [Real; 3] = [0.0; 3];
        let p_dim = s2d(&mut lambda_2d, &mut p_2d, s1, s3, s4);
        let x = lincomb(&lambda_2d, 3, s1, s3, s4, &zero);
        let d = dot3(&x, &x);
        if d < dmin {
            lambda[0] = lambda_2d[0];
            lambda[1] = 0.0;
            lambda[2] = lambda_2d[1];
            lambda[3] = lambda_2d[2];
            dmin = d;
            best_dim = p_dim;
            if p_dim != 0 {
                best_p = p_2d;
            }
        }
    }

    if comp3 == 0 {
        let mut lambda_2d: [Real; 3] = [0.0; 3];
        let mut p_2d: [Real; 3] = [0.0; 3];
        let p_dim = s2d(&mut lambda_2d, &mut p_2d, s1, s2, s4);
        let x = lincomb(&lambda_2d, 3, s1, s2, s4, &zero);
        let d = dot3(&x, &x);
        if d < dmin {
            lambda[0] = lambda_2d[0];
            lambda[1] = lambda_2d[1];
            lambda[2] = 0.0;
            lambda[3] = lambda_2d[2];
            dmin = d;
            best_dim = p_dim;
            if p_dim != 0 {
                best_p = p_2d;
            }
        }
    }

    if comp4 == 0 {
        let mut lambda_2d: [Real; 3] = [0.0; 3];
        let mut p_2d: [Real; 3] = [0.0; 3];
        let p_dim = s2d(&mut lambda_2d, &mut p_2d, s1, s2, s3);
        let x = lincomb(&lambda_2d, 3, s1, s2, s3, &zero);
        let d = dot3(&x, &x);
        if d < dmin {
            lambda[0] = lambda_2d[0];
            lambda[1] = lambda_2d[1];
            lambda[2] = lambda_2d[2];
            lambda[3] = 0.0;
            best_dim = p_dim;
            if p_dim != 0 {
                best_p = p_2d;
            }
        }
    }

    if best_dim != 0 {
        *p_out = best_p;
    }
    best_dim
}

#[inline]
fn subdistance(
    lambda: &mut [Real; 4],
    p_out: &mut [Real; 3],
    n: usize,
    simplex: &[[Real; 3]; 4],
) -> usize {
    *lambda = [0.0; 4];
    match n {
        4 => s3d(
            lambda,
            p_out,
            &simplex[0],
            &simplex[1],
            &simplex[2],
            &simplex[3],
        ),
        3 => {
            let mut l3: [Real; 3] = [0.0; 3];
            let dim = s2d(&mut l3, p_out, &simplex[0], &simplex[1], &simplex[2]);
            lambda[0..3].copy_from_slice(&l3);
            dim
        }
        2 => {
            let mut l2: [Real; 2] = [0.0; 2];
            let dim = s1d(&mut l2, p_out, &simplex[0], &simplex[1]);
            lambda[0..2].copy_from_slice(&l2);
            dim
        }
        _ => {
            lambda[0] = 1.0;
            0
        }
    }
}

fn gjk_impl(status: &mut CcdStatus, obj1: &mut CcdObj<'_>, obj2: &mut CcdObj<'_>) {
    let get_dist = status.dist_cutoff > 0.0;
    let mut simplex: [[Real; 3]; 4] = [[0.0; 3]; 4];
    let mut n = 0_usize;
    let mut k = 0_usize;
    let kmax = status.max_iterations;
    let mut lambda: [Real; 4] = [0.0; 4];
    let tol2 = status.tolerance * status.tolerance;
    status.separated = false;
    obj1.nsupp = 0;
    obj2.nsupp = 0;

    let discrete = discrete_geom(obj1) && discrete_geom(obj2);
    let epsilon: Real = if discrete { 0.0 } else { tol2 / 2.0 };
    let min_norm = if discrete || get_dist {
        MJ_MINVAL
    } else {
        status.tolerance
    };

    let mut x_k = sub3(&status.x1[0], &status.x2[0]);
    let mut x_norm = norm3(&x_k);
    if x_norm < MJ_MINVAL {
        x_k = [1.0, 0.0, 0.0];
        x_norm = 1.0;
    }

    while k < kmax {
        let (s_k, s1_k, s2_k, i1_k, i2_k) = gjk_support(obj1, obj2, &x_k, x_norm);
        simplex[n] = s_k;
        set_supp3(&mut obj1.suppvert, n, &s1_k);
        set_supp3(&mut obj2.suppvert, n, &s2_k);
        obj1.suppind[n] = i1_k;
        obj2.suppind[n] = i2_k;

        let lower = dot3(&x_k, &s_k);
        if get_dist {
            if lower > 0.0 {
                status.separated = true;
                if status.dist_cutoff < MJ_MAX_LIMIT && lower >= status.dist_cutoff * x_norm {
                    status.gjk_iterations = k;
                    status.nx = 0;
                    status.dist[0] = MJ_MAX_LIMIT;
                    return;
                }
            }
        } else if lower > 0.0 {
            status.separated = true;
            status.gjk_iterations = k;
            status.nx = 0;
            status.dist[0] = MJ_MAX_LIMIT;
            return;
        }

        if n == 0 {
            n = 1;
            lambda[0] = 1.0;
            let x_next_norm = norm3(&s_k);
            x_k = s_k;
            x_norm = x_next_norm;
            if x_next_norm < MJ_MINVAL {
                break;
            }
            k += 1;
            continue;
        }

        let diff = sub3(&x_k, &s_k);
        if dot3(&x_k, &diff) < epsilon {
            break;
        }

        let m = n + 1;
        let mut p_out: [Real; 3] = [0.0; 3];
        let p_dim = subdistance(&mut lambda, &mut p_out, m, &simplex);

        n = 0;
        for i in 0..m {
            if lambda[i] == 0.0 {
                continue;
            }
            if n != i {
                simplex[n] = simplex[i];
                let v1 = get_supp3(&obj1.suppvert, i);
                set_supp3(&mut obj1.suppvert, n, &v1);
                let v2 = get_supp3(&obj2.suppvert, i);
                set_supp3(&mut obj2.suppvert, n, &v2);
                obj1.suppind[n] = obj1.suppind[i];
                obj2.suppind[n] = obj2.suppind[i];
            }
            lambda[n] = lambda[i];
            n += 1;
        }

        if n < 1 {
            status.gjk_iterations = k;
            status.nx = 0;
            status.dist[0] = MJ_MAX_LIMIT;
            status.separated = true;
            return;
        }

        if n == 4 {
            if !status.separated {
                x_norm = 0.0;
            }
            break;
        }

        let mut x_next: [Real; 3] = [0.0; 3];
        if p_dim == n {
            x_next = p_out;
        } else {
            let fallback = if n == 3 {
                project_origin_plane(&mut x_next, &simplex[0], &simplex[1], &simplex[2])
            } else if n == 2 {
                project_origin_line(&mut x_next, &simplex[0], &simplex[1])
            } else {
                true
            };
            if fallback {
                x_next = lincomb(
                    &lambda,
                    n,
                    &simplex[0],
                    &simplex[1],
                    &simplex[2],
                    &simplex[3],
                );
            }
        }

        let x_next_norm = norm3(&x_next);
        let tol = if n > 1 { min_norm } else { MJ_MINVAL };
        if x_next_norm < tol || (x_next_norm - x_norm).abs() < MJ_MINVAL {
            x_k = x_next;
            x_norm = x_next_norm;
            break;
        }
        x_k = x_next;
        x_norm = x_next_norm;
        k += 1;
    }

    if n > 0 {
        let s1_0 = get_supp3(&obj1.suppvert, 0);
        let s1_1 = get_supp3(&obj1.suppvert, 1);
        let s1_2 = get_supp3(&obj1.suppvert, 2);
        let s1_3 = get_supp3(&obj1.suppvert, 3);
        status.x1[0] = lincomb(&lambda, n, &s1_0, &s1_1, &s1_2, &s1_3);

        let s2_0 = get_supp3(&obj2.suppvert, 0);
        let s2_1 = get_supp3(&obj2.suppvert, 1);
        let s2_2 = get_supp3(&obj2.suppvert, 2);
        let s2_3 = get_supp3(&obj2.suppvert, 3);
        status.x2[0] = lincomb(&lambda, n, &s2_0, &s2_1, &s2_2, &s2_3);
    }

    if !status.separated && n < 4 && x_norm >= MJ_MINVAL {
        let (tmp_v, _, _, _, _) = gjk_support(obj1, obj2, &x_k, x_norm);
        if dot3(&x_k, &tmp_v) > 0.0 {
            status.separated = true;
        }
    }

    status.nx = 1;
    status.gjk_iterations = k;
    obj1.nsupp = to_i32(n);
    obj2.nsupp = to_i32(n);
    status.dist[0] = x_norm;
}

// ---------------------------------------------- EPA ----------------------------------------------

#[inline]
fn copy_simplex(pt: &Polytope, obj1: &mut CcdObj<'_>, obj2: &mut CcdObj<'_>, v: &[usize]) {
    let n = v.len();
    obj1.nsupp = to_i32(n);
    obj2.nsupp = to_i32(n);
    for (i, &vi) in v.iter().enumerate() {
        set_supp3(&mut obj1.suppvert, i, &pt.verts[vi].vert1);
        set_supp3(&mut obj2.suppvert, i, &pt.verts[vi].vert2);
        obj1.suppind[i] = pt.verts[vi].index1;
        obj2.suppind[i] = pt.verts[vi].index2;
    }
}

#[inline]
fn reset_polytope(pt: &mut Polytope) {
    pt.nfaces = 0;
    pt.nverts = 0;
    pt.nmap = 0;
}

#[inline]
fn init_face_map(pt: &mut Polytope, n: usize) {
    for i in 0..n {
        pt.map[i] = i;
        pt.faces[i].index = to_i32(i);
    }
    pt.nmap = n;
}

#[inline]
fn replace_simplex2(
    pt: &mut Polytope,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    v1: usize,
    v2: usize,
) {
    copy_simplex(pt, obj1, obj2, &[v1, v2]);
    reset_polytope(pt);
}

#[inline]
fn origin_on_edge(v1: &[Real; 3], v2: &[Real; 3]) -> bool {
    let mut p: [Real; 3] = [0.0; 3];
    if dot3(v1, v2) < 0.0 && !project_origin_line(&mut p, v1, v2) {
        return dot3(&p, &p) < MJ_MINEPATOL2;
    }
    false
}

#[inline]
fn replace_simplex3(
    pt: &mut Polytope,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    v1: usize,
    v2: usize,
    v3: usize,
) {
    copy_simplex(pt, obj1, obj2, &[v1, v2, v3]);
    reset_polytope(pt);
}

fn replace_best_simplex3(
    pt: &mut Polytope,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    v1i: usize,
    v2i: usize,
    vai: usize,
    vbi: usize,
) {
    let v1 = pt.verts[v1i].vert;
    let v2 = pt.verts[v2i].vert;
    let va = pt.verts[vai].vert;
    let vb = pt.verts[vbi].vert;

    let e1a = sub3(&va, &v1);
    let e1b = sub3(&vb, &v1);
    let n1 = cross(&e1a, &e1b);
    let nn1 = dot3(&n1, &n1);

    let e2a = sub3(&vb, &v2);
    let e2b = sub3(&va, &v2);
    let n2 = cross(&e2a, &e2b);
    let nn2 = dot3(&n2, &n2);

    if nn1 < MJ_MINVAL && nn2 >= MJ_MINVAL {
        replace_simplex3(pt, obj1, obj2, v2i, vbi, vai);
        return;
    }
    if nn2 < MJ_MINVAL && nn1 >= MJ_MINVAL {
        replace_simplex3(pt, obj1, obj2, v1i, vai, vbi);
        return;
    }

    let zero: [Real; 3] = [0.0; 3];
    let mut l1: [Real; 3] = [0.0; 3];
    let mut l2: [Real; 3] = [0.0; 3];
    let mut p_o: [Real; 3] = [0.0; 3];
    let _ = s2d(&mut l1, &mut p_o, &v1, &va, &vb);
    let p1 = lincomb(&l1, 3, &v1, &va, &vb, &zero);
    let d1 = dot3(&p1, &p1);

    let _ = s2d(&mut l2, &mut p_o, &v2, &vb, &va);
    let p2 = lincomb(&l2, 3, &v2, &vb, &va, &zero);
    let d2 = dot3(&p2, &p2);

    if d2 < d1 {
        replace_simplex3(pt, obj1, obj2, v2i, vbi, vai);
    } else {
        replace_simplex3(pt, obj1, obj2, v1i, vai, vbi);
    }
}

fn same_side(p0: &[Real; 3], p1: &[Real; 3], p2: &[Real; 3], p3: &[Real; 3]) -> bool {
    let diff1 = sub3(p1, p0);
    let diff2 = sub3(p2, p0);
    let n = cross(&diff1, &diff2);

    let diff3 = sub3(p3, p0);
    let dot1 = dot3(&n, &diff3);

    let diff4 = scl3(p0, -1.0);
    let dot2 = dot3(&n, &diff4);
    (dot1 > 0.0 && dot2 > 0.0) || (dot1 < 0.0 && dot2 < 0.0)
}

#[inline]
fn test_tetra(p0: &[Real; 3], p1: &[Real; 3], p2: &[Real; 3], p3: &[Real; 3]) -> bool {
    same_side(p0, p1, p2, p3)
        && same_side(p1, p2, p3, p0)
        && same_side(p2, p3, p0, p1)
        && same_side(p3, p0, p1, p2)
}

#[allow(clippy::excessive_precision)]
fn rotmat_120(axis: &[Real; 3]) -> [Real; 9] {
    let n = norm3(axis);
    let u1 = axis[0] / n;
    let u2 = axis[1] / n;
    let u3 = axis[2] / n;
    let sin: Real = 0.866_025_403_78;
    let cos: Real = -0.5;
    let one_m_cos = 1.0 - cos;
    [
        cos + u1 * u1 * one_m_cos,
        u1 * u2 * one_m_cos - u3 * sin,
        u1 * u3 * one_m_cos + u2 * sin,
        u2 * u1 * one_m_cos + u3 * sin,
        cos + u2 * u2 * one_m_cos,
        u2 * u3 * one_m_cos - u1 * sin,
        u1 * u3 * one_m_cos - u2 * sin,
        u2 * u3 * one_m_cos + u1 * sin,
        cos + u3 * u3 * one_m_cos,
    ]
}

#[inline]
fn ray_triangle(
    det_out: Option<&mut [Real; 3]>,
    v1: &[Real; 3],
    v2: &[Real; 3],
    v3: &[Real; 3],
    v4: &[Real; 3],
    v5: &[Real; 3],
    tol: Real,
) -> i32 {
    let diff12 = sub3(v2, v1);
    let diff13 = sub3(v3, v1);
    let diff14 = sub3(v4, v1);
    let diff15 = sub3(v5, v1);

    let d = [
        det3(&diff13, &diff14, &diff12),
        det3(&diff14, &diff15, &diff12),
        det3(&diff15, &diff13, &diff12),
    ];
    if let Some(out) = det_out {
        *out = d;
    }

    if d[0] >= tol && d[1] >= tol && d[2] >= tol {
        1
    } else if d[0] <= -tol && d[1] <= -tol && d[2] <= -tol {
        -1
    } else {
        0
    }
}

#[inline]
fn insert_vertex(pt: &mut Polytope, obj1: &CcdObj<'_>, obj2: &CcdObj<'_>, i: usize) -> usize {
    let vert1 = get_supp3(&obj1.suppvert, i);
    let vert2 = get_supp3(&obj2.suppvert, i);
    let vert = sub3(&vert1, &vert2);
    let slot = pt.alloc_vertex_slot();
    pt.verts[slot] = Vertex {
        vert,
        vert1,
        vert2,
        index1: obj1.suppind[i],
        index2: obj2.suppind[i],
    };
    slot
}

#[inline]
fn attach_face(
    pt: &mut Polytope,
    v1: usize,
    v2: usize,
    v3: usize,
    adj1: i32,
    adj2: i32,
    adj3: i32,
) -> Real {
    let slot = pt.alloc_face_slot();
    let p1 = pt.verts[v1].vert;
    let p2 = pt.verts[v2].vert;
    let p3 = pt.verts[v3].vert;

    let mut v: [Real; 3] = [0.0; 3];
    let err = project_origin_plane(&mut v, &p3, &p2, &p1);
    pt.faces[slot].verts = epa_vert_pack(v1, v2, v3);
    pt.faces[slot].adj = [adj1, adj2, adj3];
    if err {
        pt.faces[slot].v = v;
        return 0.0;
    }

    let dist2 = dot3(&v, &v);
    let outward = sub3(&p1, &pt.center);
    let signed_dist2 = if dot3(&v, &outward) < 0.0 {
        v = scl3(&v, -1.0);
        -dist2
    } else {
        dist2
    };
    pt.faces[slot].v = v;
    pt.faces[slot].dist2 = signed_dist2;
    pt.faces[slot].index = -1;

    dist2
}

fn tri_affine_coord(v1: &[Real; 3], v2: &[Real; 3], v3: &[Real; 3], p: &[Real; 3]) -> [Real; 3] {
    let d21 = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
    let d31 = [v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2]];
    let m_14 = d21[1] * d31[2] - d21[2] * d31[1];
    let m_24 = d21[0] * d31[2] - d21[2] * d31[0];
    let m_34 = d21[0] * d31[1] - d21[1] * d31[0];

    let mu1 = m_14.abs();
    let mu2 = m_24.abs();
    let mu3 = m_34.abs();
    let (x, y) = if mu1 >= mu2 && mu1 >= mu3 {
        (1_usize, 2_usize)
    } else if mu2 >= mu3 {
        (0, 2)
    } else {
        (0, 1)
    };

    let d1 = [v1[x] - p[x], v1[y] - p[y]];
    let d2 = [v2[x] - p[x], v2[y] - p[y]];
    let d3 = [v3[x] - p[x], v3[y] - p[y]];

    let c31 = d2[0] * d3[1] - d3[0] * d2[1];
    let c32 = d3[0] * d1[1] - d1[0] * d3[1];
    let c33 = d1[0] * d2[1] - d2[0] * d1[1];

    let m_det = c31 + c32 + c33;
    [c31 / m_det, c32 / m_det, c33 / m_det]
}

fn tri_point_intersect(v1: &[Real; 3], v2: &[Real; 3], v3: &[Real; 3], p: &[Real; 3]) -> bool {
    let lambda = tri_affine_coord(v1, v2, v3, p);
    if lambda[0] < 0.0 || lambda[1] < 0.0 || lambda[2] < 0.0 {
        return false;
    }
    let pr = [
        v1[0] * lambda[0] + v2[0] * lambda[1] + v3[0] * lambda[2],
        v1[1] * lambda[0] + v2[1] * lambda[1] + v3[1] * lambda[2],
        v1[2] * lambda[0] + v2[2] * lambda[1] + v3[2] * lambda[2],
    ];
    let diff = sub3(&pr, p);
    norm3(&diff) < MJ_MINVAL
}

#[inline]
fn recover_hexa(indices: &mut [usize; 5], det: &[Real; 3]) -> bool {
    let [i1, i2, i3, i4, i5] = *indices;

    if det[0] > 0.0 && det[1] < -MJ_MINVAL && det[2] < -MJ_MINVAL {
        *indices = [i3, i5, i4, i1, i2];
        return true;
    }
    if det[1] > 0.0 && det[2] < -MJ_MINVAL && det[0] < -MJ_MINVAL {
        *indices = [i1, i5, i4, i2, i3];
        return true;
    }
    if det[2] > 0.0 && det[0] < -MJ_MINVAL && det[1] < -MJ_MINVAL {
        *indices = [i2, i5, i4, i3, i1];
        return true;
    }

    if det[0] <= det[1] && det[0] <= det[2] {
        indices[0] = i1;
        indices[1] = i2;
    } else if det[1] <= det[0] && det[1] <= det[2] {
        indices[0] = i2;
        indices[1] = i3;
    } else {
        indices[0] = i3;
        indices[1] = i1;
    }
    false
}

fn polytope2(
    pt: &mut Polytope,
    status: &mut CcdStatus,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
) -> EpaStatus {
    let v1i = insert_vertex(pt, obj1, obj2, 0);
    let v2i = insert_vertex(pt, obj1, obj2, 1);
    let v1 = pt.verts[v1i].vert;
    let v2 = pt.verts[v2i].vert;

    let diff = sub3(&v2, &v1);

    let mut value = MJ_MAX_LIMIT;
    let mut index = 0_usize;
    for (i, &comp) in diff.iter().enumerate() {
        if comp.abs() < value {
            value = comp.abs();
            index = i;
        }
    }

    let mut e: [Real; 3] = [0.0; 3];
    e[index] = 1.0;
    let d1 = cross(&e, &diff);

    let r_mat = rotmat_120(&diff);
    let d2 = mul_mat_vec3(&r_mat, &d1);
    let d3 = mul_mat_vec3(&r_mat, &d2);

    let v3i = epa_support(pt, obj1, obj2, &d1, norm3(&d1));
    let v4i = epa_support(pt, obj1, obj2, &d2, norm3(&d2));
    let v5i = epa_support(pt, obj1, obj2, &d3, norm3(&d3));

    let v3_init = pt.verts[v3i].vert;
    let v4_init = pt.verts[v4i].vert;
    let v5_init = pt.verts[v5i].vert;

    let mut det: [Real; 3] = [0.0; 3];
    let diff2 = dot3(&diff, &diff);
    let tol = MJ_MINVAL * diff2 * diff2.sqrt();
    if ray_triangle(Some(&mut det), &v1, &v2, &v3_init, &v4_init, &v5_init, tol) == 0 {
        let (vai, vbi, vci) = if det[0] <= det[1] && det[0] <= det[2] {
            (v3i, v4i, v5i)
        } else if det[1] <= det[0] && det[1] <= det[2] {
            (v4i, v5i, v3i)
        } else {
            (v5i, v3i, v4i)
        };

        let va = pt.verts[vai].vert;
        let vb = pt.verts[vbi].vert;
        let vc = pt.verts[vci].vert;
        let edge = sub3(&vb, &va);
        let d1c = sub3(&vc, &v1);
        let mut d4 = cross(&edge, &diff);
        let tilt: Real = 1e-3;
        let sign = if dot3(&d1c, &diff) >= diff2 / 2.0 {
            tilt
        } else {
            -tilt
        };
        d4 = add_scl3(&d4, &diff, sign * norm3(&edge));

        let v6i = epa_support(pt, obj1, obj2, &d4, norm3(&d4));
        pt.nverts -= 1;
        let v6 = pt.verts[v6i];

        if ray_triangle(None, &v1, &v2, &v6.vert, &vb, &vc, tol) != 0 {
            pt.verts[vai] = v6;
        } else if ray_triangle(None, &v1, &v2, &va, &v6.vert, &vc, tol) != 0 {
            pt.verts[vbi] = v6;
        } else if ray_triangle(None, &v1, &v2, &va, &vb, &v6.vert, tol) != 0 {
            pt.verts[vci] = v6;
        }
    }

    let v3 = pt.verts[v3i].vert;
    let v4 = pt.verts[v4i].vert;
    let v5 = pt.verts[v5i].vert;

    let fifth: Real = 0.2;
    for i in 0..3 {
        pt.center[i] = fifth * (v1[i] + v2[i] + v3[i] + v4[i] + v5[i]);
    }

    if attach_face(pt, v1i, v3i, v4i, 1, 3, 2) < MJ_MINDIST2 {
        replace_best_simplex3(pt, obj1, obj2, v1i, v2i, v3i, v4i);
        return polytope3(pt, status, obj1, obj2, false);
    }
    if attach_face(pt, v1i, v5i, v3i, 2, 4, 0) < MJ_MINDIST2 {
        replace_best_simplex3(pt, obj1, obj2, v1i, v2i, v5i, v3i);
        return polytope3(pt, status, obj1, obj2, false);
    }
    if attach_face(pt, v1i, v4i, v5i, 0, 5, 1) < MJ_MINDIST2 {
        replace_best_simplex3(pt, obj1, obj2, v1i, v2i, v4i, v5i);
        return polytope3(pt, status, obj1, obj2, false);
    }
    if attach_face(pt, v2i, v4i, v3i, 5, 0, 4) < MJ_MINDIST2 {
        replace_best_simplex3(pt, obj1, obj2, v1i, v2i, v3i, v4i);
        return polytope3(pt, status, obj1, obj2, false);
    }
    if attach_face(pt, v2i, v3i, v5i, 3, 1, 5) < MJ_MINDIST2 {
        replace_best_simplex3(pt, obj1, obj2, v1i, v2i, v5i, v3i);
        return polytope3(pt, status, obj1, obj2, false);
    }
    if attach_face(pt, v2i, v5i, v4i, 4, 2, 3) < MJ_MINDIST2 {
        replace_best_simplex3(pt, obj1, obj2, v1i, v2i, v4i, v5i);
        return polytope3(pt, status, obj1, obj2, false);
    }

    if ray_triangle(None, &v1, &v2, &v3, &v4, &v5, 0.0) == 0 {
        for i in 0..6 {
            if pt.faces[i].dist2.abs() < MJ_MINEPATOL2 {
                let (vai, vbi) = match i % 3 {
                    0 => (v3i, v4i),
                    1 => (v5i, v3i),
                    _ => (v4i, v5i),
                };
                replace_best_simplex3(pt, obj1, obj2, v1i, v2i, vai, vbi);
                return polytope3(pt, status, obj1, obj2, false);
            }
        }
        return EpaStatus::P2NonConvex;
    }

    init_face_map(pt, 6);
    EpaStatus::Success
}

fn polytope3(
    pt: &mut Polytope,
    status: &mut CcdStatus,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    allow_p2: bool,
) -> EpaStatus {
    let v1i = insert_vertex(pt, obj1, obj2, 0);
    let v2i = insert_vertex(pt, obj1, obj2, 1);
    let v3i = insert_vertex(pt, obj1, obj2, 2);
    let mut v1 = pt.verts[v1i].vert;
    let mut v2 = pt.verts[v2i].vert;
    let mut v3 = pt.verts[v3i].vert;

    let diff1 = sub3(&v2, &v1);
    let diff2 = sub3(&v3, &v1);
    let n = cross(&diff1, &diff2);
    let n_norm = norm3(&n);
    if n_norm < MJ_MINVAL {
        return EpaStatus::P3BadNormal;
    }

    let n_neg = scl3(&n, -1.0);

    let v5i = epa_support(pt, obj1, obj2, &n_neg, n_norm);
    let v4i = epa_support(pt, obj1, obj2, &n, n_norm);
    let mut v4 = pt.verts[v4i].vert;
    let mut v5 = pt.verts[v5i].vert;

    if tri_point_intersect(&v1, &v2, &v3, &v4) {
        return EpaStatus::P3InvalidV4;
    }
    if tri_point_intersect(&v1, &v2, &v3, &v5) {
        return EpaStatus::P3InvalidV5;
    }

    let d4 = sub3(&v4, &v1);
    let d5 = sub3(&v5, &v1);
    if dot3(&n, &d4) < MJ_MINEPATOL * n_norm || dot3(&n_neg, &d5) < MJ_MINEPATOL * n_norm {
        return EpaStatus::P3OriginOnFace;
    }

    let mut det: [Real; 3] = [0.0; 3];
    let mut indices = [v1i, v2i, v3i, v4i, v5i];
    let mut is_hexa = true;
    if ray_triangle(Some(&mut det), &v4, &v5, &v1, &v2, &v3, 0.0) == 0 {
        is_hexa = recover_hexa(&mut indices, &det);
        v1 = pt.verts[indices[0]].vert;
        v2 = pt.verts[indices[1]].vert;
        v3 = pt.verts[indices[2]].vert;
        v4 = pt.verts[indices[3]].vert;
        v5 = pt.verts[indices[4]].vert;
    }

    let (dist0, dist1, dist2, dist3, dist4, dist5) = if is_hexa {
        let fifth: Real = 0.2;
        for i in 0..3 {
            pt.center[i] = fifth * (v1[i] + v2[i] + v3[i] + v4[i] + v5[i]);
        }
        (
            attach_face(pt, indices[3], indices[0], indices[1], 1, 3, 2),
            attach_face(pt, indices[3], indices[2], indices[0], 2, 4, 0),
            attach_face(pt, indices[3], indices[1], indices[2], 0, 5, 1),
            attach_face(pt, indices[4], indices[1], indices[0], 5, 0, 4),
            attach_face(pt, indices[4], indices[0], indices[2], 3, 1, 5),
            attach_face(pt, indices[4], indices[2], indices[1], 4, 2, 3),
        )
    } else {
        let sum12 = add3(&v1, &v2);
        let sum124 = add3(&sum12, &v4);
        let sum1245 = add3(&sum124, &v5);
        pt.center = scl3(&sum1245, 0.25);
        (
            attach_face(pt, indices[0], indices[1], indices[3], 1, 3, 2),
            attach_face(pt, indices[0], indices[4], indices[1], 2, 3, 0),
            attach_face(pt, indices[0], indices[3], indices[4], 0, 3, 1),
            attach_face(pt, indices[4], indices[3], indices[1], 2, 0, 1),
            MJ_MAX_LIMIT,
            MJ_MAX_LIMIT,
        )
    };

    if dist0 < MJ_MINDIST3
        || dist1 < MJ_MINDIST3
        || dist2 < MJ_MINDIST3
        || dist3 < MJ_MINDIST3
        || dist4 < MJ_MINDIST3
        || dist5 < MJ_MINDIST3
    {
        if allow_p2 {
            let orig_v1 = pt.verts[v1i].vert;
            let orig_v2 = pt.verts[v2i].vert;
            let orig_v3 = pt.verts[v3i].vert;
            if origin_on_edge(&orig_v1, &orig_v2) {
                replace_simplex2(pt, obj1, obj2, v1i, v2i);
                return polytope2(pt, status, obj1, obj2);
            }
            if origin_on_edge(&orig_v2, &orig_v3) {
                replace_simplex2(pt, obj1, obj2, v2i, v3i);
                return polytope2(pt, status, obj1, obj2);
            }
            if origin_on_edge(&orig_v3, &orig_v1) {
                replace_simplex2(pt, obj1, obj2, v3i, v1i);
                return polytope2(pt, status, obj1, obj2);
            }
        }
        return EpaStatus::P3OriginOnFace;
    }

    let tol2 = status.tolerance * status.tolerance;
    if is_hexa {
        if (!same_side(&v4, &v1, &v2, &v3) && dist0 >= tol2)
            || (!same_side(&v4, &v3, &v1, &v2) && dist1 >= tol2)
            || (!same_side(&v4, &v2, &v3, &v1) && dist2 >= tol2)
            || (!same_side(&v5, &v2, &v1, &v3) && dist3 >= tol2)
            || (!same_side(&v5, &v1, &v3, &v2) && dist4 >= tol2)
            || (!same_side(&v5, &v3, &v2, &v1) && dist5 >= tol2)
        {
            return EpaStatus::P3MissingOrigin;
        }
    } else if (!same_side(&v1, &v2, &v4, &v5) && dist0 >= tol2)
        || (!same_side(&v1, &v5, &v2, &v4) && dist1 >= tol2)
        || (!same_side(&v1, &v4, &v5, &v2) && dist2 >= tol2)
        || (!same_side(&v5, &v4, &v2, &v1) && dist3 >= tol2)
    {
        return EpaStatus::P3MissingOrigin;
    }

    let nf = pt.nfaces;
    init_face_map(pt, nf);
    EpaStatus::Success
}

fn polytope4(
    pt: &mut Polytope,
    status: &mut CcdStatus,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
) -> EpaStatus {
    let v1 = insert_vertex(pt, obj1, obj2, 0);
    let v2 = insert_vertex(pt, obj1, obj2, 1);
    let v3 = insert_vertex(pt, obj1, obj2, 2);
    let v4 = insert_vertex(pt, obj1, obj2, 3);

    let sum12 = add3(&pt.verts[v1].vert, &pt.verts[v2].vert);
    let sum123 = add3(&sum12, &pt.verts[v3].vert);
    let sum1234 = add3(&sum123, &pt.verts[v4].vert);
    pt.center = scl3(&sum1234, 0.25);

    let dist0 = attach_face(pt, v1, v2, v3, 1, 3, 2);
    if dist0 < MJ_MINDIST4 {
        replace_simplex3(pt, obj1, obj2, v1, v2, v3);
        return polytope3(pt, status, obj1, obj2, true);
    }
    let dist1 = attach_face(pt, v1, v4, v2, 2, 3, 0);
    if dist1 < MJ_MINDIST4 {
        replace_simplex3(pt, obj1, obj2, v1, v4, v2);
        return polytope3(pt, status, obj1, obj2, true);
    }
    let dist2 = attach_face(pt, v1, v3, v4, 0, 3, 1);
    if dist2 < MJ_MINDIST4 {
        replace_simplex3(pt, obj1, obj2, v1, v3, v4);
        return polytope3(pt, status, obj1, obj2, true);
    }
    let dist3 = attach_face(pt, v4, v3, v2, 2, 0, 1);
    if dist3 < MJ_MINDIST4 {
        replace_simplex3(pt, obj1, obj2, v4, v3, v2);
        return polytope3(pt, status, obj1, obj2, true);
    }

    if !test_tetra(
        &pt.verts[v1].vert,
        &pt.verts[v2].vert,
        &pt.verts[v3].vert,
        &pt.verts[v4].vert,
    ) {
        let mut dmin = dist0;
        let mut t1 = v1;
        let mut t2 = v2;
        let mut t3 = v3;
        if dist1 < dmin {
            dmin = dist1;
            t1 = v1;
            t2 = v4;
            t3 = v2;
        }
        if dist2 < dmin {
            dmin = dist2;
            t1 = v1;
            t2 = v3;
            t3 = v4;
        }
        if dist3 < dmin {
            dmin = dist3;
            t1 = v4;
            t2 = v3;
            t3 = v2;
        }
        if dmin < MJ_MINEPATOL2 {
            replace_simplex3(pt, obj1, obj2, t1, t2, t3);
            return polytope3(pt, status, obj1, obj2, true);
        }
        return EpaStatus::P4MissingOrigin;
    }

    init_face_map(pt, 4);
    EpaStatus::Success
}

#[inline]
fn delete_face(pt: &mut Polytope, face_idx: usize) {
    let map_idx = pt.faces[face_idx].index;
    if map_idx >= 0 {
        let m = idx(map_idx);
        pt.nmap -= 1;
        let last_face = pt.map[pt.nmap];
        pt.map[m] = last_face;
        pt.faces[last_face].index = map_idx;
    }
    pt.faces[face_idx].index = -2;
}

#[inline]
const fn max_faces(pt: &Polytope) -> usize {
    pt.maxfaces.saturating_sub(pt.nfaces)
}

#[inline]
fn add_edge(pt: &mut Polytope, index: i32, edge: i32) -> bool {
    let i = pt.horizon_nedges;
    pt.horizon_nedges += 1;
    if i < pt.horizon_maxedges {
        pt.horizon_edges[i] = edge;
        pt.horizon_indices[i] = index;
        return true;
    }
    false
}

#[inline]
fn get_edge(face: &Face, vertex: usize) -> usize {
    let verts = epa_vert_expand(face.verts);
    if verts[0] == vertex {
        0
    } else if verts[1] == vertex {
        1
    } else {
        2
    }
}

fn horizon_rec(pt: &mut Polytope, face_idx: usize, e: usize) -> i32 {
    let face_v = pt.faces[face_idx].v;
    let face_dist2 = pt.faces[face_idx].dist2;
    let diff = dot3(&face_v, &pt.horizon_w) - face_dist2;
    if diff > MJ_MINVAL {
        let abs_dist2 = face_dist2.abs();
        #[cfg(not(feature = "single-precision"))]
        let check_tol = abs_dist2 > 1.0;
        #[cfg(feature = "single-precision")]
        let check_tol = true;

        if check_tol {
            let tol = MJ_MINEPATOL * abs_dist2.sqrt();
            let vis_tol = if tol > MJ_MINVAL { tol } else { MJ_MINVAL };
            if diff <= vis_tol {
                return 0;
            }
        }
        return walk_horizon_edges(pt, face_idx, e + 1, 2, 1);
    }
    0
}

fn walk_horizon_edges(
    pt: &mut Polytope,
    face_idx: usize,
    start: usize,
    count: usize,
    ok_ret: i32,
) -> i32 {
    let verts = epa_vert_expand(pt.faces[face_idx].verts);
    let adj = pt.faces[face_idx].adj;
    delete_face(pt, face_idx);
    let mut ret = ok_ret;
    for k in 0..count {
        let i = (start + k) % 3;
        let adj_face_idx = idx(adj[i]);
        if pt.faces[adj_face_idx].index > -2 {
            let adj_edge = get_edge(&pt.faces[adj_face_idx], verts[(i + 1) % 3]);
            let r = horizon_rec(pt, adj_face_idx, adj_edge);
            if r < 0 || (r == 0 && !add_edge(pt, adj[i], to_i32(adj_edge))) {
                ret = -1;
            }
        }
    }
    ret
}

#[inline]
fn horizon(pt: &mut Polytope, face_idx: usize) -> i32 {
    walk_horizon_edges(pt, face_idx, 0, 3, 0)
}

fn epa_witness(pt: &Polytope, face: &Face, x1: &mut [Real; 3], x2: &mut [Real; 3]) -> Real {
    let verts = epa_vert_expand(face.verts);
    let v1 = &pt.verts[verts[0]];
    let v2 = &pt.verts[verts[1]];
    let v3 = &pt.verts[verts[2]];
    let lambda = tri_affine_coord(&v1.vert, &v2.vert, &v3.vert, &face.v);

    let zero: [Real; 3] = [0.0; 3];
    *x1 = lincomb(&lambda, 3, &v1.vert1, &v2.vert1, &v3.vert1, &zero);
    *x2 = lincomb(&lambda, 3, &v1.vert2, &v2.vert2, &v3.vert2, &zero);

    -face.dist2.sqrt()
}

fn epa(
    status: &mut CcdStatus,
    pt: &mut Polytope,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
) -> Option<usize> {
    let mut upper = MJ_MAX_LIMIT;
    let mut upper2 = MJ_MAX_LIMIT;
    let mut best_upper = MJ_MAX_LIMIT;
    let mut face: Option<usize> = None;
    let mut best_face: Option<usize> = None;
    let discrete = discrete_geom(obj1) && discrete_geom(obj2);

    let tolerance = if discrete {
        MJ_MINEPATOL
    } else {
        status.tolerance
    };
    let sqrt_max = MJ_MAX_LIMIT.sqrt();

    let kmax = status.max_iterations.min(MJ_EPA_MAXITER);
    let mut k = 0_usize;
    while k < kmax {
        face = None;
        let mut lower2 = MJ_MAX_LIMIT;
        for i in 0..pt.nmap {
            let fi = pt.map[i];
            if pt.faces[fi].dist2 < lower2 {
                face = Some(fi);
                lower2 = pt.faces[fi].dist2;
            }
        }

        let Some(cur_fi) = face.filter(|_| lower2 <= upper2) else {
            face = best_face;
            if face.is_none() {
                status.epa_status = EpaStatus::NoContact;
            }
            break;
        };

        if lower2 == 0.0 {
            break;
        }

        let face_v = pt.faces[cur_fi].v;
        let vnorm = lower2.abs().sqrt();
        let lower = if lower2 >= 0.0 { vnorm } else { -vnorm };
        let wi = epa_support(pt, obj1, obj2, &face_v, vnorm);
        let w = pt.verts[wi];
        let upper_k = dot3(&face_v, &w.vert) / vnorm;
        if upper_k < upper {
            upper = upper_k;
            if upper > 0.0 {
                let upper_max = upper + MJ_MINEPATOL * (1.0 + upper);
                upper2 = if upper_max < sqrt_max {
                    upper_max * upper_max
                } else {
                    MJ_MAX_LIMIT
                };
            }
        }
        if lower >= 0.0 && (best_face.is_none() || upper_k < best_upper) {
            best_upper = upper_k;
            best_face = Some(cur_fi);
        }
        if upper <= 0.0 {
            face = None;
            status.epa_status = EpaStatus::NoContact;
            break;
        }
        if lower >= 0.0 && upper_k - lower < tolerance {
            break;
        }

        if discrete {
            let nverts = pt.nverts - 1;
            let repeated = pt.verts[..nverts]
                .iter()
                .any(|prev| w.index1 == prev.index1 && w.index2 == prev.index2);
            if repeated {
                break;
            }
        }

        pt.horizon_w = w.vert;
        if horizon(pt, cur_fi) < 0 {
            face = None;
            break;
        }

        if pt.horizon_nedges < 3 {
            face = None;
            break;
        }

        let nfaces = pt.nfaces;
        let nedges = pt.horizon_nedges;
        if nedges > max_faces(pt) {
            break;
        }

        let lower_min = lower - MJ_MINEPATOL * (1.0 + vnorm);
        let lower2_min = if lower_min > 0.0 {
            lower_min * lower_min
        } else {
            0.0
        };

        for i in 0..nedges {
            let prev = to_i32(nfaces + if i == 0 { nedges - 1 } else { i - 1 });
            let cur = to_i32(nfaces + i);
            let next = to_i32(nfaces + (i + 1) % nedges);

            let hzn_index = pt.horizon_indices[i];
            let hzn_edge = idx(pt.horizon_edges[i]);
            let hzn_fi = idx(hzn_index);
            let hzn_verts = epa_vert_expand(pt.faces[hzn_fi].verts);
            let v1 = hzn_verts[hzn_edge];
            let v2 = hzn_verts[(hzn_edge + 1) % 3];
            pt.faces[hzn_fi].adj[hzn_edge] = cur;
            if attach_face(pt, wi, v2, v1, prev, hzn_index, next) == 0.0 {
                pt.nmap = 0;
                break;
            }

            let new_fi = pt.nfaces - 1;
            let new_dist2 = pt.faces[new_fi].dist2;
            if new_dist2 <= upper2 && (lower2 < 0.0 || new_dist2 >= lower2_min) {
                let map_slot = pt.nmap;
                pt.nmap += 1;
                pt.map[map_slot] = new_fi;
                pt.faces[new_fi].index = to_i32(map_slot);
            }
        }
        pt.horizon_nedges = 0;

        if pt.nmap == 0 {
            face = best_face;
            if face.is_none() {
                status.epa_status = EpaStatus::NoContact;
            }
            break;
        }
        k += 1;
    }

    status.epa_iterations = k;
    if let Some(fi) = face
        && pt.faces[fi].dist2 < 0.0
    {
        face = None;
        status.epa_status = EpaStatus::NoContact;
    }
    if let Some(fi) = face {
        let f_ref = pt.faces[fi];
        status.dist[0] = epa_witness(pt, &f_ref, &mut status.x1[0], &mut status.x2[0]);
        if status.dist[0] < 0.0 {
            status.normal = scl3(&f_ref.v, -1.0 / status.dist[0]);
        }
        status.nx = 1;
        let verts = epa_vert_expand(f_ref.verts);
        copy_simplex(pt, obj1, obj2, &verts);
    } else {
        status.nx = 0;
        status.dist[0] = 0.0;
    }
    face
}

// ------------------------------------------- MultiCCD --------------------------------------------

#[inline]
fn area4(hull: &[[Real; 3]], a: usize, b: usize, c: usize, d: usize) -> Real {
    let ca = sub3(&hull[a], &hull[c]);
    let db = sub3(&hull[b], &hull[d]);
    let cr = cross(&ca, &db);
    norm3(&cr) / 2.0
}

fn hull4(res: &mut [usize; 4], hull: &[[Real; 3]], nhull: usize) {
    let mut a = 0_usize;
    let mut b = 1_usize;
    let mut c = 2_usize;
    let mut d = 3_usize;
    *res = [0, 1, 2, 3];
    let mut m = area4(hull, a, b, c, d);
    while a < nhull {
        loop {
            let d_next = (d + 1) % nhull;
            let mut m_next = area4(hull, a, b, c, d_next);
            if m_next <= m {
                break;
            }
            d = d_next;
            m = m_next;
            *res = [a, b, c, d];
            loop {
                let c_next = (c + 1) % nhull;
                m_next = area4(hull, a, b, c_next, d);
                if m_next <= m {
                    break;
                }
                c = c_next;
                m = m_next;
                *res = [a, b, c, d];
            }
            loop {
                let b_next = (b + 1) % nhull;
                m_next = area4(hull, a, b_next, c, d);
                if m_next <= m {
                    break;
                }
                b = b_next;
                m = m_next;
                *res = [a, b, c, d];
            }
        }
        if b == a {
            b = (b + 1) % nhull;
            if c == b {
                c = (c + 1) % nhull;
                if d == c {
                    d = (d + 1) % nhull;
                }
            }
        }
        a += 1;
    }
}

fn plane_normal(v1: &[Real; 3], v2: &[Real; 3], n: &[Real; 3]) -> [Real; 3] {
    let v3 = add3(v1, n);
    let diff1 = sub3(v2, v1);
    let diff2 = sub3(&v3, v1);
    let mut res = cross(&diff1, &diff2);
    let _ = normalize3(&mut res);
    res
}

#[inline]
fn halfspace(a: &[Real; 3], n: &[Real; 3], p: &[Real; 3]) -> bool {
    let diff = sub3(p, a);
    dot3(&diff, n) > -MJ_MINVAL
}

#[inline]
fn witness_on_face(
    w1: &mut [Real; 3],
    w2: &mut [Real; 3],
    v: &[Real; 3],
    p: &[Real; 3],
    n: &[Real; 3],
    dir: &[Real; 3],
) -> Real {
    let d = sub3(v, p);
    let dn = dot3(&d, n);
    *w1 = add_scl3(v, n, -dn);
    let dist = -dn * dot3(n, dir);
    *w2 = add_scl3(w1, dir, -dist);
    dist
}

fn polygon_clip(
    x1: &mut [[Real; 3]],
    x2: &mut [[Real; 3]],
    dist: &mut [Real],
    nconmax: usize,
    face1: &[[Real; 3]],
    nface1: usize,
    face2: &[[Real; 3]],
    nface2: usize,
    n: &[Real; 3],
    dir: &[Real; 3],
    npolygonmax: usize,
    margin: Real,
    polygon: &mut Vec<[Real; 3]>,
    clipped: &mut Vec<[Real; 3]>,
    pn: &mut Vec<[Real; 3]>,
) -> usize {
    if nface1 != 0 && nface1 < 3 {
        return 0;
    }
    let cap = 2 * npolygonmax.max(nface1).max(nface2).max(1);
    reuse_zero(polygon, cap);
    reuse_zero(clipped, cap);
    reuse_zero(pn, nface1);

    if nface1 > 0 {
        for i in 0..(nface1 - 1) {
            pn[i] = plane_normal(&face1[i], &face1[i + 1], n);
        }
        pn[nface1 - 1] = plane_normal(&face1[nface1 - 1], &face1[0], n);
    }

    let mut npolygon = nface2;
    polygon[..nface2].copy_from_slice(&face2[..nface2]);

    for e in 0..nface1 {
        let mut nclipped = 0_usize;
        let edge_pt = &face1[e];
        let edge_n = &pn[e];
        for i in 0..npolygon {
            let p_pt = polygon[i];
            let q_pt = if i + 1 < npolygon {
                polygon[i + 1]
            } else {
                polygon[0]
            };
            let pq = sub3(&q_pt, &p_pt);

            let inside1 = halfspace(edge_pt, edge_n, &p_pt);
            let inside2 = halfspace(edge_pt, edge_n, &q_pt);

            if !inside1 && !inside2 {
                continue;
            }
            if inside1 && inside2 {
                if nclipped == clipped.len() {
                    clipped.push([0.0; 3]);
                }
                clipped[nclipped] = q_pt;
                nclipped += 1;
                continue;
            }

            let dp = sub3(&p_pt, edge_pt);
            let dq = sub3(&q_pt, edge_pt);
            let dist_p = dot3(&dp, edge_n);
            let dist_q = dot3(&dq, edge_n);
            let denom = dist_p - dist_q;
            if denom != 0.0 {
                let t = dist_p / denom;
                if (0.0..=1.0).contains(&t) {
                    if nclipped == clipped.len() {
                        clipped.push([0.0; 3]);
                    }
                    clipped[nclipped] = add_scl3(&p_pt, &pq, t);
                    nclipped += 1;
                }
            }

            if inside2 {
                if nclipped == clipped.len() {
                    clipped.push([0.0; 3]);
                }
                clipped[nclipped] = q_pt;
                nclipped += 1;
            }
        }

        core::mem::swap(polygon, clipped);
        npolygon = nclipped;
    }

    let anchor_pt = face1[0];
    let m = npolygon;
    npolygon = 0;
    for i in 0..m {
        let diff = sub3(&polygon[i], &anchor_pt);
        if dot3(&diff, n) <= margin {
            if npolygon != i {
                polygon[npolygon] = polygon[i];
            }
            npolygon += 1;
        }
    }

    if npolygon < 1 {
        return 0;
    }

    let max_slots = nconmax.min(x1.len()).min(x2.len());
    if max_slots == 0 {
        return 0;
    }

    if nconmax < 5 && npolygon > 4 {
        let mut qidx = [0_usize; 4];
        hull4(&mut qidx, polygon, npolygon);
        let out_n = 4.min(max_slots);
        for i in 0..out_n {
            let d = witness_on_face(
                &mut x1[i],
                &mut x2[i],
                &polygon[qidx[i]],
                &anchor_pt,
                n,
                dir,
            );
            if i < dist.len() {
                dist[i] = d;
            }
        }
        return out_n;
    }

    if nface2 == 2 && npolygon > 2 {
        let mut best1 = 0_usize;
        let mut best2 = 1_usize;
        let mut best_d: Real = 0.0;
        for i in 0..npolygon {
            for j in (i + 1)..npolygon {
                let diff = sub3(&polygon[j], &polygon[i]);
                let d2 = dot3(&diff, &diff);
                if d2 > best_d {
                    best_d = d2;
                    best1 = i;
                    best2 = j;
                }
            }
        }
        let pair = [best1, best2];
        let out_n = 2.min(max_slots);
        for (i, &bi) in pair.iter().enumerate().take(out_n) {
            let d = witness_on_face(&mut x1[i], &mut x2[i], &polygon[bi], &anchor_pt, n, dir);
            if i < dist.len() {
                dist[i] = d;
            }
        }
        return out_n;
    }

    let count = npolygon.min(max_slots);
    for i in 0..count {
        let d = witness_on_face(&mut x1[i], &mut x2[i], &polygon[i], &anchor_pt, n, dir);
        if i < dist.len() {
            dist[i] = d;
        }
    }
    count
}

#[inline]
fn globalcoord(
    mat: &[Real; 9],
    pos: Option<&[Real; 3]>,
    l1: Real,
    l2: Real,
    l3: Real,
) -> [Real; 3] {
    let mut res = [
        mat[0] * l1 + mat[1] * l2 + mat[2] * l3,
        mat[3] * l1 + mat[4] * l2 + mat[5] * l3,
        mat[6] * l1 + mat[7] * l2 + mat[8] * l3,
    ];
    if let Some(p) = pos {
        res[0] += p[0];
        res[1] += p[1];
        res[2] += p[2];
    }
    res
}

fn intersect_max2(res: &mut [i32; 2], arr1: &[i32], arr2: &[i32]) -> usize {
    let mut count = 0_usize;
    for &a in arr1 {
        for &b in arr2 {
            if a == b {
                res[count] = a;
                count += 1;
                if count == 2 {
                    return 2;
                }
            }
        }
    }
    count
}

fn mesh_normals(
    res: &mut Vec<[Real; 3]>,
    resind: &mut Vec<i32>,
    dim: usize,
    obj: &CcdObj<'_>,
    vi: &[i32; 3],
) -> usize {
    let polymap = obj.mesh_polymap;
    let polynormal = obj.mesh_polynormal;

    if dim == 3 {
        let v1 = idx(vi[0]);
        let v2 = idx(vi[1]);
        let v3 = idx(vi[2]);
        let v1_adr = idx(obj.mesh_mpolymapadr[v1]);
        let v1_num = idx(obj.mesh_mpolymapnum[v1]);
        let v2_adr = idx(obj.mesh_mpolymapadr[v2]);
        let v2_num = idx(obj.mesh_mpolymapnum[v2]);
        let v3_adr = idx(obj.mesh_mpolymapadr[v3]);
        let v3_num = idx(obj.mesh_mpolymapnum[v3]);

        let mut edgeset = [0_i32; 2];
        let n_e = intersect_max2(
            &mut edgeset,
            &polymap[v1_adr..v1_adr + v1_num],
            &polymap[v2_adr..v2_adr + v2_num],
        );
        if n_e == 0 {
            return 0;
        }
        let mut faceset = [0_i32; 2];
        let n_f = intersect_max2(
            &mut faceset,
            &edgeset[..n_e],
            &polymap[v3_adr..v3_adr + v3_num],
        );
        if n_f == 0 {
            return 0;
        }

        let fi = 3 * idx(faceset[0]);
        res[0] = globalcoord(
            &obj.mat,
            None,
            polynormal[fi],
            polynormal[fi + 1],
            polynormal[fi + 2],
        );
        resind[0] = faceset[0];
        return 1;
    }

    if dim == 2 {
        let v1 = idx(vi[0]);
        let v2 = idx(vi[1]);
        let v1_adr = idx(obj.mesh_mpolymapadr[v1]);
        let v1_num = idx(obj.mesh_mpolymapnum[v1]);
        let v2_adr = idx(obj.mesh_mpolymapadr[v2]);
        let v2_num = idx(obj.mesh_mpolymapnum[v2]);

        let mut edgeset = [0_i32; 2];
        let n_e = intersect_max2(
            &mut edgeset,
            &polymap[v1_adr..v1_adr + v1_num],
            &polymap[v2_adr..v2_adr + v2_num],
        );
        if n_e == 0 {
            return 0;
        }
        if res.len() < n_e {
            res.resize(n_e, [0.0; 3]);
            resind.resize(n_e, 0);
        }
        for (i, &ei) in edgeset.iter().enumerate().take(n_e) {
            let fi = 3 * idx(ei);
            res[i] = globalcoord(
                &obj.mat,
                None,
                polynormal[fi],
                polynormal[fi + 1],
                polynormal[fi + 2],
            );
            resind[i] = ei;
        }
        return n_e;
    }

    if dim == 1 {
        let v1 = idx(vi[0]);
        let v1_adr = idx(obj.mesh_mpolymapadr[v1]);
        let v1_num = idx(obj.mesh_mpolymapnum[v1]);
        if res.len() < v1_num {
            res.resize(v1_num, [0.0; 3]);
            resind.resize(v1_num, 0);
        }
        for i in 0..v1_num {
            let poly_idx = polymap[v1_adr + i];
            let fi = 3 * idx(poly_idx);
            res[i] = globalcoord(
                &obj.mat,
                None,
                polynormal[fi],
                polynormal[fi + 1],
                polynormal[fi + 2],
            );
            resind[i] = poly_idx;
        }
        return v1_num;
    }

    0
}

fn mesh_edge_normals(
    res: &mut Vec<[Real; 3]>,
    endverts: &mut Vec<[Real; 3]>,
    dim: usize,
    obj: &CcdObj<'_>,
    v: &mut [[Real; 3]; 3],
    vi: &[i32; 3],
) -> usize {
    let v1i = idx(vi[0]);
    let vert = obj.mesh_vert;
    let polyvert = obj.mesh_polyvert;
    v[0] = globalcoord(
        &obj.mat,
        Some(&obj.pos),
        f32_to_real(vert[3 * v1i]),
        f32_to_real(vert[3 * v1i + 1]),
        f32_to_real(vert[3 * v1i + 2]),
    );

    if dim == 2 {
        let v2i = idx(vi[1]);
        v[1] = globalcoord(
            &obj.mat,
            Some(&obj.pos),
            f32_to_real(vert[3 * v2i]),
            f32_to_real(vert[3 * v2i + 1]),
            f32_to_real(vert[3 * v2i + 2]),
        );
        endverts[0] = v[1];
        res[0] = sub3(&v[1], &v[0]);
        let _ = normalize3(&mut res[0]);
        return 1;
    }

    if dim == 1 {
        let v1_adr = idx(obj.mesh_mpolymapadr[v1i]);
        let v1_num = idx(obj.mesh_mpolymapnum[v1i]);
        if res.len() < v1_num {
            res.resize(v1_num, [0.0; 3]);
            endverts.resize(v1_num, [0.0; 3]);
        }
        for i in 0..v1_num {
            let poly_idx = idx(obj.mesh_polymap[v1_adr + i]);
            let adr = idx(obj.mesh_polyvertadr[poly_idx]);
            let nvert = idx(obj.mesh_polyvertnum[poly_idx]);
            for j in 0..nvert {
                if polyvert[adr + j] == vi[0] {
                    let prev_j = if j == 0 { nvert - 1 } else { j - 1 };
                    let vk = 3 * idx(polyvert[adr + prev_j]);
                    endverts[i] = globalcoord(
                        &obj.mat,
                        Some(&obj.pos),
                        f32_to_real(vert[vk]),
                        f32_to_real(vert[vk + 1]),
                        f32_to_real(vert[vk + 2]),
                    );
                    res[i] = sub3(&endverts[i], &v[0]);
                    let _ = normalize3(&mut res[i]);
                    break;
                }
            }
        }
        return v1_num;
    }

    0
}

fn cylinder_normals(
    res: &mut [[Real; 3]],
    resind: &mut [i32],
    dim: usize,
    obj: &CcdObj<'_>,
    vi: &[i32; 3],
) -> usize {
    if dim == 1 {
        let z: Real = if vi[0] == 0 { 1.0 } else { -1.0 };
        res[0] = globalcoord(&obj.mat, None, 0.0, 0.0, z);
        resind[0] = vi[0];
        return 1;
    }
    0
}

fn box_normals2(
    res: &mut [[Real; 3]],
    resind: &mut [i32],
    mat: &[Real; 9],
    n: &[Real; 3],
) -> usize {
    const NORMALS: [[Real; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];

    let mut local_n = [
        mat[0] * n[0] + mat[3] * n[1] + mat[6] * n[2],
        mat[1] * n[0] + mat[4] * n[1] + mat[7] * n[2],
        mat[2] * n[0] + mat[5] * n[1] + mat[8] * n[2],
    ];
    local_n = scl3(&local_n, 1.0 / dot3(&local_n, &local_n).sqrt());

    for (i, side) in NORMALS.iter().enumerate() {
        if dot3(&local_n, side) > MJ_FACE_TOL {
            res[0] = globalcoord(mat, None, side[0], side[1], side[2]);
            resind[0] = to_i32(i);
            return 1;
        }
    }
    0
}

fn box_normals(
    res: &mut [[Real; 3]],
    resind: &mut [i32],
    dim: usize,
    obj: &CcdObj<'_>,
    vi: &[i32; 3],
    dir: &[Real; 3],
) -> usize {
    let (v1, v2, v3) = (vi[0], vi[1], vi[2]);
    let mat = &obj.mat;

    if dim == 3 {
        let mut c = 0_usize;
        let x = i32::from((v1 & 1) != 0 && (v2 & 1) != 0 && (v3 & 1) != 0)
            - i32::from((v1 & 1) == 0 && (v2 & 1) == 0 && (v3 & 1) == 0);
        let y = i32::from((v1 & 2) != 0 && (v2 & 2) != 0 && (v3 & 2) != 0)
            - i32::from((v1 & 2) == 0 && (v2 & 2) == 0 && (v3 & 2) == 0);
        let z = i32::from((v1 & 4) != 0 && (v2 & 4) != 0 && (v3 & 4) != 0)
            - i32::from((v1 & 4) == 0 && (v2 & 4) == 0 && (v3 & 4) == 0);
        res[0] = globalcoord(mat, None, i32_to_real(x), i32_to_real(y), i32_to_real(z));
        let sgn = x + y + z;
        if x != 0 {
            resind[c] = 0;
            c += 1;
        }
        if y != 0 {
            resind[c] = 2;
            c += 1;
        }
        if z != 0 {
            resind[c] = 4;
            c += 1;
        }
        if sgn == -1 {
            resind[0] += 1;
        }
        return if c == 1 {
            1
        } else {
            box_normals2(res, resind, mat, dir)
        };
    }

    if dim == 2 {
        let mut c = 0_usize;
        let x =
            i32::from((v1 & 1) != 0 && (v2 & 1) != 0) - i32::from((v1 & 1) == 0 && (v2 & 1) == 0);
        let y =
            i32::from((v1 & 2) != 0 && (v2 & 2) != 0) - i32::from((v1 & 2) == 0 && (v2 & 2) == 0);
        let z =
            i32::from((v1 & 4) != 0 && (v2 & 4) != 0) - i32::from((v1 & 4) == 0 && (v2 & 4) == 0);
        if x != 0 {
            res[0] = globalcoord(mat, None, i32_to_real(x), 0.0, 0.0);
            resind[c] = i32::from(x <= 0);
            c += 1;
        }
        if y != 0 {
            res[c] = globalcoord(mat, None, 0.0, i32_to_real(y), 0.0);
            resind[c] = if y > 0 { 2 } else { 3 };
            c += 1;
        }
        if z != 0 {
            res[c] = globalcoord(mat, None, 0.0, 0.0, i32_to_real(z));
            resind[c] = if z > 0 { 4 } else { 5 };
            c += 1;
        }
        return if c == 0 {
            box_normals2(res, resind, mat, dir)
        } else {
            c
        };
    }

    if dim == 1 {
        let x: Real = if (v1 & 1) == 0 { -1.0 } else { 1.0 };
        let y: Real = if (v1 & 2) == 0 { -1.0 } else { 1.0 };
        let z: Real = if (v1 & 4) == 0 { -1.0 } else { 1.0 };
        res[0] = globalcoord(mat, None, x, 0.0, 0.0);
        res[1] = globalcoord(mat, None, 0.0, y, 0.0);
        res[2] = globalcoord(mat, None, 0.0, 0.0, z);
        resind[0] = i32::from(x <= 0.0);
        resind[1] = if y > 0.0 { 2 } else { 3 };
        resind[2] = if z > 0.0 { 4 } else { 5 };
        return 3;
    }

    0
}

fn box_edge_normals(
    res: &mut [[Real; 3]],
    endverts: &mut [[Real; 3]],
    dim: usize,
    obj: &CcdObj<'_>,
    v: &mut [[Real; 3]; 3],
    vi: &[i32; 3],
) -> usize {
    let (v1i, v2i) = (vi[0], vi[1]);
    let mat = &obj.mat;
    let pos = &obj.pos;
    let size = &obj.size;
    let x = if (v1i & 1) == 0 { -size[0] } else { size[0] };
    let y = if (v1i & 2) == 0 { -size[1] } else { size[1] };
    let z = if (v1i & 4) == 0 { -size[2] } else { size[2] };
    v[0] = globalcoord(mat, Some(pos), x, y, z);

    if dim == 2 {
        let x2 = if (v2i & 1) == 0 { -size[0] } else { size[0] };
        let y2 = if (v2i & 2) == 0 { -size[1] } else { size[1] };
        let z2 = if (v2i & 4) == 0 { -size[2] } else { size[2] };
        v[1] = globalcoord(mat, Some(pos), x2, y2, z2);
        endverts[0] = v[1];
        res[0] = sub3(&v[1], &v[0]);
        let _ = normalize3(&mut res[0]);
        return 1;
    }

    if dim == 1 {
        endverts[0] = globalcoord(mat, Some(pos), -x, y, z);
        res[0] = sub3(&endverts[0], &v[0]);
        let _ = normalize3(&mut res[0]);

        endverts[1] = globalcoord(mat, Some(pos), x, -y, z);
        res[1] = sub3(&endverts[1], &v[0]);
        let _ = normalize3(&mut res[1]);

        endverts[2] = globalcoord(mat, Some(pos), x, y, -z);
        res[2] = sub3(&endverts[2], &v[0]);
        let _ = normalize3(&mut res[2]);
        return 3;
    }

    0
}

#[inline]
fn cylinder_edge_normals(res: &mut [[Real; 3]], dim: usize, obj: &CcdObj<'_>) -> usize {
    if dim == 1 || dim == 2 {
        res[0] = [obj.mat[2], obj.mat[5], obj.mat[8]];
        return 1;
    }
    0
}

#[inline]
fn cylinder_edge(res: &mut [[Real; 3]], obj: &CcdObj<'_>, normal: &[Real; 3]) -> usize {
    let radius = obj.size[0];
    let halflen = obj.size[1];

    let axis = [obj.mat[2], obj.mat[5], obj.mat[8]];
    let proj = add_scl3(normal, &axis, -dot3(normal, &axis));
    let n = norm3(&proj);
    if n < MJ_MINVAL {
        return 0;
    }

    let scl = -radius / n;
    let center = add_scl3(&obj.pos, &proj, scl);
    res[0] = add_scl3(&center, &axis, -halflen);
    res[1] = add_scl3(&center, &axis, halflen);
    2
}

fn capsule_edge_normals(
    res: &mut [[Real; 3]],
    endverts: &mut [[Real; 3]],
    obj: &CcdObj<'_>,
    v: &mut [[Real; 3]; 3],
    w: &[Real; 3],
) -> usize {
    let axis = [obj.mat[2], obj.mat[5], obj.mat[8]];
    res[0] = axis;

    let tmp = sub3(w, &obj.pos);
    let pr = dot3(&tmp, &axis);
    let length = obj.size[1];
    v[0] = add_scl3(w, &axis, -pr - length);
    endverts[0] = add_scl3(w, &axis, -pr + length);
    1
}

#[allow(clippy::approx_constant, clippy::excessive_precision)]
fn cylinder_face(res: &mut [[Real; 3]], obj: &CcdObj<'_>, face_idx: i32) -> usize {
    const COS_16: [Real; 16] = [
        1.000_000_000_000_000,
        0.923_879_532_511_287,
        0.707_106_781_186_548,
        0.382_683_432_365_090,
        0.000_000_000_000_000,
        -0.382_683_432_365_090,
        -0.707_106_781_186_547,
        -0.923_879_532_511_287,
        -1.000_000_000_000_000,
        -0.923_879_532_511_287,
        -0.707_106_781_186_548,
        -0.382_683_432_365_090,
        0.000_000_000_000_000,
        0.382_683_432_365_090,
        0.707_106_781_186_547,
        0.923_879_532_511_287,
    ];
    const SIN_16: [Real; 16] = [
        0.000_000_000_000_000,
        0.382_683_432_365_090,
        0.707_106_781_186_547,
        0.923_879_532_511_287,
        1.000_000_000_000_000,
        0.923_879_532_511_287,
        0.707_106_781_186_548,
        0.382_683_432_365_090,
        0.000_000_000_000_000,
        -0.382_683_432_365_090,
        -0.707_106_781_186_547,
        -0.923_879_532_511_287,
        -1.000_000_000_000_000,
        -0.923_879_532_511_287,
        -0.707_106_781_186_548,
        -0.382_683_432_365_090,
    ];

    let sgn: Real = if face_idx == 0 { 1.0 } else { -1.0 };
    for i in 0..16 {
        let x = COS_16[i] * obj.size[0];
        let y = -SIN_16[i] * obj.size[0] * sgn;
        res[i] = globalcoord(&obj.mat, Some(&obj.pos), x, y, sgn * obj.size[1]);
    }
    16
}

fn box_face(res: &mut [[Real; 3]], obj: &CcdObj<'_>, face_idx: i32) -> usize {
    let mat = &obj.mat;
    let pos = Some(&obj.pos);
    let s = &obj.size;

    match face_idx {
        0 => {
            res[0] = globalcoord(mat, pos, s[0], s[1], s[2]);
            res[1] = globalcoord(mat, pos, s[0], s[1], -s[2]);
            res[2] = globalcoord(mat, pos, s[0], -s[1], -s[2]);
            res[3] = globalcoord(mat, pos, s[0], -s[1], s[2]);
            4
        }
        1 => {
            res[0] = globalcoord(mat, pos, -s[0], s[1], -s[2]);
            res[1] = globalcoord(mat, pos, -s[0], s[1], s[2]);
            res[2] = globalcoord(mat, pos, -s[0], -s[1], s[2]);
            res[3] = globalcoord(mat, pos, -s[0], -s[1], -s[2]);
            4
        }
        2 => {
            res[0] = globalcoord(mat, pos, -s[0], s[1], -s[2]);
            res[1] = globalcoord(mat, pos, s[0], s[1], -s[2]);
            res[2] = globalcoord(mat, pos, s[0], s[1], s[2]);
            res[3] = globalcoord(mat, pos, -s[0], s[1], s[2]);
            4
        }
        3 => {
            res[0] = globalcoord(mat, pos, -s[0], -s[1], s[2]);
            res[1] = globalcoord(mat, pos, s[0], -s[1], s[2]);
            res[2] = globalcoord(mat, pos, s[0], -s[1], -s[2]);
            res[3] = globalcoord(mat, pos, -s[0], -s[1], -s[2]);
            4
        }
        4 => {
            res[0] = globalcoord(mat, pos, -s[0], s[1], s[2]);
            res[1] = globalcoord(mat, pos, s[0], s[1], s[2]);
            res[2] = globalcoord(mat, pos, s[0], -s[1], s[2]);
            res[3] = globalcoord(mat, pos, -s[0], -s[1], s[2]);
            4
        }
        5 => {
            res[0] = globalcoord(mat, pos, s[0], s[1], -s[2]);
            res[1] = globalcoord(mat, pos, -s[0], s[1], -s[2]);
            res[2] = globalcoord(mat, pos, -s[0], -s[1], -s[2]);
            res[3] = globalcoord(mat, pos, s[0], -s[1], -s[2]);
            4
        }
        _ => 0,
    }
}

fn mesh_face(res: &mut Vec<[Real; 3]>, obj: &CcdObj<'_>, face_idx: i32) -> usize {
    let fi = idx(face_idx);
    let adr = idx(obj.mesh_polyvertadr[fi]);
    let nvert = idx(obj.mesh_polyvertnum[fi]);
    if res.len() < nvert {
        res.resize(nvert, [0.0; 3]);
    }
    let vert = obj.mesh_vert;
    let polyvert = &obj.mesh_polyvert[adr..adr + nvert];
    for (j, &pvi) in polyvert.iter().rev().enumerate() {
        let vi = 3 * idx(pvi);
        res[j] = globalcoord(
            &obj.mat,
            Some(&obj.pos),
            f32_to_real(vert[vi]),
            f32_to_real(vert[vi + 1]),
            f32_to_real(vert[vi + 2]),
        );
    }
    nvert
}

#[inline]
fn plane_normals(res: &mut [[Real; 3]], resind: &mut [i32], obj: &CcdObj<'_>) -> usize {
    res[0] = [obj.mat[2], obj.mat[5], obj.mat[8]];
    resind[0] = 0;
    1
}

#[inline]
fn plane_face(res: &mut [[Real; 3]], obj: &CcdObj<'_>) -> usize {
    res[0] = obj.pos;
    0
}

fn hfield_normals(
    res: &mut [[Real; 3]],
    resind: &mut [i32],
    dim: usize,
    obj: &CcdObj<'_>,
    vi: &[i32; 3],
) -> usize {
    let prism = &obj.prism;
    let mut top = true;
    let mut bottom = true;
    for &v in vi.iter().take(dim) {
        if !(3..=5).contains(&v) {
            top = false;
        }
        if !(0..=2).contains(&v) {
            bottom = false;
        }
    }
    if top {
        let p3 = [prism[9], prism[10], prism[11]];
        let p4 = [prism[12], prism[13], prism[14]];
        let p5 = [prism[15], prism[16], prism[17]];
        let e1 = sub3(&p4, &p3);
        let e2 = sub3(&p5, &p3);
        let mut local = cross(&e1, &e2);
        let _ = normalize3(&mut local);
        res[0] = globalcoord(&obj.mat, None, local[0], local[1], local[2]);
        resind[0] = 0;
        return 1;
    }
    if bottom {
        res[0] = globalcoord(&obj.mat, None, 0.0, 0.0, -1.0);
        resind[0] = 1;
        return 1;
    }
    0
}

fn hfield_edge_normals(
    res: &mut [[Real; 3]],
    endverts: &mut [[Real; 3]],
    dim: usize,
    obj: &CcdObj<'_>,
    v: &mut [[Real; 3]; 3],
    vi: &[i32; 3],
) -> usize {
    let prism = &obj.prism;
    let v1i = vi[0];
    if !(0..=5).contains(&v1i) {
        return 0;
    }
    let v1u = idx(v1i);
    let base: i32 = if v1i >= 3 { 3 } else { 0 };
    v[0] = globalcoord(
        &obj.mat,
        Some(&obj.pos),
        prism[3 * v1u],
        prism[3 * v1u + 1],
        prism[3 * v1u + 2],
    );
    if dim == 2 {
        let v2i = vi[1];
        if v2i < base || v2i > base + 2 || v2i == v1i {
            return 0;
        }
        let v2u = idx(v2i);
        v[1] = globalcoord(
            &obj.mat,
            Some(&obj.pos),
            prism[3 * v2u],
            prism[3 * v2u + 1],
            prism[3 * v2u + 2],
        );
        endverts[0] = v[1];
        res[0] = sub3(&v[1], &v[0]);
        let _ = normalize3(&mut res[0]);
        return 1;
    }
    if dim == 1 {
        let mut cnt = 0_usize;
        for k in base..(base + 3) {
            if k == v1i {
                continue;
            }
            let ku = idx(k);
            endverts[cnt] = globalcoord(
                &obj.mat,
                Some(&obj.pos),
                prism[3 * ku],
                prism[3 * ku + 1],
                prism[3 * ku + 2],
            );
            res[cnt] = sub3(&endverts[cnt], &v[0]);
            let _ = normalize3(&mut res[cnt]);
            cnt += 1;
        }
        return cnt;
    }
    0
}

fn hfield_face(res: &mut [[Real; 3]], obj: &CcdObj<'_>, ind: i32) -> usize {
    let prism = &obj.prism;
    if ind == 0 {
        res[0] = globalcoord(&obj.mat, Some(&obj.pos), prism[9], prism[10], prism[11]);
        res[1] = globalcoord(&obj.mat, Some(&obj.pos), prism[15], prism[16], prism[17]);
        res[2] = globalcoord(&obj.mat, Some(&obj.pos), prism[12], prism[13], prism[14]);
        return 3;
    }
    if ind == 1 {
        res[0] = globalcoord(&obj.mat, Some(&obj.pos), prism[0], prism[1], prism[2]);
        res[1] = globalcoord(&obj.mat, Some(&obj.pos), prism[3], prism[4], prism[5]);
        res[2] = globalcoord(&obj.mat, Some(&obj.pos), prism[6], prism[7], prism[8]);
        return 3;
    }
    0
}

#[inline]
#[allow(clippy::ptr_arg)]
fn geom_edge_normals(
    res: &mut Vec<[Real; 3]>,
    endverts: &mut Vec<[Real; 3]>,
    dim: usize,
    obj: &CcdObj<'_>,
    triface: &mut [[Real; 3]; 3],
    trifacei: &[i32; 3],
    x: &[Real; 3],
) -> usize {
    if obj.geom_type == (GeomType::Box as i32) {
        box_edge_normals(res, endverts, dim, obj, triface, trifacei)
    } else if obj.geom_type == (GeomType::Mesh as i32) {
        mesh_edge_normals(res, endverts, dim, obj, triface, trifacei)
    } else if obj.geom_type == (GeomType::Hfield as i32) {
        hfield_edge_normals(res, endverts, dim, obj, triface, trifacei)
    } else if obj.geom_type == (GeomType::Cylinder as i32) {
        cylinder_edge_normals(res, dim, obj)
    } else if obj.geom_type == (GeomType::Capsule as i32) {
        capsule_edge_normals(res, endverts, obj, triface, x)
    } else {
        0
    }
}

#[inline]
fn aligned_faces(
    res: &mut [usize; 2],
    v: &[[Real; 3]],
    nv: usize,
    w: &[[Real; 3]],
    nw: usize,
    dir: &[Real; 3],
    face_tol: Real,
) -> bool {
    let mut found = false;
    let mut best = -face_tol;
    let dir_tol = MJ_EDGE_TOL * norm3(dir);
    for (i, vi) in v.iter().enumerate().take(nv) {
        if dot3(vi, dir) >= -dir_tol {
            continue;
        }
        for (j, wj) in w.iter().enumerate().take(nw) {
            if dot3(wj, dir) <= dir_tol {
                continue;
            }
            let tmp = dot3(vi, wj);
            if tmp < best {
                best = tmp;
                res[0] = i;
                res[1] = j;
                found = true;
            }
        }
    }
    found
}

#[inline]
fn aligned_face_edge(
    res: &mut [usize; 2],
    edge: &[[Real; 3]],
    nedge: usize,
    face: &[[Real; 3]],
    nface: usize,
    dir: &[Real; 3],
) -> bool {
    for (i, fi) in face.iter().enumerate().take(nface) {
        if dot3(fi, dir) <= MJ_MINVAL {
            continue;
        }
        for (j, ej) in edge.iter().enumerate().take(nedge) {
            if dot3(ej, fi).abs() < MJ_EDGE_TOL {
                res[0] = j;
                res[1] = i;
                return true;
            }
        }
    }
    false
}

#[inline]
fn simplex_dim(vi: &mut [i32; 3], v: &mut [[Real; 3]; 3]) -> usize {
    if vi[0] != vi[1] {
        return if vi[2] == vi[0] || vi[2] == vi[1] {
            2
        } else {
            3
        };
    }
    if vi[0] != vi[2] {
        vi[1] = vi[2];
        v[1] = v[2];
        return 2;
    }
    1
}

#[inline]
fn inflate(
    nx: usize,
    x1: &mut [[Real; 3]],
    x2: &mut [[Real; 3]],
    dist: &mut [Real],
    margin1: Real,
    margin2: Real,
    normal: Option<&[Real; 3]>,
) {
    if margin1 == 0.0 && margin2 == 0.0 {
        return;
    }
    let n = if let Some(nrm) = normal {
        *nrm
    } else {
        let mut d = sub3(&x2[0], &x1[0]);
        let _ = normalize3(&mut d);
        d
    };
    for i in 0..nx {
        if margin1 != 0.0 {
            x1[i] = add_scl3(&x1[i], &n, margin1);
        }
        if margin2 != 0.0 {
            x2[i] = add_scl3(&x2[i], &n, -margin2);
        }
        if i < dist.len() {
            dist[i] -= margin1 + margin2;
        }
    }
}

fn multicontact_inner(
    sc: &mut GjkScratch,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    x1: &mut [[Real; 3]],
    x2: &mut [[Real; 3]],
    dist: &mut [Real],
    mut normal_out: Option<&mut [Real; 3]>,
    nconmax: usize,
    mut nmeshdegmax: usize,
    mut npolygonmax: usize,
) -> usize {
    let plane_t = GeomType::Plane as i32;
    let mesh_t = GeomType::Mesh as i32;
    let cyl_t = GeomType::Cylinder as i32;
    let box_t = GeomType::Box as i32;
    let cap_t = GeomType::Capsule as i32;
    let hf_t = GeomType::Hfield as i32;

    if x1.is_empty() || x2.is_empty() {
        return 0;
    }
    if (obj1.geom_type != plane_t && obj1.nsupp < 1)
        || (obj2.geom_type != plane_t && obj2.nsupp < 1)
    {
        return 1;
    }
    if obj1.geom_type == mesh_t && obj1.mesh_polynum == 0 {
        return 1;
    }
    if obj2.geom_type == mesh_t && obj2.mesh_polynum == 0 {
        return 1;
    }

    if obj1.geom_type == plane_t || obj2.geom_type == plane_t {
        nmeshdegmax = nmeshdegmax.max(1);
        npolygonmax = npolygonmax.max(1);
    }
    if obj1.geom_type == cyl_t || obj2.geom_type == cyl_t {
        nmeshdegmax = nmeshdegmax.max(2);
        npolygonmax = npolygonmax.max(16);
    }
    if obj1.geom_type == box_t || obj2.geom_type == box_t {
        nmeshdegmax = nmeshdegmax.max(3);
        npolygonmax = npolygonmax.max(4);
    }
    if obj1.geom_type == cap_t || obj2.geom_type == cap_t {
        nmeshdegmax = nmeshdegmax.max(2);
        npolygonmax = npolygonmax.max(2);
    }
    if obj1.geom_type == hf_t || obj2.geom_type == hf_t {
        nmeshdegmax = nmeshdegmax.max(2);
        npolygonmax = npolygonmax.max(3);
    }
    nmeshdegmax = nmeshdegmax.max(1);
    npolygonmax = npolygonmax.max(1);

    let mut triface1i = [0_i32; 3];
    let mut triface2i = [0_i32; 3];
    let mut triface1: [[Real; 3]; 3] = [[0.0; 3]; 3];
    let mut triface2: [[Real; 3]; 3] = [[0.0; 3]; 3];
    let mut nface1 = 3_usize;
    let mut nface2 = 3_usize;

    if obj1.geom_type != plane_t {
        let s1_1 = usize::from(obj1.nsupp > 1);
        let s1_2 = if obj1.nsupp > 2 { 2 } else { 0 };
        triface1i[0] = obj1.suppind[0];
        triface1i[1] = obj1.suppind[s1_1];
        triface1i[2] = obj1.suppind[s1_2];
        triface1[0] = get_supp3(&obj1.suppvert, 0);
        triface1[1] = get_supp3(&obj1.suppvert, s1_1);
        triface1[2] = get_supp3(&obj1.suppvert, s1_2);
        nface1 = simplex_dim(&mut triface1i, &mut triface1);
    }
    if obj2.geom_type != plane_t {
        let s2_1 = usize::from(obj2.nsupp > 1);
        let s2_2 = if obj2.nsupp > 2 { 2 } else { 0 };
        triface2i[0] = obj2.suppind[0];
        triface2i[1] = obj2.suppind[s2_1];
        triface2i[2] = obj2.suppind[s2_2];
        triface2[0] = get_supp3(&obj2.suppvert, 0);
        triface2[1] = get_supp3(&obj2.suppvert, s2_1);
        triface2[2] = get_supp3(&obj2.suppvert, s2_2);
        nface2 = simplex_dim(&mut triface2i, &mut triface2);
    }

    reuse_zero(&mut sc.idx1, nmeshdegmax);
    reuse_zero(&mut sc.idx2, nmeshdegmax);
    reuse_zero(&mut sc.n1, nmeshdegmax);
    reuse_zero(&mut sc.n2, nmeshdegmax);
    reuse_zero(&mut sc.edge, nmeshdegmax);
    reuse_zero(&mut sc.endverts, nmeshdegmax);
    reuse_zero(&mut sc.face1, npolygonmax);
    reuse_zero(&mut sc.face2, npolygonmax);

    let (dir, dir_neg) = if obj1.geom_type == plane_t {
        let dn = [obj1.mat[2], obj1.mat[5], obj1.mat[8]];
        (scl3(&dn, -1.0), dn)
    } else if obj2.geom_type == plane_t {
        let d = [obj2.mat[2], obj2.mat[5], obj2.mat[8]];
        (d, scl3(&d, -1.0))
    } else if let Some(ref nrm) = normal_out {
        let dn = **nrm;
        (scl3(&dn, -1.0), dn)
    } else {
        (sub3(&x2[0], &x1[0]), sub3(&x1[0], &x2[0]))
    };

    let nnorms1 = if obj1.geom_type == box_t {
        box_normals(&mut sc.n1, &mut sc.idx1, nface1, obj1, &triface1i, &dir_neg)
    } else if obj1.geom_type == mesh_t {
        mesh_normals(&mut sc.n1, &mut sc.idx1, nface1, obj1, &triface1i)
    } else if obj1.geom_type == hf_t {
        hfield_normals(&mut sc.n1, &mut sc.idx1, nface1, obj1, &triface1i)
    } else if obj1.geom_type == cyl_t {
        cylinder_normals(&mut sc.n1, &mut sc.idx1, nface1, obj1, &triface1i)
    } else if obj1.geom_type == plane_t {
        plane_normals(&mut sc.n1, &mut sc.idx1, obj1)
    } else {
        0
    };

    let nnorms2 = if obj2.geom_type == box_t {
        box_normals(&mut sc.n2, &mut sc.idx2, nface2, obj2, &triface2i, &dir)
    } else if obj2.geom_type == mesh_t {
        mesh_normals(&mut sc.n2, &mut sc.idx2, nface2, obj2, &triface2i)
    } else if obj2.geom_type == hf_t {
        hfield_normals(&mut sc.n2, &mut sc.idx2, nface2, obj2, &triface2i)
    } else if obj2.geom_type == cyl_t {
        cylinder_normals(&mut sc.n2, &mut sc.idx2, nface2, obj2, &triface2i)
    } else if obj2.geom_type == plane_t {
        plane_normals(&mut sc.n2, &mut sc.idx2, obj2)
    } else {
        0
    };

    let mut res = [0_usize; 2];
    let mut edgecon1 = false;
    let mut edgecon2 = false;
    let face_tol = if obj1.geom_type == plane_t || obj2.geom_type == plane_t {
        0.0
    } else {
        MJ_FACE_TOL
    };
    let af = aligned_faces(&mut res, &sc.n1, nnorms1, &sc.n2, nnorms2, &dir, face_tol);
    if !af {
        let order = if (nface2 < nface1 || nnorms2 == 0) && nface2 < 3 && nnorms1 != 0 {
            [2, 1]
        } else {
            [1, 2]
        };
        for step in order {
            if step == 1 && nface1 < 3 && nnorms2 != 0 {
                let nedge = geom_edge_normals(
                    &mut sc.edge,
                    &mut sc.endverts,
                    nface1,
                    obj1,
                    &mut triface1,
                    &triface1i,
                    &x1[0],
                );
                if aligned_face_edge(&mut res, &sc.edge, nedge, &sc.n2, nnorms2, &dir) {
                    edgecon1 = true;
                    break;
                }
            } else if step == 2 && nface2 < 3 && nnorms1 != 0 {
                let nedge = geom_edge_normals(
                    &mut sc.edge,
                    &mut sc.endverts,
                    nface2,
                    obj2,
                    &mut triface2,
                    &triface2i,
                    &x2[0],
                );
                if aligned_face_edge(&mut res, &sc.edge, nedge, &sc.n1, nnorms1, &dir_neg) {
                    edgecon2 = true;
                    break;
                }
            }
        }
        if !edgecon1 && !edgecon2 {
            return 1;
        }
    }
    let (i, j) = (res[0], res[1]);

    if edgecon1 {
        if obj1.geom_type == cyl_t {
            nface1 = cylinder_edge(&mut sc.face1, obj1, &sc.n2[j]);
            if nface1 == 0 {
                return 1;
            }
        } else {
            sc.face1[0] = triface1[0];
            sc.face1[1] = sc.endverts[i];
            nface1 = 2;
        }
    } else {
        let ind1 = if edgecon2 { sc.idx1[j] } else { sc.idx1[i] };
        if obj1.geom_type == box_t {
            nface1 = box_face(&mut sc.face1, obj1, ind1);
        } else if obj1.geom_type == mesh_t {
            nface1 = mesh_face(&mut sc.face1, obj1, ind1);
        } else if obj1.geom_type == hf_t {
            nface1 = hfield_face(&mut sc.face1, obj1, ind1);
        } else if obj1.geom_type == cyl_t {
            nface1 = cylinder_face(&mut sc.face1, obj1, ind1);
        } else if obj1.geom_type == plane_t {
            nface1 = plane_face(&mut sc.face1, obj1);
        }
    }

    if edgecon2 {
        if obj2.geom_type == cyl_t {
            nface2 = cylinder_edge(&mut sc.face2, obj2, &sc.n1[j]);
            if nface2 == 0 {
                return 1;
            }
        } else {
            sc.face2[0] = triface2[0];
            sc.face2[1] = sc.endverts[i];
            nface2 = 2;
        }
    } else if obj2.geom_type == box_t {
        nface2 = box_face(&mut sc.face2, obj2, sc.idx2[j]);
    } else if obj2.geom_type == mesh_t {
        nface2 = mesh_face(&mut sc.face2, obj2, sc.idx2[j]);
    } else if obj2.geom_type == hf_t {
        nface2 = hfield_face(&mut sc.face2, obj2, sc.idx2[j]);
    } else if obj2.geom_type == cyl_t {
        nface2 = cylinder_face(&mut sc.face2, obj2, sc.idx2[j]);
    } else if obj2.geom_type == plane_t {
        nface2 = plane_face(&mut sc.face2, obj2);
    }

    let margin1 = if has_shape_margin(obj1) && obj1.geom_type != cap_t {
        obj1.margin / 2.0
    } else {
        0.0
    };
    let margin2 = if has_shape_margin(obj2) && obj2.geom_type != cap_t {
        obj2.margin / 2.0
    } else {
        0.0
    };
    let margin = margin1 + margin2;

    let clip_cap = npolygonmax.max(nface1).max(nface2);
    let (nx, normal) = if edgecon1 || obj2.geom_type == plane_t {
        let wit_dir = scl3(&sc.n2[j], -1.0);
        let normal = wit_dir;
        let count = polygon_clip(
            x2,
            x1,
            dist,
            nconmax,
            &sc.face2,
            nface2,
            &sc.face1,
            nface1,
            &sc.n2[j],
            &wit_dir,
            clip_cap,
            margin,
            &mut sc.polygon,
            &mut sc.clipped,
            &mut sc.pn,
        );
        (count, normal)
    } else if edgecon2 || obj1.geom_type == plane_t {
        let ind = if edgecon2 { j } else { i };
        let wit_dir = scl3(&sc.n1[ind], -1.0);
        let normal = sc.n1[ind];
        let count = polygon_clip(
            x1,
            x2,
            dist,
            nconmax,
            &sc.face1,
            nface1,
            &sc.face2,
            nface2,
            &sc.n1[ind],
            &wit_dir,
            clip_cap,
            margin,
            &mut sc.polygon,
            &mut sc.clipped,
            &mut sc.pn,
        );
        (count, normal)
    } else {
        let wit_dir = sc.n2[j];
        let normal = scl3(&sc.n2[j], -1.0);
        let count = polygon_clip(
            x1,
            x2,
            dist,
            nconmax,
            &sc.face1,
            nface1,
            &sc.face2,
            nface2,
            &sc.n1[i],
            &wit_dir,
            clip_cap,
            margin,
            &mut sc.polygon,
            &mut sc.clipped,
            &mut sc.pn,
        );
        (count, normal)
    };

    if nx > 0 {
        inflate(nx, x1, x2, dist, margin1, margin2, Some(&normal));
        if let Some(ref mut out) = normal_out {
            **out = normal;
        }
        return nx;
    }
    1
}

// ----------------------------------------- Public Entry Points -----------------------------------

fn epa_buffer_size(iterations: usize) -> usize {
    let maxfaces = 6 * iterations;
    let maxedges = 24 + iterations.saturating_sub(35);
    let off_faces = align8(core::mem::size_of::<Vertex>() * (5 + iterations));
    let off_map = off_faces + align8(core::mem::size_of::<Face>() * maxfaces);
    let off_indices = off_map + align8(core::mem::size_of::<usize>() * maxfaces);
    let off_edges = off_indices + align8(core::mem::size_of::<i32>() * maxedges);
    off_edges + align8(core::mem::size_of::<i32>() * maxedges)
}

/// Byte size of the equivalent C scratch buffer required by [`ccd`] (`mjc_ccdSize`).
#[must_use]
pub fn ccd_size(npolygonmax: usize, nmeshdegmax: usize, iterations: usize) -> usize {
    let epa_size = epa_buffer_size(iterations);
    let npoly = npolygonmax.max(16);
    let ndeg = nmeshdegmax.max(3);
    let real_sz = core::mem::size_of::<Real>();
    let int_sz = core::mem::size_of::<i32>();
    let multiccd_size = align8(real_sz * 3 * 2 * npoly)
        + align8(real_sz * 3 * 2 * npoly)
        + align8(real_sz * 3 * npoly)
        + align8(real_sz * npoly)
        + align8(int_sz * ndeg)
        + align8(int_sz * ndeg)
        + align8(real_sz * 3 * ndeg)
        + align8(real_sz * 3 * ndeg)
        + align8(real_sz * 3 * ndeg)
        + align8(real_sz * 3 * ndeg)
        + align8(real_sz * 3 * npoly)
        + align8(real_sz * 3 * npoly);
    epa_size.max(multiccd_size)
}

/// Compute multiple contacts via polygon clipping from GJK/EPA support vertices, assuming 1 initial
/// contact in `x1[0]` and `x2[0]` (`mjc_multicontact`).
pub fn multicontact(
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    x1: &mut [[Real; 3]],
    x2: &mut [[Real; 3]],
    dist: &mut [Real],
    nconmax: usize,
    nmeshdegmax: usize,
    npolygonmax: usize,
) -> usize {
    with_gjk_scratch(|sc| {
        multicontact_inner(
            sc,
            obj1,
            obj2,
            x1,
            x2,
            dist,
            None,
            nconmax,
            nmeshdegmax,
            npolygonmax,
        )
    })
}

/// Run general convex collision detection (GJK + EPA + optional `MultiCCD`), returning positive
/// signed distance when separated or negative signed distance when penetrating (`mjc_ccd`).
pub fn ccd(
    config: &CcdConfig,
    status: &mut CcdStatus,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
) -> Real {
    status.x1[0] = obj1.center();
    status.x2[0] = obj2.center();
    status.normal = [0.0; 3];
    status.gjk_iterations = 0;
    status.epa_iterations = 0;
    status.epa_status = EpaStatus::NoContact;
    status.tolerance = config.tolerance;
    status.max_iterations = config.max_iterations;
    status.max_contacts = config.max_contacts.min(MJ_MAXCONPAIR);
    status.dist_cutoff = config.dist_cutoff;

    let sphere_t = GeomType::Sphere as i32;
    let cap_t = GeomType::Capsule as i32;

    if obj1.geom_type == sphere_t
        || obj2.geom_type == sphere_t
        || obj1.geom_type == cap_t
        || obj2.geom_type == cap_t
        || (has_shape_margin(obj1)
            && has_shape_margin(obj2)
            && (obj1.margin > 0.0 || obj2.margin > 0.0))
    {
        let support1 = obj1.support_kind;
        let support2 = obj2.support_kind;
        let mut full_margin1: Real = 0.0;
        let mut full_margin2: Real = 0.0;
        let margin1 = obj1.margin;
        let margin2 = obj2.margin;

        if has_shape_margin(obj1) {
            full_margin1 = margin1 / 2.0;
            obj1.margin = 0.0;
        }
        if obj1.geom_type == sphere_t {
            full_margin1 += obj1.size[0];
            obj1.support_kind = SupportKind::Point;
        } else if obj1.geom_type == cap_t {
            full_margin1 += obj1.size[0];
            obj1.support_kind = SupportKind::Line;
        }

        if has_shape_margin(obj2) {
            full_margin2 = margin2 / 2.0;
            obj2.margin = 0.0;
        }
        if obj2.geom_type == sphere_t {
            full_margin2 += obj2.size[0];
            obj2.support_kind = SupportKind::Point;
        } else if obj2.geom_type == cap_t {
            full_margin2 += obj2.size[0];
            obj2.support_kind = SupportKind::Line;
        }

        status.dist_cutoff += full_margin1 + full_margin2;
        gjk_impl(status, obj1, obj2);
        status.dist_cutoff = config.dist_cutoff;

        obj1.margin = margin1;
        obj2.margin = margin2;
        obj1.support_kind = support1;
        obj2.support_kind = support2;

        if status.dist[0] > status.tolerance {
            status.normal = sub3(&status.x2[0], &status.x1[0]);
            let _ = normalize3(&mut status.normal);
            let nrm = status.normal;
            inflate(
                status.nx,
                &mut status.x1,
                &mut status.x2,
                &mut status.dist,
                full_margin1,
                full_margin2,
                Some(&nrm),
            );
            if status.dist[0] > status.dist_cutoff {
                status.dist[0] = MJ_MAX_LIMIT;
            } else if config.max_contacts > 1 && status.dist[0] < 0.0 && obj1.nsupp > 0 {
                status.nx = with_gjk_scratch(|sc| {
                    multicontact_inner(
                        sc,
                        obj1,
                        obj2,
                        &mut status.x1,
                        &mut status.x2,
                        &mut status.dist,
                        Some(&mut status.normal),
                        status.max_contacts,
                        config.nmeshdegmax,
                        config.npolygonmax,
                    )
                });
                let mut min_dist = status.dist[0];
                for &d in status.dist.iter().take(status.nx).skip(1) {
                    if d < min_dist {
                        min_dist = d;
                    }
                }
                return min_dist;
            }
            return status.dist[0];
        }

        if config.max_contacts == 0 {
            status.nx = 0;
            status.dist[0] = 0.0;
            return 0.0;
        }

        status.gjk_iterations = 0;
        status.x1[0] = obj1.center();
        status.x2[0] = obj2.center();
    }

    gjk_impl(status, obj1, obj2);

    if config.max_contacts == 0 {
        return status.dist[0];
    }

    if status.dist[0] <= config.tolerance && obj1.nsupp > 1 && !status.separated {
        let gjk_dist = status.dist[0];
        status.dist[0] = 0.0;
        with_gjk_scratch(|sc| {
            sc.polytope.reset(config.max_iterations);

            let ret = if obj1.nsupp == 2 {
                polytope2(&mut sc.polytope, status, obj1, obj2)
            } else if obj1.nsupp == 3 {
                polytope3(&mut sc.polytope, status, obj1, obj2, true)
            } else {
                polytope4(&mut sc.polytope, status, obj1, obj2)
            };
            status.epa_status = ret;

            if ret == EpaStatus::Success {
                let face = epa(status, &mut sc.polytope, obj1, obj2);

                if config.max_contacts > 1 && face.is_some() {
                    status.nx = multicontact_inner(
                        sc,
                        obj1,
                        obj2,
                        &mut status.x1,
                        &mut status.x2,
                        &mut status.dist,
                        Some(&mut status.normal),
                        status.max_contacts,
                        config.nmeshdegmax,
                        config.npolygonmax,
                    );
                }

                if face.is_none()
                    && config.dist_cutoff > 0.0
                    && status.epa_status == EpaStatus::NoContact
                {
                    status.nx = 1;
                    status.dist[0] = gjk_dist;
                }
            }
        });
    }

    let mut min_dist = status.dist[0];
    for &d in status.dist.iter().take(status.nx).skip(1) {
        if d < min_dist {
            min_dist = d;
        }
    }
    min_dist
}

/// Run warm-started GJK distance query without EPA, returning positive distance or `0` when
/// penetrating (`mjc_gjk`).
pub fn gjk(
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    x1: &mut [Real; 3],
    x2: &mut [Real; 3],
    dist_cutoff: Real,
    tolerance: Real,
    max_iterations: usize,
) -> Real {
    let mut status = CcdStatus {
        max_iterations,
        tolerance,
        dist_cutoff,
        ..CcdStatus::default()
    };
    status.x1[0] = *x1;
    status.x2[0] = *x2;

    gjk_impl(&mut status, obj1, obj2);
    *x1 = status.x1[0];
    *x2 = status.x2[0];
    status.dist[0]
}

#[cfg(test)]
mod tests {
    use mujoco_types::{GeomType, MjData, MjModel, MjModelSizes, Real};

    use super::super::convex::init_ccd_obj;
    use super::*;

    fn make_two_geom_model(
        t1: GeomType,
        s1: [Real; 3],
        p1: [Real; 3],
        t2: GeomType,
        s2: [Real; 3],
        p2: [Real; 3],
    ) -> (MjModel, MjData) {
        let sizes = MjModelSizes {
            nbody: 1,
            ngeom: 2,
            narena: 4096,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("valid model");
        model.body_mocapid[0] = -1;
        model.body_treeid[0] = -1;
        model.geom_type[0] = t1 as i32;
        model.geom_dataid[0] = -1;
        model.geom_size[0..3].copy_from_slice(&s1);
        model.geom_type[1] = t2 as i32;
        model.geom_dataid[1] = -1;
        model.geom_size[3..6].copy_from_slice(&s2);

        let mut data = MjData::new(&model);
        let eye: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        data.geom_xpos[0..3].copy_from_slice(&p1);
        data.geom_xmat[0..9].copy_from_slice(&eye);
        data.geom_xpos[3..6].copy_from_slice(&p2);
        data.geom_xmat[9..18].copy_from_slice(&eye);
        (model, data)
    }

    #[test]
    fn sphere_sphere_dist_cutoff_and_penetration() {
        let (model, data) = make_two_geom_model(
            GeomType::Sphere,
            [1.0, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
            GeomType::Sphere,
            [1.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
        );
        let mut obj1 = init_ccd_obj(&model, Some(&data), 0, 0.0);
        let mut obj2 = init_ccd_obj(&model, Some(&data), 1, 0.0);

        let cfg_dist = CcdConfig {
            max_iterations: 1000,
            tolerance: 1e-6,
            max_contacts: 0,
            dist_cutoff: MJ_MAX_LIMIT,
            npolygonmax: 0,
            nmeshdegmax: 0,
        };
        let mut status = CcdStatus::default();
        let d = ccd(&cfg_dist, &mut status, &mut obj1, &mut obj2);
        assert!((d - 1.0).abs() < 1e-6);
        assert!((status.x1[0][0] - (-0.5)).abs() < 1e-6);
        assert!((status.x2[0][0] - 0.5).abs() < 1e-6);

        let cfg_cut = CcdConfig {
            dist_cutoff: 0.999_999,
            ..cfg_dist
        };
        let d_cut = ccd(&cfg_cut, &mut status, &mut obj1, &mut obj2);
        assert_eq!(d_cut, MJ_MAX_LIMIT);

        // Intersecting spheres.
        let (m2, d2) = make_two_geom_model(
            GeomType::Sphere,
            [3.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            GeomType::Sphere,
            [3.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        );
        let mut s1 = init_ccd_obj(&m2, Some(&d2), 0, 0.0);
        let mut s2 = init_ccd_obj(&m2, Some(&d2), 1, 0.0);
        let cfg_pen = CcdConfig {
            max_iterations: 1000,
            tolerance: 1e-6,
            max_contacts: 1,
            dist_cutoff: 0.0,
            npolygonmax: 0,
            nmeshdegmax: 0,
        };
        let pen = ccd(&cfg_pen, &mut status, &mut s1, &mut s2);
        assert!((pen - (-2.0)).abs() < 1e-6);
        assert_eq!(status.nx, 1);
        assert!((status.normal[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn box_box_multiccd_and_touching() {
        let (model, data) = make_two_geom_model(
            GeomType::Box,
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 1.9],
            GeomType::Box,
            [10.0, 10.0, 1.0],
            [0.0, 0.0, 0.0],
        );
        let mut obj1 = init_ccd_obj(&model, Some(&data), 0, 0.0);
        let mut obj2 = init_ccd_obj(&model, Some(&data), 1, 0.0);
        let cfg = CcdConfig {
            max_iterations: 1000,
            tolerance: 1e-6,
            max_contacts: 8,
            dist_cutoff: 0.0,
            npolygonmax: 0,
            nmeshdegmax: 0,
        };
        let mut status = CcdStatus::default();
        let dist = ccd(&cfg, &mut status, &mut obj1, &mut obj2);
        assert!((dist - (-0.1)).abs() < 1e-6);
        assert_eq!(status.nx, 4);
        assert!((status.normal[2] - (-1.0)).abs() < 1e-6);

        // Touching boxes produce zero contacts and EpaStatus::NoContact.
        let (mt, dt) = make_two_geom_model(
            GeomType::Box,
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 1.85],
            GeomType::Box,
            [1.0, 1.0, 1.0],
            [0.0, 2.0, 1.85],
        );
        let mut t1 = init_ccd_obj(&mt, Some(&dt), 0, 0.0);
        let mut t2 = init_ccd_obj(&mt, Some(&dt), 1, 0.0);
        let cfg_t = CcdConfig {
            max_contacts: 1,
            ..cfg
        };
        let dist_t = ccd(&cfg_t, &mut status, &mut t1, &mut t2);
        assert!(dist_t >= 0.0);
        assert_eq!(status.epa_status, EpaStatus::NoContact);
    }

    #[test]
    fn warm_started_gjk_and_ccd_size_work() {
        assert!(ccd_size(0, 0, 35) > 0);
        let (model, data) = make_two_geom_model(
            GeomType::Box,
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0],
            GeomType::Box,
            [0.5, 0.5, 0.5],
            [2.0, 0.0, 0.0],
        );
        let mut o1 = init_ccd_obj(&model, Some(&data), 0, 0.0);
        let mut o2 = init_ccd_obj(&model, Some(&data), 1, 0.0);
        let mut x1 = o1.pos;
        let mut x2 = o2.pos;
        let d = gjk(&mut o1, &mut o2, &mut x1, &mut x2, MJ_MAX_LIMIT, 1e-6, 35);
        assert!((d - 1.0).abs() < 1e-6);
    }
}

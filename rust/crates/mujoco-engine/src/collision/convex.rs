// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Convex narrowphase collision wrappers, support/center dispatch on [`CcdObj`], contact normal
//! refinement, directed Hausdorff enclosure queries, and heightfield subgrid/prism helpers
//! (`src/engine/engine_collision_convex.c` and `src/engine/engine_collision_nonconvex.c` port).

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

use mujoco_types::{
    DisableFlags, GeomType, MJ_MAXCONPAIR, MJ_MAXVAL, MJ_MINVAL, MjData, MjModel, MjPreContact,
    Real, i32_to_real,
};

use crate::core_util::model_disabled;
use crate::math::{
    add_scl3, add_to_scl3, add_to3, add3, dist3, dot3, mju_max, mju_min, mul_mat_mat3,
    mul_mat_t_mat3, mul_mat_t_vec3, mul_mat_vec3, norm, norm3, normalize3, scl3, sub_from3, sub3,
    transpose,
};
use crate::spatial::{axis_angle_2_quat, cross, mul_quat, quat_2_mat, try_make_frame};

use super::gjk::{CcdConfig, CcdStatus, ccd};

/// Minimum number of mesh vertices required to use hill-climbing support (`mjMESH_HILLCLIMB_MIN`).
pub const MJ_MESH_HILLCLIMB_MIN: i32 = 10;

const MJ_MINVAL2: Real = MJ_MINVAL * MJ_MINVAL;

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
const fn slice3(buf: &[Real], base: usize) -> [Real; 3] {
    [buf[base], buf[base + 1], buf[base + 2]]
}

#[inline]
const fn slice4(buf: &[Real], base: usize) -> [Real; 4] {
    [buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]
}

#[inline]
const fn slice9(buf: &[Real], base: usize) -> [Real; 9] {
    [
        buf[base],
        buf[base + 1],
        buf[base + 2],
        buf[base + 3],
        buf[base + 4],
        buf[base + 5],
        buf[base + 6],
        buf[base + 7],
        buf[base + 8],
    ]
}

#[inline]
fn tail_from<T>(slice: &[T], start_i32: i32, stride: usize) -> &[T] {
    usize::try_from(start_i32)
        .ok()
        .and_then(|s| s.checked_mul(stride))
        .and_then(|off| slice.get(off..))
        .unwrap_or(&[])
}

/// Safe dispatch tag replacing the `center` function pointer on `mjCCDObj`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CenterKind {
    /// Standard MuJoCo center evaluation ([`center`]).
    #[default]
    Default,
}

/// Safe dispatch tag replacing the `support` function pointer on `mjCCDObj`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SupportKind {
    /// No support function configured (`support == NULL`).
    #[default]
    None,
    /// Zero-radius point at `pos` (`mjc_pointSupport`).
    Point,
    /// Sphere of radius `size[0]` (`mjc_sphereSupport`).
    Sphere,
    /// Zero-radius capsule centerline segment (`mjc_lineSupport`).
    Line,
    /// Capsule with radius `size[0]` and half-length `size[1]` (`mjc_capsuleSupport`).
    Capsule,
    /// Ellipsoid with semi-axes `size[0..3]` (`mjc_ellipsoidSupport`).
    Ellipsoid,
    /// Cylinder with radius `size[0]` and half-length `size[1]` (`mjc_cylinderSupport`).
    Cylinder,
    /// Box with half-extents `size[0..3]` (`mjc_boxSupport`).
    Box,
    /// Convex mesh exhaustive vertex scan (`mjc_meshSupport`).
    Mesh,
    /// Convex mesh 4-wide SoA hill-climbing scan (`mjc_hillclimbSupport`).
    MeshHillclimb,
    /// Heightfield triangular prism piece (`mjc_prismSupport`).
    Prism,
    /// Deformable flex element or vertex (`mjc_flexSupport`).
    Flex,
}

/// Convex collision detection object (`mjCCDObj`) with safe references and enum dispatch.
#[derive(Clone, Debug)]
pub struct CcdObj<'a> {
    /// Reference to the compiled physics model.
    pub model: &'a MjModel,
    /// Optional reference to simulation state data (`None` for pose-overridden queries).
    pub data: Option<&'a MjData>,
    /// Geom index (`-1` for site or flex).
    pub geom: i32,
    /// Site index (`-1` for geom or flex).
    pub site: i32,
    /// Geom shape type code (`mjtGeom`).
    pub geom_type: i32,
    /// Shape dimension parameters (`geom_size`, `site_size`, or `hfield_size`).
    pub size: [Real; 4],
    /// World-frame (or query-frame) object position.
    pub pos: [Real; 3],
    /// World-frame (or query-frame) 3x3 row-major rotation matrix.
    pub mat: [Real; 9],
    /// Most recent discrete vertex index selected by `support`.
    pub vertindex: i32,
    /// Cached convex-hull local vertex index for mesh hill-climbing warm-start.
    pub meshindex: i32,
    /// Flex index (`-1` when not a flex object).
    pub flex: i32,
    /// Flex element index (`-1` when not a flex element).
    pub elem: i32,
    /// Flex vertex index (`-1` when not a flex vertex).
    pub vert: i32,
    /// Collision margin carried by this object.
    pub margin: Real,
    /// Auxiliary rotation quaternion initialized to `[1, 0, 0, 0]`.
    pub rotate: [Real; 4],
    /// Simplex support vertices in world coordinates (up to 4 vertices x 3).
    pub suppvert: [Real; 12],
    /// Simplex discrete vertex indices (up to 4 vertices).
    pub suppind: [i32; 4],
    /// Number of active simplex support vertices (`0..=4`).
    pub nsupp: i32,
    /// Heightfield triangular prism vertices in local heightfield coordinates (6 vertices x 3).
    pub prism: [Real; 18],
    /// Encoded heightfield prism identifier (`-1` if uninitialized).
    pub prism_id: i32,
    /// Active support function dispatch variant.
    pub support_kind: SupportKind,
    /// Active center function dispatch variant.
    pub center_kind: CenterKind,

    pub(crate) mesh_nvert: usize,
    pub(crate) mesh_polynum: usize,
    pub(crate) mesh_vert: &'a [f32],
    pub(crate) mesh_mpolymapadr: &'a [i32],
    pub(crate) mesh_mpolymapnum: &'a [i32],
    pub(crate) mesh_polymap: &'a [i32],
    pub(crate) mesh_polyvertadr: &'a [i32],
    pub(crate) mesh_polyvertnum: &'a [i32],
    pub(crate) mesh_polyvert: &'a [i32],
    pub(crate) mesh_polynormal: &'a [Real],
    pub(crate) mesh_graph: &'a [i32],
    pub(crate) mesh_extrema: &'a [i32],
    pub(crate) mesh_hullblk: &'a [i32],
    pub(crate) mesh_hulledge_vert: &'a [f32],
    pub(crate) mesh_hulledge_id: &'a [i32],

    pub(crate) hfield_data: &'a [f32],
    pub(crate) hfield_nrow: i32,
    pub(crate) hfield_ncol: i32,

    pub(crate) flex_elem: &'a [i32],
    pub(crate) flex_aabb: &'a [Real],
    pub(crate) flex_vert_xpos: &'a [Real],
}

impl CcdObj<'_> {
    /// Evaluate the object center in world (or query) coordinates (`obj->center`).
    #[inline]
    #[must_use]
    pub fn center(&self) -> [Real; 3] {
        match self.center_kind {
            CenterKind::Default => center(self),
        }
    }

    /// Evaluate the support point furthest along unit direction `dir` (`obj->support`).
    #[inline]
    pub fn support(&mut self, dir: &[Real; 3]) -> [Real; 3] {
        match self.support_kind {
            SupportKind::None => [0.0; 3],
            SupportKind::Point => point_support(self, dir),
            SupportKind::Sphere => sphere_support(self, dir),
            SupportKind::Line => line_support(self, dir),
            SupportKind::Capsule => capsule_support(self, dir),
            SupportKind::Ellipsoid => ellipsoid_support(self, dir),
            SupportKind::Cylinder => cylinder_support(self, dir),
            SupportKind::Box => box_support(self, dir),
            SupportKind::Mesh => mesh_support(self, dir),
            SupportKind::MeshHillclimb => hillclimb_support(self, dir),
            SupportKind::Prism => prism_support(self, dir),
            SupportKind::Flex => flex_support(self, dir),
        }
    }

    /// Override support dispatch to [`point_support`] while preserving `geom_type`.
    #[inline]
    pub fn set_point_support(&mut self) {
        self.support_kind = SupportKind::Point;
    }

    /// Override support dispatch to [`line_support`] while preserving `geom_type`.
    #[inline]
    pub fn set_line_support(&mut self) {
        self.support_kind = SupportKind::Line;
    }

    /// Populate `self.prism` and `self.prism_id` for heightfield triangular prism `prism_id`
    /// (`mjc_initHFieldPrism`).
    pub fn init_hfield_prism(&mut self, prism_id: i32) {
        let nr = self.hfield_nrow - 1;
        let nc = self.hfield_ncol - 1;
        let (r, c, tri) = hfield_prism_coords(prism_id, nc);
        let dx = (2.0 * self.size[0]) / i32_to_real(nc);
        let dy = (2.0 * self.size[1]) / i32_to_real(nr);
        let hdata = self.hfield_data;

        // Counter-clockwise top triangle vertices in grid (col, row) coordinates.
        let gc = [c, c + tri, c + 1];
        let gr = [r + 1 - tri, r, r + 1];

        let stride = idx(nc + 1);
        for k in 0..3 {
            let x = dx * i32_to_real(gc[k]) - self.size[0];
            let y = dy * i32_to_real(gr[k]) - self.size[1];
            let h_idx = idx(gr[k]) * stride + idx(gc[k]);
            let z = f32_to_real(hdata[h_idx]) * self.size[2];
            self.prism[3 * k] = x;
            self.prism[3 * (3 + k)] = x;
            self.prism[3 * k + 1] = y;
            self.prism[3 * (3 + k) + 1] = y;
            self.prism[3 * k + 2] = -self.size[3];
            self.prism[3 * (3 + k) + 2] = z;
        }
        self.prism_id = prism_id;
    }

    /// Configure flex element or vertex indices and slice offsets on `self` (`mjc_setCCDObjFlex`).
    pub fn init_flex_elem(&mut self, flex: i32, elem: i32, vert: i32) {
        self.flex = flex;
        self.elem = elem;
        self.vert = vert;
        if flex >= 0 {
            let f = idx(flex);
            let vadr = self.model.flex_vertadr[f];
            self.flex_vert_xpos = match self.data {
                Some(d) => tail_from(&d.flexvert_xpos, vadr, 3),
                None => &[],
            };
            if elem >= 0 {
                let dim = idx(self.model.flex_dim[f]);
                let eglobal = self.model.flex_elemadr[f] + elem;
                self.flex_aabb = match self.data {
                    Some(d) => tail_from(&d.flexelem_aabb, eglobal, 6),
                    None => &[],
                };
                let edata_start = idx(self.model.flex_elemdataadr[f]) + idx(elem) * (dim + 1);
                self.flex_elem = self.model.flex_elem.get(edata_start..).unwrap_or(&[]);
            }
        }
    }
}

// ------------------------------------ Support & Center helpers -----------------------------------

#[inline]
fn local_to_global(mat: &[Real; 9], dir: &[Real; 3], pos: &[Real; 3]) -> [Real; 3] {
    let mut res = mul_mat_vec3(mat, dir);
    res[0] += pos[0];
    res[1] += pos[1];
    res[2] += pos[2];
    res
}

#[inline]
fn dot3f(a: &[Real; 3], b: &[f32]) -> Real {
    a[0] * f32_to_real(b[0]) + a[1] * f32_to_real(b[1]) + a[2] * f32_to_real(b[2])
}

/// Center function for convex collision algorithms (`mjc_center`).
#[must_use]
pub fn center(obj: &CcdObj<'_>) -> [Real; 3] {
    if obj.geom_type == (GeomType::Hfield as i32) {
        let mut lcen: [Real; 3] = [0.0; 3];
        for i in 0..6 {
            let p = [obj.prism[3 * i], obj.prism[3 * i + 1], obj.prism[3 * i + 2]];
            add_to3(&mut lcen, &p);
        }
        lcen = scl3(&lcen, 1.0 / 6.0);
        let mut res = mul_mat_vec3(&obj.mat, &lcen);
        add_to3(&mut res, &obj.pos);
        return res;
    }

    if obj.geom >= 0 || obj.site >= 0 {
        return obj.pos;
    }

    if obj.elem >= 0 {
        return slice3(obj.flex_aabb, 0);
    }

    if obj.flex >= 0 {
        return slice3(obj.flex_vert_xpos, 3 * idx(obj.vert));
    }

    obj.pos
}

/// Support function for a point at `obj.pos` (`mjc_pointSupport`).
#[inline]
pub fn point_support(obj: &mut CcdObj<'_>, _dir: &[Real; 3]) -> [Real; 3] {
    obj.pos
}

#[inline]
fn sphere_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let radius = obj.size[0];
    [
        radius * dir[0] + obj.pos[0],
        radius * dir[1] + obj.pos[1],
        radius * dir[2] + obj.pos[2],
    ]
}

/// Support function for a zero-radius capsule centerline segment (`mjc_lineSupport`).
#[inline]
pub fn line_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let mat = &obj.mat;
    let pos = &obj.pos;
    let length = obj.size[1];

    let dot = mat[2] * dir[0] + mat[5] * dir[1] + mat[8] * dir[2];
    let scl = if dot >= 0.0 { length } else { -length };

    [
        mat[2] * scl + pos[0],
        mat[5] * scl + pos[1],
        mat[8] * scl + pos[2],
    ]
}

#[inline]
fn capsule_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let radius = obj.size[0];
    let length = obj.size[1];

    let local_dir = mul_mat_t_vec3(&obj.mat, dir);
    let mut local_supp = [
        local_dir[0] * radius,
        local_dir[1] * radius,
        local_dir[2] * radius,
    ];
    local_supp[2] += if local_dir[2] >= 0.0 { length } else { -length };

    local_to_global(&obj.mat, &local_supp, &obj.pos)
}

fn ellipsoid_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let size = &obj.size;
    let local_dir = mul_mat_t_vec3(&obj.mat, dir);

    let mut local_supp = [
        local_dir[0] * size[0],
        local_dir[1] * size[1],
        local_dir[2] * size[2],
    ];
    let norm2 = local_supp[0] * local_supp[0]
        + local_supp[1] * local_supp[1]
        + local_supp[2] * local_supp[2];

    if norm2 < MJ_MINVAL2 {
        return [
            obj.mat[0] * size[0] + obj.pos[0],
            obj.mat[3] * size[0] + obj.pos[1],
            obj.mat[6] * size[0] + obj.pos[2],
        ];
    }

    let norm_inv = 1.0 / norm2.sqrt();
    local_supp[0] *= norm_inv * size[0];
    local_supp[1] *= norm_inv * size[1];
    local_supp[2] *= norm_inv * size[2];

    local_to_global(&obj.mat, &local_supp, &obj.pos)
}

fn cylinder_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let local_dir = mul_mat_t_vec3(&obj.mat, dir);
    let n2 = local_dir[0] * local_dir[0] + local_dir[1] * local_dir[1];
    let scl = if n2 >= MJ_MINVAL2 {
        obj.size[0] / n2.sqrt()
    } else {
        0.0
    };
    let local_supp = [
        scl * local_dir[0],
        scl * local_dir[1],
        if local_dir[2] >= 0.0 {
            obj.size[1]
        } else {
            -obj.size[1]
        },
    ];
    obj.vertindex = i32::from(local_dir[2] < 0.0);

    local_to_global(&obj.mat, &local_supp, &obj.pos)
}

fn box_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let local_dir = mul_mat_t_vec3(&obj.mat, dir);
    let local_supp = [
        if local_dir[0] >= 0.0 {
            obj.size[0]
        } else {
            -obj.size[0]
        },
        if local_dir[1] >= 0.0 {
            obj.size[1]
        } else {
            -obj.size[1]
        },
        if local_dir[2] >= 0.0 {
            obj.size[2]
        } else {
            -obj.size[2]
        },
    ];

    let mut vi = i32::from(local_supp[0] > 0.0);
    if local_supp[1] > 0.0 {
        vi |= 2;
    }
    if local_supp[2] > 0.0 {
        vi |= 4;
    }
    obj.vertindex = vi;

    local_to_global(&obj.mat, &local_supp, &obj.pos)
}

/// Replace an interior coplanar-polygon vertex with the polygon outline vertex furthest along
/// `local_dir` (`meshOutlineSupport`).
fn mesh_outline_support(obj: &CcdObj<'_>, local_dir: &[Real; 3], vertid: usize) -> usize {
    if obj.mesh_polynum == 0 || obj.mesh_mpolymapnum[vertid] != 1 {
        return vertid;
    }
    let poly = idx(obj.mesh_polymap[idx(obj.mesh_mpolymapadr[vertid])]);
    let out_adr = idx(obj.mesh_polyvertadr[poly]);
    let noutline = idx(obj.mesh_polyvertnum[poly]);
    let outline = &obj.mesh_polyvert[out_adr..out_adr + noutline];
    let verts = obj.mesh_vert;

    let mut best = vertid;
    let mut max = f32_to_real(-f32::MAX);
    for &ov_i32 in outline {
        let ov = idx(ov_i32);
        if ov == vertid {
            return vertid;
        }
        let vdot = dot3f(local_dir, &verts[3 * ov..3 * ov + 3]);
        if vdot > max {
            max = vdot;
            best = ov;
        }
    }
    best
}

fn mesh_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let verts = obj.mesh_vert;
    let nverts = obj.mesh_nvert;

    let local_dir = mul_mat_t_vec3(&obj.mat, dir);
    let mut max = f32_to_real(-f32::MAX);
    let mut imax = 0_usize;

    if obj.vertindex >= 0 {
        imax = idx(obj.vertindex);
        max = dot3f(&local_dir, &verts[3 * imax..3 * imax + 3]);
    }

    for i in 0..nverts {
        let vdot = dot3f(&local_dir, &verts[3 * i..3 * i + 3]);
        if vdot > max {
            max = vdot;
            imax = i;
        }
    }

    imax = mesh_outline_support(obj, &local_dir, imax);
    obj.vertindex = to_i32(imax);

    let local_v = [
        f32_to_real(verts[3 * imax]),
        f32_to_real(verts[3 * imax + 1]),
        f32_to_real(verts[3 * imax + 2]),
    ];
    local_to_global(&obj.mat, &local_v, &obj.pos)
}

fn hillclimb_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let numvert = idx(obj.mesh_graph[0]);
    let vert_globalid = &obj.mesh_graph[2 + numvert..2 + 2 * numvert];
    let verts = obj.mesh_vert;
    let hullblk = obj.mesh_hullblk;
    let edgevert = obj.mesh_hulledge_vert;
    let edgeid = obj.mesh_hulledge_id;

    let local_dir = mul_mat_t_vec3(&obj.mat, dir);

    let thresh: Real = 0.4;
    let cx = idx(i32::from(local_dir[0] > thresh) - i32::from(local_dir[0] < -thresh) + 1);
    let cy = idx(i32::from(local_dir[1] > thresh) - i32::from(local_dir[1] < -thresh) + 1);
    let cz = idx(i32::from(local_dir[2] > thresh) - i32::from(local_dir[2] < -thresh) + 1);
    let grid_idx = idx(obj.mesh_extrema[cx * 9 + cy * 3 + cz]);

    let mut imax = if obj.meshindex >= 0 {
        idx(obj.meshindex)
    } else {
        grid_idx
    };
    let gid0 = idx(vert_globalid[imax]);
    let mut max = dot3f(&local_dir, &verts[3 * gid0..3 * gid0 + 3]);
    if grid_idx != imax {
        let seed_gid = idx(vert_globalid[grid_idx]);
        let seed_dot = dot3f(&local_dir, &verts[3 * seed_gid..3 * seed_gid + 3]);
        if seed_dot > max {
            max = seed_dot;
            imax = grid_idx;
        }
    }

    loop {
        let prev = imax;
        let b0 = idx(hullblk[2 * imax]);
        let b1 = idx(hullblk[2 * imax + 1]);
        for b in b0..b1 {
            let ev = &edgevert[12 * b..12 * b + 12];
            let ids = &edgeid[4 * b..4 * b + 4];
            for k in 0..4 {
                let vdot = (local_dir[0] * f32_to_real(ev[k])
                    + local_dir[1] * f32_to_real(ev[4 + k]))
                    + local_dir[2] * f32_to_real(ev[8 + k]);
                if vdot > max {
                    max = vdot;
                    imax = idx(ids[k]);
                }
            }
        }
        if imax == prev {
            break;
        }
    }

    obj.meshindex = to_i32(imax);

    let global_v = mesh_outline_support(obj, &local_dir, idx(vert_globalid[imax]));
    obj.vertindex = to_i32(global_v);
    let local_v = [
        f32_to_real(verts[3 * global_v]),
        f32_to_real(verts[3 * global_v + 1]),
        f32_to_real(verts[3 * global_v + 2]),
    ];
    local_to_global(&obj.mat, &local_v, &obj.pos)
}

fn prism_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let local_dir = mul_mat_t_vec3(&obj.mat, dir);
    let istart = if local_dir[2] < 0.0 { 0_usize } else { 3_usize };
    let mut ibest = istart;
    let mut best = dot3(&slice3(&obj.prism, 3 * istart), &local_dir);
    for i in 1..3 {
        let cand = istart + i;
        let tmp = dot3(&slice3(&obj.prism, 3 * cand), &local_dir);
        if tmp > best {
            ibest = cand;
            best = tmp;
        }
    }
    obj.vertindex = to_i32(ibest);
    local_to_global(&obj.mat, &slice3(&obj.prism, 3 * ibest), &obj.pos)
}

fn flex_support(obj: &mut CcdObj<'_>, dir: &[Real; 3]) -> [Real; 3] {
    let f = idx(obj.flex);
    let dim = idx(obj.model.flex_dim[f]);
    let radius = obj.model.flex_radius[f];

    if obj.elem >= 0 {
        let edata = obj.flex_elem;
        let vert = obj.flex_vert_xpos;

        let mut res = slice3(vert, 3 * idx(edata[0]));
        let mut best = dot3(&res, dir);
        for &ev in edata.iter().take(dim + 1).skip(1) {
            let vpos = slice3(vert, 3 * idx(ev));
            let d = dot3(&vpos, dir);
            if d > best {
                best = d;
                res = vpos;
            }
        }
        add_to_scl3(&mut res, dir, radius + obj.margin / 2.0);
        res
    } else {
        let vert = slice3(obj.flex_vert_xpos, 3 * idx(obj.vert));
        add_scl3(&vert, dir, radius + obj.margin / 2.0)
    }
}

// ------------------------------------ CCD Object Initialization ----------------------------------

fn init_ccd_obj_base<'a>(
    model: &'a MjModel,
    data: Option<&'a MjData>,
    geom: i32,
    site: i32,
    margin: Real,
) -> CcdObj<'a> {
    CcdObj {
        model,
        data,
        geom,
        site,
        geom_type: GeomType::None as i32,
        size: [0.0; 4],
        pos: [0.0; 3],
        mat: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vertindex: -1,
        meshindex: -1,
        flex: -1,
        elem: -1,
        vert: -1,
        margin,
        rotate: [1.0, 0.0, 0.0, 0.0],
        suppvert: [0.0; 12],
        suppind: [0; 4],
        nsupp: 0,
        prism: [0.0; 18],
        prism_id: -1,
        support_kind: SupportKind::None,
        center_kind: CenterKind::Default,
        mesh_nvert: 0,
        mesh_polynum: 0,
        mesh_vert: &[],
        mesh_mpolymapadr: &[],
        mesh_mpolymapnum: &[],
        mesh_polymap: &[],
        mesh_polyvertadr: &[],
        mesh_polyvertnum: &[],
        mesh_polyvert: &[],
        mesh_polynormal: &[],
        mesh_graph: &[],
        mesh_extrema: &[],
        mesh_hullblk: &[],
        mesh_hulledge_vert: &[],
        mesh_hulledge_id: &[],
        hfield_data: &[],
        hfield_nrow: 0,
        hfield_ncol: 0,
        flex_elem: &[],
        flex_aabb: &[],
        flex_vert_xpos: &[],
    }
}

fn init_ccd_obj_support<'a>(obj: &mut CcdObj<'a>, model: &'a MjModel, dataid: i32) {
    match GeomType::try_from(obj.geom_type) {
        Ok(GeomType::Ellipsoid) => {
            obj.support_kind = SupportKind::Ellipsoid;
        }
        Ok(GeomType::Mesh | GeomType::Sdf) => {
            if dataid >= 0 {
                let did = idx(dataid);
                let vertadr = model.mesh_vertadr[did];
                let polyadr = model.mesh_polyadr[did];
                let nvert = model.mesh_vertnum[did];

                let graphadr = if nvert < MJ_MESH_HILLCLIMB_MIN {
                    -1
                } else {
                    model.mesh_graphadr[did]
                };
                let hvadr = if graphadr < 0 {
                    -1
                } else {
                    model.mesh_hullvertadr[did]
                };
                if hvadr < 0 {
                    obj.mesh_graph = &[];
                    obj.mesh_extrema = &[];
                    obj.support_kind = SupportKind::Mesh;
                } else {
                    obj.mesh_graph = tail_from(&model.mesh_graph, graphadr, 1);
                    obj.mesh_extrema = tail_from(&model.mesh_extrema, dataid, 27);
                    obj.mesh_hullblk = tail_from(&model.mesh_hullblk, hvadr, 2);
                    obj.mesh_hulledge_vert = &model.mesh_hulledge_vert;
                    obj.mesh_hulledge_id = &model.mesh_hulledge_id;
                    obj.support_kind = SupportKind::MeshHillclimb;
                }
                obj.mesh_vert = tail_from(&model.mesh_vert, vertadr, 3);
                obj.mesh_nvert = idx(nvert);
                obj.mesh_mpolymapadr = tail_from(&model.mesh_polymapadr, vertadr, 1);
                obj.mesh_mpolymapnum = tail_from(&model.mesh_polymapnum, vertadr, 1);
                obj.mesh_polymap = &model.mesh_polymap;
                obj.mesh_polynormal = tail_from(&model.mesh_polynormal, polyadr, 3);
                obj.mesh_polyvertadr = tail_from(&model.mesh_polyvertadr, polyadr, 1);
                obj.mesh_polyvertnum = tail_from(&model.mesh_polyvertnum, polyadr, 1);
                obj.mesh_polyvert = &model.mesh_polyvert;
                obj.mesh_polynum = idx(model.mesh_polynum[did]);
            } else {
                obj.support_kind = SupportKind::None;
            }
        }
        Ok(GeomType::Sphere) => {
            obj.support_kind = SupportKind::Sphere;
        }
        Ok(GeomType::Capsule) => {
            obj.support_kind = SupportKind::Capsule;
        }
        Ok(GeomType::Cylinder) => {
            obj.support_kind = SupportKind::Cylinder;
        }
        Ok(GeomType::Box) => {
            obj.support_kind = SupportKind::Box;
        }
        Ok(GeomType::Hfield) => {
            obj.support_kind = SupportKind::Prism;
            obj.prism_id = -1;
            if dataid >= 0 {
                let did = idx(dataid);
                obj.hfield_nrow = model.hfield_nrow[did];
                obj.hfield_ncol = model.hfield_ncol[did];
                obj.size = slice4(&model.hfield_size, 4 * did);
                obj.hfield_data = tail_from(&model.hfield_data, model.hfield_adr[did], 1);
            }
        }
        _ => {
            obj.support_kind = SupportKind::None;
        }
    }
}

/// Initialize a [`CcdObj`] for geom `g` (`g >= 0`) or a flex participant (`g < 0`, `mjc_initCCDObj`).
///
/// When `data` is `None` or `g < 0`, `pos` defaults to `[0, 0, 0]` and `mat` defaults to the 3x3
/// identity matrix so callers can override pose or flex element indices afterward.
#[must_use]
pub fn init_ccd_obj<'a>(
    model: &'a MjModel,
    data: Option<&'a MjData>,
    g: i32,
    margin: Real,
) -> CcdObj<'a> {
    let mut obj = init_ccd_obj_base(model, data, g, -1, margin);
    if g >= 0 {
        let gi = idx(g);
        obj.size[0..3].copy_from_slice(&model.geom_size[3 * gi..3 * gi + 3]);
        if let Some(d) = data {
            obj.pos = slice3(&d.geom_xpos, 3 * gi);
            obj.mat = slice9(&d.geom_xmat, 9 * gi);
        }
        obj.geom_type = model.geom_type[gi];
        init_ccd_obj_support(&mut obj, model, model.geom_dataid[gi]);
    } else {
        obj.geom_type = GeomType::Flex as i32;
        obj.support_kind = SupportKind::Flex;
        if let Some(d) = data {
            obj.flex_aabb = &d.flexelem_aabb;
            obj.flex_vert_xpos = &d.flexvert_xpos;
        }
        obj.flex_elem = &model.flex_elem;
    }
    obj
}

/// Initialize a [`CcdObj`] from site `s` (`mjc_initCCDObjSite`).
#[must_use]
pub fn init_ccd_obj_site<'a>(
    model: &'a MjModel,
    data: Option<&'a MjData>,
    s: usize,
    margin: Real,
) -> CcdObj<'a> {
    let mut obj = init_ccd_obj_base(model, data, -1, to_i32(s), margin);
    let nsite = usize::try_from(model.nsite.max(0)).unwrap_or(0);
    if s < nsite {
        let dataid = model.site_dataid[s];
        obj.size[0..3].copy_from_slice(&model.site_size[3 * s..3 * s + 3]);
        obj.size[3] = 0.0;
        obj.geom_type = model.site_type[s];
        if let Some(d) = data {
            if obj.geom_type == (GeomType::Mesh as i32) && dataid >= 0 {
                let did = idx(dataid);
                let site_q = slice4(&d.site_xquat, 4 * s);
                let mesh_q = slice4(&model.mesh_quat, 4 * did);
                let xquat = mul_quat(&site_q, &mesh_q);
                obj.mat = quat_2_mat(&xquat);
                let site_m = slice9(&d.site_xmat, 9 * s);
                let mesh_p = slice3(&model.mesh_pos, 3 * did);
                let mut pos = mul_mat_vec3(&site_m, &mesh_p);
                add_to3(&mut pos, &slice3(&d.site_xpos, 3 * s));
                obj.pos = pos;
            } else {
                obj.pos = slice3(&d.site_xpos, 3 * s);
                obj.mat = slice9(&d.site_xmat, 9 * s);
            }
        }
        init_ccd_obj_support(&mut obj, model, dataid);
    }
    obj
}

// ---------------------------------- Narrowphase Collision Helpers --------------------------------

/// Find penetration contacts between `obj1` and `obj2` (`mjc_penetration`).
///
/// Under `D-DSBL-NATIVECCD`, when [`DisableFlags::NATIVECCD`] is set, routes through the pure-Rust
/// native [`ccd`] solver with `max_contacts = 1`.
fn penetration(
    model: &MjModel,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    con: &mut [MjPreContact],
    nconmax: usize,
    margin: Real,
) -> usize {
    let native_disabled = model_disabled(model, DisableFlags::NATIVECCD);
    let config = CcdConfig {
        max_iterations: usize::try_from(model.opt.ccd_iterations.max(0)).unwrap_or(0),
        tolerance: model.opt.ccd_tolerance,
        max_contacts: if native_disabled { 1 } else { nconmax },
        dist_cutoff: 0.0,
        npolygonmax: usize::try_from(model.npolygonmax.max(0)).unwrap_or(0),
        nmeshdegmax: usize::try_from(model.nmeshdegmax.max(0)).unwrap_or(0),
    };
    let mut status = CcdStatus::default();
    let dist = ccd(&config, &mut status, obj1, obj2);
    let mut ncon = 0_usize;
    if dist < 0.0 {
        let nwitness = status.nx.min(con.len());
        for (i, slot) in con.iter_mut().enumerate().take(nwitness) {
            slot.dist = margin + status.dist[i];
            let sum = add3(&status.x1[i], &status.x2[i]);
            slot.pos = scl3(&sum, 0.5);
            slot.normal = status.normal;
            slot.tangent = [0.0; 3];
        }
        ncon = nwitness;
    }
    ncon
}

/// True when `con[ncon - 1]` is strictly farther than `tolerance` from `con[0..ncon - 1]`
/// (`mjc_isDistinctContact`).
fn is_distinct_contact(con: &[MjPreContact], ncon: usize, tolerance: Real) -> bool {
    let last_pos = &con[ncon - 1].pos;
    for prev in con.iter().take(ncon - 1) {
        if dist3(&prev.pos, last_pos) <= tolerance {
            return false;
        }
    }
    true
}

/// In-place rotation of spatial frame `(xmat, xpos)` around `origin` (`rotateFrame`).
fn rotate_frame(origin: &[Real; 3], rot: &[Real; 9], xmat: &mut [Real; 9], xpos: &mut [Real; 3]) {
    *xmat = mul_mat_mat3(rot, xmat);
    let rel = sub3(origin, xpos);
    let mut vec = mul_mat_vec3(rot, &rel);
    sub_from3(&mut vec, &rel);
    sub_from3(xpos, &vec);
}

/// Number of contacts supported by a single narrowphase CCD pass (`mjc_maxContacts`).
#[must_use]
pub fn max_contacts(model: &MjModel, type1: i32, type2: i32) -> usize {
    if model_disabled(model, DisableFlags::NATIVECCD) {
        return 1;
    }

    let box_t = GeomType::Box as i32;
    if type1 == box_t && type2 == box_t {
        return 8;
    }

    if model_disabled(model, DisableFlags::MULTICCD) {
        return 1;
    }

    let mesh_t = GeomType::Mesh as i32;
    let cyl_t = GeomType::Cylinder as i32;
    let hf_t = GeomType::Hfield as i32;
    let cap_t = GeomType::Capsule as i32;

    let hasface1 = type1 == box_t || type1 == mesh_t || type1 == cyl_t || type1 == hf_t;
    let hasface2 = type2 == box_t || type2 == mesh_t || type2 == cyl_t || type2 == hf_t;
    let hasedge1 = type1 == cap_t;
    let hasedge2 = type2 == cap_t;

    if hasface1 && hasface2 {
        return 4;
    }

    if (hasedge1 && hasface2) || (hasface1 && hasedge2) || (hasedge1 && hasedge2) {
        return 2;
    }

    1
}

/// Single-piece convex-convex narrowphase collision (`sub_g1`/`sub_g2 >= 0` select heightfield
/// prisms, `mjc_SubConvex`).
pub fn sub_convex(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: usize,
    sub_g1: i32,
    g2: usize,
    sub_g2: i32,
    margin: Real,
) -> usize {
    let g1_i32 = to_i32(g1);
    let g2_i32 = to_i32(g2);
    let native_disabled = model_disabled(model, DisableFlags::NATIVECCD);

    let mut obj1 = init_ccd_obj(model, Some(data), g1_i32, margin);
    let mut obj2 = init_ccd_obj(model, Some(data), g2_i32, margin);
    if sub_g1 >= 0 && obj1.geom_type == (GeomType::Hfield as i32) {
        obj1.init_hfield_prism(sub_g1);
    }
    if sub_g2 >= 0 && obj2.geom_type == (GeomType::Hfield as i32) {
        obj2.init_hfield_prism(sub_g2);
    }
    let max_con = max_contacts(model, obj1.geom_type, obj2.geom_type);

    let is_ellipsoid1 = obj1.geom_type == (GeomType::Ellipsoid as i32)
        || obj1.geom_type == (GeomType::Sphere as i32);
    let is_ellipsoid2 = obj2.geom_type == (GeomType::Ellipsoid as i32)
        || obj2.geom_type == (GeomType::Sphere as i32);

    let mut ncon = penetration(model, &mut obj1, &mut obj2, con, max_con, margin);

    if native_disabled && ncon > 0 && g1_i32 >= 0 && g2_i32 >= 0 {
        fix_normal(model, data, &mut con[0], g1_i32, g2_i32);
    }

    if max_con > 1 || is_ellipsoid1 || is_ellipsoid2 || sub_g1 >= 0 || sub_g2 >= 0 {
        return ncon;
    }

    if ncon == 1 && !model_disabled(model, DisableFlags::MULTICCD) {
        const RELATIVE_TOLERANCE: Real = 1e-3;
        const PERTURBATION_ANGLE: Real = 1e-3;

        let mut frame: [Real; 9] = [0.0; 9];
        frame[0..3].copy_from_slice(&con[0].normal);
        if try_make_frame(&mut frame).is_err() {
            return ncon;
        }

        let tolerance = RELATIVE_TOLERANCE * mju_min(model.geom_rbound[g1], model.geom_rbound[g2]);
        let axes = [
            [frame[3], frame[4], frame[5]],
            [frame[6], frame[7], frame[8]],
        ];
        let angles = [-PERTURBATION_ANGLE, PERTURBATION_ANGLE];
        let origin = con[0].pos;
        let base_dist = con[0].dist;

        let xpos1 = slice3(&data.geom_xpos, 3 * g1);
        let xmat1 = slice9(&data.geom_xmat, 9 * g1);
        let xpos2 = slice3(&data.geom_xpos, 3 * g2);
        let xmat2 = slice9(&data.geom_xmat, 9 * g2);

        for axis in &axes {
            for &angle in &angles {
                if ncon >= con.len() {
                    break;
                }
                let quat = axis_angle_2_quat(axis, angle);
                let rot = quat_2_mat(&quat);

                rotate_frame(&origin, &rot, &mut obj1.mat, &mut obj1.pos);

                let mut invrot: [Real; 9] = [0.0; 9];
                transpose(&mut invrot, &rot, 3, 3);
                rotate_frame(&origin, &invrot, &mut obj2.mat, &mut obj2.pos);

                let n = penetration(model, &mut obj1, &mut obj2, &mut con[ncon..], 1, margin);
                if native_disabled && n > 0 && g1_i32 >= 0 && g2_i32 >= 0 {
                    fix_normal(model, data, &mut con[ncon], g1_i32, g2_i32);
                }

                if n > 0 && is_distinct_contact(con, ncon + 1, tolerance) {
                    con[ncon].dist = base_dist;
                    ncon += 1;
                }

                obj1.pos = xpos1;
                obj1.mat = xmat1;
                obj2.pos = xpos2;
                obj2.mat = xmat2;
            }
        }
    }

    ncon
}

/// Multi-point convex-convex narrowphase collision (`mjc_Convex`).
#[inline]
pub fn convex(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    sub_convex(model, data, con, g1, -1, g2, -1, margin)
}

#[inline]
fn sub3f(a: &[f32], b: &[f32]) -> [Real; 3] {
    [
        f32_to_real(a[0]) - f32_to_real(b[0]),
        f32_to_real(a[1]) - f32_to_real(b[1]),
        f32_to_real(a[2]) - f32_to_real(b[2]),
    ]
}

#[inline]
fn area4f(hull: &[f32], indices: &[i32], a: usize, b: usize, c: usize, d: usize) -> Real {
    let ia = 3 * idx(indices[a]);
    let ib = 3 * idx(indices[b]);
    let ic = 3 * idx(indices[c]);
    let id = 3 * idx(indices[d]);
    let ca = sub3f(&hull[ia..ia + 3], &hull[ic..ic + 3]);
    let db = sub3f(&hull[ib..ib + 3], &hull[id..id + 3]);
    let cr = cross(&ca, &db);
    norm3(&cr) / 2.0
}

fn hull4f(res: &mut [usize; 4], hull: &[f32], indices: &[i32], nhull: usize, a: usize) -> usize {
    let mut b = (a + 1) % nhull;
    let mut c = (a + 2) % nhull;
    let mut d = (a + 3) % nhull;
    *res = [a, b, c, d];
    if nhull <= 4 {
        return nhull;
    }
    let mut m = area4f(hull, indices, a, b, c, d);
    loop {
        let d_next = (d + 1) % nhull;
        let mut m_next = area4f(hull, indices, a, b, c, d_next);
        if m_next <= m {
            break;
        }
        d = d_next;
        m = m_next;
        *res = [a, b, c, d];
        loop {
            let c_next = (c + 1) % nhull;
            m_next = area4f(hull, indices, a, b, c_next, d);
            if m_next <= m {
                break;
            }
            c = c_next;
            m = m_next;
            *res = [a, b, c, d];
        }
        loop {
            let b_next = (b + 1) % nhull;
            m_next = area4f(hull, indices, a, b_next, c, d);
            if m_next <= m {
                break;
            }
            b = b_next;
            m = m_next;
            *res = [a, b, c, d];
        }
    }
    4
}

/// Infinite plane (`g1`) vs convex geom (`g2`) narrowphase collision (`mjc_PlaneConvex`).
pub fn plane_convex(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    if con.is_empty() {
        return 0;
    }
    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);

    let normal = [mat1[2], mat1[5], mat1[8]];
    let mut obj = init_ccd_obj(model, Some(data), to_i32(g2), 0.0);

    let dir = [-mat1[2], -mat1[5], -mat1[8]];
    let v = obj.support(&dir);

    let diff = sub3(&v, &pos1);
    let dist = dot3(&normal, &diff);
    if dist > margin {
        return 0;
    }

    con[0].dist = dist;
    con[0].pos = v;
    add_to_scl3(&mut con[0].pos, &normal, -dist / 2.0);
    con[0].normal = normal;
    con[0].tangent = [0.0; 3];

    let dataid = model.geom_dataid[g2];
    if dataid == -1 || obj.mesh_polynum == 0 || obj.vertindex < 0 {
        return 1;
    }

    let did = idx(dataid);
    let vertadr = idx(model.mesh_vertadr[did]);
    let polyadr = idx(model.mesh_polyadr[did]);
    let v_idx = idx(obj.vertindex);
    let polymapadr = idx(model.mesh_polymapadr[vertadr + v_idx]);
    let polymapnum = idx(model.mesh_polymapnum[vertadr + v_idx]);

    let mut best_poly: i32 = -1;
    let mut best_dot: Real = 1.0;
    let local_normal = mul_mat_t_vec3(&mat2, &normal);

    for i in 0..polymapnum {
        let poly_idx = model.mesh_polymap[polymapadr + i];
        let pn_base = 3 * (polyadr + idx(poly_idx));
        let pn = &model.mesh_polynormal[pn_base..pn_base + 3];
        let ndot = pn[0] * local_normal[0] + pn[1] * local_normal[1] + pn[2] * local_normal[2];
        if ndot < best_dot {
            best_dot = ndot;
            best_poly = poly_idx;
        }
    }

    if best_poly < 0 {
        return 1;
    }

    let bp = idx(best_poly);
    let face_vertadr = idx(model.mesh_polyvertadr[polyadr + bp]);
    let face_vertnum = idx(model.mesh_polyvertnum[polyadr + bp]);
    let vertdata = &model.mesh_vert[3 * vertadr..];
    let face_polyvert = &model.mesh_polyvert[face_vertadr..face_vertadr + face_vertnum];

    let mut anchor = 0_usize;
    for (i, &fv) in face_polyvert.iter().enumerate() {
        if fv == obj.vertindex {
            anchor = i;
            break;
        }
    }

    let mut ncon = 1_usize;
    let mut indices = [0_usize; 4];
    let n = hull4f(&mut indices, vertdata, face_polyvert, face_vertnum, anchor);

    for &ind in indices.iter().take(n).skip(1) {
        if ncon >= con.len() {
            break;
        }
        let fv = 3 * idx(face_polyvert[ind]);
        let local_vert = [
            f32_to_real(vertdata[fv]),
            f32_to_real(vertdata[fv + 1]),
            f32_to_real(vertdata[fv + 2]),
        ];
        let pnt = local_to_global(&mat2, &local_vert, &pos2);

        let d1 = sub3(&pnt, &pos1);
        let vdist = dot3(&normal, &d1);

        let d2 = sub3(&pnt, &pos2);
        if vdist > margin || dot3(&normal, &d2) > 0.0 {
            continue;
        }
        con[ncon].dist = vdist;
        con[ncon].pos = pnt;
        add_to_scl3(&mut con[ncon].pos, &normal, -vdist / 2.0);
        con[ncon].normal = normal;
        con[ncon].tangent = [0.0; 3];
        ncon += 1;
    }

    ncon
}

/// Heightfield (`g1`) vs convex geom (`g2`) fallback narrowphase entry point (`mjc_ConvexHField`).
pub fn convex_hfield(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    let Some((rmin, rmax, cmin, cmax, zmin)) = hfield_subgrid_geom(model, data, g1, g2, margin)
    else {
        return 0;
    };

    let hid = idx(model.geom_dataid[g1]);
    let ncol_i32 = model.hfield_ncol[hid];
    let ncol = idx(ncol_i32);
    let nc = ncol_i32 - 1;
    let size2 = model.hfield_size[4 * hid + 2];
    let hdata = tail_from(&model.hfield_data, model.hfield_adr[hid], 1);

    let max_out = con.len().min(MJ_MAXCONPAIR);
    let mut ncon = 0_usize;
    let mut tmp = [MjPreContact::default(); 4];
    let mut r = rmin;
    while r < rmax && ncon < max_out {
        let mut c = cmin;
        while c < cmax && ncon < max_out {
            let mask = hfield_cell_mask(hdata, ncol, size2, idx(r), idx(c), zmin);
            if (mask & 1) != 0 {
                let k = sub_convex(
                    model,
                    data,
                    &mut tmp,
                    g1,
                    hfield_prism_id(r, c, 0, nc),
                    g2,
                    -1,
                    margin,
                );
                for item in tmp.iter().take(k) {
                    if ncon >= max_out {
                        break;
                    }
                    con[ncon] = *item;
                    ncon += 1;
                }
                if ncon >= max_out {
                    break;
                }
            }
            if (mask & 2) != 0 {
                let k = sub_convex(
                    model,
                    data,
                    &mut tmp,
                    g1,
                    hfield_prism_id(r, c, 1, nc),
                    g2,
                    -1,
                    margin,
                );
                for item in tmp.iter().take(k) {
                    if ncon >= max_out {
                        break;
                    }
                    con[ncon] = *item;
                    ncon += 1;
                }
            }
            c += 1;
        }
        r += 1;
    }
    ncon
}

// ----------------------------------- Fix Contact Frame Normal ------------------------------------

fn ellipsoid_inside(nrm: &mut [Real; 3], pos: &[Real; 3], size: &[Real; 3]) -> bool {
    const MAXITER: usize = 30;
    const TOLERANCE: Real = 1e-6;

    let s2_inv = [
        1.0 / (size[0] * size[0]),
        1.0 / (size[1] * size[1]),
        1.0 / (size[2] * size[2]),
    ];
    let c_coef =
        pos[0] * pos[0] * s2_inv[0] + pos[1] * pos[1] * s2_inv[1] + pos[2] * pos[2] * s2_inv[2]
            - 1.0;
    if c_coef > 0.0 {
        return false;
    }

    let _ = normalize3(nrm);

    for iter in 0..MAXITER {
        let a_coef =
            nrm[0] * nrm[0] * s2_inv[0] + nrm[1] * nrm[1] * s2_inv[1] + nrm[2] * nrm[2] * s2_inv[2];
        let b_coef =
            pos[0] * nrm[0] * s2_inv[0] + pos[1] * nrm[1] * s2_inv[1] + pos[2] * nrm[2] * s2_inv[2];
        let det = b_coef * b_coef - a_coef * c_coef;
        if det < MJ_MINVAL || a_coef < MJ_MINVAL {
            return iter > 0;
        }

        let x = (-b_coef + det.sqrt()) / a_coef;
        if x < 0.0 {
            return iter > 0;
        }

        let pnt = add_scl3(pos, nrm, x);
        let mut newnrm = [pnt[0] * s2_inv[0], pnt[1] * s2_inv[1], pnt[2] * s2_inv[2]];
        let _ = normalize3(&mut newnrm);

        let change = dist3(nrm, &newnrm);
        *nrm = newnrm;
        if change < TOLERANCE {
            break;
        }
    }

    true
}

fn ellipsoid_outside(nrm: &mut [Real; 3], pos: &[Real; 3], size: &[Real; 3]) -> bool {
    const MAXITER: usize = 30;
    const TOLERANCE: Real = 1e-6;

    let s2 = [size[0] * size[0], size[1] * size[1], size[2] * size[2]];
    let ps2 = [
        pos[0] * pos[0] * s2[0],
        pos[1] * pos[1] * s2[1],
        pos[2] * pos[2] * s2[2],
    ];

    let mut la: Real = 0.0;
    for _ in 0..MAXITER {
        let r = [1.0 / (s2[0] + la), 1.0 / (s2[1] + la), 1.0 / (s2[2] + la)];
        let val = ps2[0] * r[0] * r[0] + ps2[1] * r[1] * r[1] + ps2[2] * r[2] * r[2] - 1.0;
        if val < TOLERANCE {
            break;
        }

        let deriv = -2.0
            * (ps2[0] * r[0] * r[0] * r[0]
                + ps2[1] * r[1] * r[1] * r[1]
                + ps2[2] * r[2] * r[2] * r[2]);
        if deriv > -MJ_MINVAL {
            break;
        }

        let delta = -val / deriv;
        if delta < TOLERANCE {
            break;
        }

        la += delta;
    }

    nrm[0] = pos[0] / (s2[0] + la);
    nrm[1] = pos[1] / (s2[1] + la);
    nrm[2] = pos[2] / (s2[2] + la);
    let _ = normalize3(nrm);

    true
}

/// Refine contact normal analytically for smooth curved surfaces (`Sphere`, `Capsule`,
/// `Ellipsoid`, `Cylinder`, `mjc_fixNormal`).
pub fn fix_normal(model: &MjModel, data: &MjData, con: &mut MjPreContact, g1: i32, g2: i32) {
    let gid = [g1, g2];
    let mut gtype = [GeomType::None; 2];
    for i in 0..2 {
        if gid[i] >= 0
            && let Ok(gt) = GeomType::try_from(model.geom_type[idx(gid[i])])
            && matches!(
                gt,
                GeomType::Sphere | GeomType::Capsule | GeomType::Ellipsoid | GeomType::Cylinder
            )
        {
            gtype[i] = gt;
        }
    }

    if gtype[0] == GeomType::None && gtype[1] == GeomType::None {
        return;
    }

    let mut normal = [con.normal, [-con.normal[0], -con.normal[1], -con.normal[2]]];
    let mut processed = [false; 2];

    for i in 0..2 {
        if gtype[i] != GeomType::None {
            let gi = idx(gid[i]);
            let mat = slice9(&data.geom_xmat, 9 * gi);
            let size = slice3(&model.geom_size, 3 * gi);

            let dif = sub3(&con.pos, &slice3(&data.geom_xpos, 3 * gi));
            let pos1 = mul_mat_t_vec3(&mat, &dif);
            let mut nrm = mul_mat_t_vec3(&mat, &normal[i]);

            match gtype[i] {
                GeomType::Sphere => {
                    nrm = pos1;
                    processed[i] = true;
                }
                GeomType::Capsule => {
                    if pos1[2] < -size[1] {
                        nrm[2] = pos1[2] + size[1];
                    } else if pos1[2] > size[1] {
                        nrm[2] = pos1[2] - size[1];
                    } else {
                        nrm[2] = 0.0;
                    }
                    nrm[0] = pos1[0];
                    nrm[1] = pos1[1];
                    processed[i] = true;
                }
                GeomType::Ellipsoid => {
                    if size[0] >= MJ_MINVAL && size[1] >= MJ_MINVAL && size[2] >= MJ_MINVAL {
                        let dst1 = pos1[0] * pos1[0] / (size[0] * size[0])
                            + pos1[1] * pos1[1] / (size[1] * size[1])
                            + pos1[2] * pos1[2] / (size[2] * size[2]);
                        processed[i] = if dst1 <= 1.0 {
                            ellipsoid_inside(&mut nrm, &pos1, &size)
                        } else {
                            ellipsoid_outside(&mut nrm, &pos1, &size)
                        };
                    }
                }
                GeomType::Cylinder => {
                    let wall_limit: Real = 0.95;
                    if pos1[2].abs() <= wall_limit * size[1] {
                        let dst1 = (size[1] - pos1[2].abs()).abs();
                        let dst2 = (size[0] - norm(&pos1[..2])).abs();
                        if dst1 >= dst2 / 4.0 {
                            nrm = [pos1[0], pos1[1], 0.0];
                            processed[i] = true;
                        }
                    }
                }
                _ => {}
            }

            if processed[i] {
                let _ = normalize3(&mut nrm);
                normal[i] = mul_mat_vec3(&mat, &nrm);
            }
        }
    }

    if processed[0] && processed[1] {
        con.normal = sub3(&normal[0], &normal[1]);
        let _ = normalize3(&mut con.normal);
    } else if processed[0] {
        con.normal = normal[0];
    } else if processed[1] {
        con.normal = scl3(&normal[1], -1.0);
    }
}

// ----------------------------------------- Flex Collisions ---------------------------------------

/// Geom-elem, elem-elem, or vert-elem convex collision (`sub_g1 >= 0` selects a heightfield prism,
/// `mjc_SubConvexElem`).
pub fn sub_convex_elem(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: i32,
    sub_g1: i32,
    f1: i32,
    e1: i32,
    v1: i32,
    f2: i32,
    e2: i32,
    margin: Real,
) -> usize {
    if sub_g1 < 0 && g1 >= 0 && model.geom_type[idx(g1)] == (GeomType::Hfield as i32) {
        let g1_u = idx(g1);
        let Some((rmin, rmax, cmin, cmax, zmin)) =
            hfield_subgrid_elem(model, data, g1_u, idx(f2), idx(e2), margin)
        else {
            return 0;
        };
        let hid = idx(model.geom_dataid[g1_u]);
        let ncol_i32 = model.hfield_ncol[hid];
        let ncol = idx(ncol_i32);
        let nc = ncol_i32 - 1;
        let size2 = model.hfield_size[4 * hid + 2];
        let hdata = tail_from(&model.hfield_data, model.hfield_adr[hid], 1);

        let max_out = con.len().min(MJ_MAXCONPAIR);
        let mut ncon = 0_usize;
        let mut r = rmin;
        while r < rmax && ncon < max_out {
            let mut c = cmin;
            while c < cmax && ncon < max_out {
                let mask = hfield_cell_mask(hdata, ncol, size2, idx(r), idx(c), zmin);
                if (mask & 1) != 0 {
                    ncon += sub_convex_elem(
                        model,
                        data,
                        &mut con[ncon..max_out],
                        g1,
                        hfield_prism_id(r, c, 0, nc),
                        f1,
                        e1,
                        v1,
                        f2,
                        e2,
                        margin,
                    );
                    if ncon >= max_out {
                        break;
                    }
                }
                if (mask & 2) != 0 {
                    ncon += sub_convex_elem(
                        model,
                        data,
                        &mut con[ncon..max_out],
                        g1,
                        hfield_prism_id(r, c, 1, nc),
                        f1,
                        e1,
                        v1,
                        f2,
                        e2,
                        margin,
                    );
                }
                c += 1;
            }
            r += 1;
        }
        return ncon;
    }

    let mut obj1 = init_ccd_obj(model, Some(data), g1, margin);
    if sub_g1 >= 0 && obj1.geom_type == (GeomType::Hfield as i32) {
        obj1.init_hfield_prism(sub_g1);
    }
    let mut obj2 = init_ccd_obj(model, Some(data), -1, margin);
    obj1.init_flex_elem(f1, e1, v1);
    obj2.init_flex_elem(f2, e2, -1);

    let ncon = penetration(model, &mut obj1, &mut obj2, con, 1, margin);

    if ncon > 0 && !model_disabled(model, DisableFlags::NATIVECCD) && sub_g1 < 0 {
        let is_flex2d =
            (f1 >= 0 && model.flex_dim[idx(f1)] == 2) || (f2 >= 0 && model.flex_dim[idx(f2)] == 2);
        if is_flex2d {
            for item in con.iter_mut().take(ncon) {
                fix_normal(model, data, item, g1, -1);
            }
        }
    }

    ncon
}

/// Geom-elem, elem-elem, or vert-elem convex collision (`mjc_ConvexElem`).
#[inline]
pub fn convex_elem(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: i32,
    f1: i32,
    e1: i32,
    v1: i32,
    f2: i32,
    e2: i32,
    margin: Real,
) -> usize {
    sub_convex_elem(model, data, con, g1, -1, f1, e1, v1, f2, e2, margin)
}

// -------------------------------------- Directed Hausdorff ---------------------------------------

/// Lower-bound approximation of the directed Hausdorff distance from `obj1` to `obj2` via 6-seed
/// `S^2` projected subgradient ascent (`mjc_hausdorff`).
///
/// If the returned value is positive, `obj1` is guaranteed not to be enclosed inside `obj2`.
///
/// # Panics
/// Panics if either object has no configured support function or is not a compact convex shape
/// (`Sphere` through `Mesh`).
pub fn hausdorff(
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    nitermax: usize,
    stepsize: Real,
    tolerance: Real,
) -> Real {
    assert!(
        obj1.support_kind != SupportKind::None && obj2.support_kind != SupportKind::None,
        "invalid ccd object or null support function"
    );
    let type1 = GeomType::try_from(obj1.geom_type);
    let type2 = GeomType::try_from(obj2.geom_type);
    assert!(
        type1.is_ok_and(GeomType::is_compact_convex)
            && type2.is_ok_and(GeomType::is_compact_convex),
        "only compact convex shapes are supported, got types {} and {}",
        obj1.geom_type,
        obj2.geom_type
    );

    let mut x_k: [[Real; 3]; 6] = [[0.0; 3]; 6];
    let mut best_x: [[Real; 3]; 6] = [[0.0; 3]; 6];
    let mut best_grad: [[Real; 3]; 6] = [[0.0; 3]; 6];
    let mut best_val = [-MJ_MAXVAL; 6];
    let mut step = [stepsize; 6];
    let mut active = [true; 6];

    for s in 0..6 {
        let axis = s / 2;
        let sgn: Real = if s % 2 == 0 { 1.0 } else { -1.0 };
        x_k[s][0] = sgn * obj2.mat[axis];
        x_k[s][1] = sgn * obj2.mat[3 + axis];
        x_k[s][2] = sgn * obj2.mat[6 + axis];
    }

    for _ in 0..nitermax {
        let mut any_active = false;
        for s in 0..6 {
            if !active[s] {
                continue;
            }

            let dir = x_k[s];
            let v1 = obj1.support(&dir);
            let v2 = obj2.support(&dir);
            let vert = sub3(&v1, &v2);
            let val = dot3(&vert, &dir);

            let scaled_x = scl3(&dir, val);
            let grad = sub3(&vert, &scaled_x);
            let grad_norm = norm3(&grad);

            if val > best_val[s] {
                best_val[s] = val;
                best_x[s] = dir;

                if grad_norm <= MJ_MINVAL || grad_norm <= tolerance * val.abs() {
                    active[s] = false;
                    continue;
                }
                best_grad[s] = scl3(&grad, 1.0 / grad_norm);
            } else {
                step[s] /= 2.0;
                if step[s] < tolerance {
                    active[s] = false;
                    continue;
                }
                if grad_norm > MJ_MINVAL {
                    add_to_scl3(&mut best_grad[s], &grad, 1.0 / grad_norm);
                }
                let proj = dot3(&best_grad[s], &best_x[s]);
                add_to_scl3(&mut best_grad[s], &best_x[s], -proj);
                let avg_norm = norm3(&best_grad[s]);
                if avg_norm <= tolerance {
                    active[s] = false;
                    continue;
                }
                best_grad[s] = scl3(&best_grad[s], 1.0 / avg_norm);
            }

            let mut next_x = best_x[s];
            add_to_scl3(&mut next_x, &best_grad[s], step[s]);
            let _ = normalize3(&mut next_x);
            x_k[s] = next_x;
            any_active = true;
        }
        if !any_active {
            break;
        }
    }

    let mut max_val = best_val[0];
    for &val in &best_val[1..] {
        max_val = mju_max(max_val, val);
    }
    max_val
}

// ---------------------------------- Heightfield Nonconvex Helpers --------------------------------

/// Encode heightfield prism identifier from cell `(r, c)`, triangle `tri` in `{0, 1}`, and cell
/// column count `nc = ncol - 1` (`mjc_hfieldPrismId`).
#[inline]
#[must_use]
pub fn hfield_prism_id(r: i32, c: i32, tri: i32, nc: i32) -> i32 {
    (r * nc + c) * 2 + tri
}

/// Decode heightfield `prism_id` into `(r, c, tri)` given cell column count `nc = ncol - 1`
/// (`mjc_hfieldPrismCoords`).
#[inline]
#[must_use]
pub fn hfield_prism_coords(prism_id: i32, nc: i32) -> (i32, i32, i32) {
    let cell = prism_id / 2;
    let tri = prism_id % 2;
    let r = cell / nc;
    let c = cell % nc;
    (r, c, tri)
}

/// Return 2-bit mask of prisms in heightfield cell `(r, c)` with at least one top vertex `>= zmin`
/// (`bit 0 = tri 0`, `bit 1 = tri 1`, `mjc_hfieldCellMask`).
#[inline]
#[must_use]
#[allow(clippy::nonminimal_bool)]
pub fn hfield_cell_mask(
    hdata: &[f32],
    ncol: usize,
    size2: Real,
    r: usize,
    c: usize,
    zmin: Real,
) -> i32 {
    let h00 = f32_to_real(hdata[r * ncol + c]) * size2;
    let h10 = f32_to_real(hdata[(r + 1) * ncol + c]) * size2;
    let h01 = f32_to_real(hdata[r * ncol + (c + 1)]) * size2;
    let h11 = f32_to_real(hdata[(r + 1) * ncol + (c + 1)]) * size2;
    let mut mask = 0;
    if !(h10 < zmin && h00 < zmin && h11 < zmin) {
        mask |= 1;
    }
    if !(h00 < zmin && h01 < zmin && h11 < zmin) {
        mask |= 2;
    }
    mask
}

#[allow(clippy::cast_possible_truncation)]
fn hfield_bounds_to_subgrid(
    model: &MjModel,
    hid: usize,
    aamm: &[Real; 6],
    zmin: Real,
) -> Option<(i32, i32, i32, i32, Real)> {
    let size = slice4(&model.hfield_size, 4 * hid);
    let nr = model.hfield_nrow[hid] - 1;
    let nc = model.hfield_ncol[hid] - 1;
    if nr < 1 || nc < 1 {
        return None;
    }

    if aamm[0] > size[0]
        || aamm[3] < -size[0]
        || aamm[1] > size[1]
        || aamm[4] < -size[1]
        || aamm[2] > size[2]
        || aamm[5] < -size[3]
    {
        return None;
    }

    let nc_r = i32_to_real(nc);
    let nr_r = i32_to_real(nr);
    let mut cmin = mju_max(0.0, ((aamm[0] + size[0]) / (2.0 * size[0]) * nc_r).floor()) as i32;
    let mut cmax = mju_min(nc_r, ((aamm[3] + size[0]) / (2.0 * size[0]) * nc_r).ceil()) as i32;
    let mut rmin = mju_max(0.0, ((aamm[1] + size[1]) / (2.0 * size[1]) * nr_r).floor()) as i32;
    let mut rmax = mju_min(nr_r, ((aamm[4] + size[1]) / (2.0 * size[1]) * nr_r).ceil()) as i32;

    if cmin == cmax {
        if cmin > 0 {
            cmin -= 1;
        }
        if cmax < nc {
            cmax += 1;
        }
    }
    if rmin == rmax {
        if rmin > 0 {
            rmin -= 1;
        }
        if rmax < nr {
            rmax += 1;
        }
    }
    Some((rmin, rmax, cmin, cmax, zmin))
}

/// Compute overlapping heightfield subgrid `(rmin, rmax, cmin, cmax, zmin)` in heightfield `g1`'s
/// local frame for convex geom `g2`, or `None` when disjoint (`mjc_hfieldSubgridGeom`).
#[must_use]
pub fn hfield_subgrid_geom(
    model: &MjModel,
    data: &MjData,
    g1: usize,
    g2: usize,
    margin: Real,
) -> Option<(i32, i32, i32, i32, Real)> {
    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);

    let hid = idx(model.geom_dataid[g1]);
    let size = slice4(&model.hfield_size, 4 * hid);

    let diff = [pos2[0] - pos1[0], pos2[1] - pos1[1], pos2[2] - pos1[2]];
    let local_pos = mul_mat_t_vec3(&mat1, &diff);

    let r = model.geom_rbound[g2] + margin;
    if size[0] < local_pos[0] - r
        || -size[0] > local_pos[0] + r
        || size[1] < local_pos[1] - r
        || -size[1] > local_pos[1] + r
        || size[2] < local_pos[2] - r
        || -size[3] > local_pos[2] + r
    {
        return None;
    }

    let mut obj2 = init_ccd_obj(model, Some(data), to_i32(g2), 0.0);
    obj2.mat = mul_mat_t_mat3(&mat1, &mat2);
    obj2.pos = local_pos;

    let mut aamm: [Real; 6] = [0.0; 6];
    let mut dir: [Real; 3] = [0.0; 3];
    for i in 0..3 {
        dir[i] = 1.0;
        let res_pos = obj2.support(&dir);
        aamm[i + 3] = res_pos[i] + margin;

        dir[i] = -1.0;
        let res_neg = obj2.support(&dir);
        aamm[i] = res_neg[i] - margin;

        dir[i] = 0.0;
    }

    let zmin = aamm[2];
    hfield_bounds_to_subgrid(model, hid, &aamm, zmin)
}

/// Compute overlapping heightfield subgrid `(rmin, rmax, cmin, cmax, zmin)` in heightfield `g`'s
/// local frame for flex element `(f, e)`, or `None` when disjoint (`mjc_hfieldSubgridElem`).
#[must_use]
pub fn hfield_subgrid_elem(
    model: &MjModel,
    data: &MjData,
    g: usize,
    f: usize,
    e: usize,
    margin: Real,
) -> Option<(i32, i32, i32, i32, Real)> {
    let hid = idx(model.geom_dataid[g]);
    let hpos = slice3(&data.geom_xpos, 3 * g);
    let hmat = slice9(&data.geom_xmat, 9 * g);

    let dim = idx(model.flex_dim[f]);
    let edata_start = idx(model.flex_elemdataadr[f]) + e * (dim + 1);
    let edata = &model.flex_elem[edata_start..=(edata_start + dim)];
    let vadr = idx(model.flex_vertadr[f]);
    let mut aamm = [
        MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL,
    ];
    for &ev in edata {
        let v = slice3(&data.flexvert_xpos, 3 * (vadr + idx(ev)));
        let vec = sub3(&v, &hpos);
        let evert = mul_mat_t_vec3(&hmat, &vec);
        for k in 0..3 {
            aamm[k] = mju_min(aamm[k], evert[k]);
            aamm[k + 3] = mju_max(aamm[k + 3], evert[k]);
        }
    }

    let expand = model.flex_radius[f] + margin;
    for k in 0..3 {
        aamm[k] -= expand;
        aamm[k + 3] += expand;
    }

    let zmin = aamm[2];
    hfield_bounds_to_subgrid(model, hid, &aamm, zmin)
}

#[cfg(test)]
mod tests {
    use mujoco_types::{GeomType, MjData, MjModel, MjModelSizes, MjPreContact, Real};

    use super::*;

    fn make_two_geom_setup(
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
        let mut model = MjModel::make_from_sizes(&sizes).expect("valid 2-geom model");
        model.body_mocapid[0] = -1;
        model.body_treeid[0] = -1;

        model.geom_type[0] = t1 as i32;
        model.geom_dataid[0] = -1;
        model.geom_size[0..3].copy_from_slice(&s1);
        model.geom_rbound[0] = s1[0].max(s1[1]).max(s1[2]) * 2.0;

        model.geom_type[1] = t2 as i32;
        model.geom_dataid[1] = -1;
        model.geom_size[3..6].copy_from_slice(&s2);
        model.geom_rbound[1] = s2[0].max(s2[1]).max(s2[2]) * 2.0;

        let mut data = MjData::new(&model);
        let eye: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        data.geom_xpos[0..3].copy_from_slice(&p1);
        data.geom_xmat[0..9].copy_from_slice(&eye);
        data.geom_xpos[3..6].copy_from_slice(&p2);
        data.geom_xmat[9..18].copy_from_slice(&eye);
        (model, data)
    }

    #[test]
    fn cylinder_box_multicontact_and_hausdorff() {
        let (model, mut data) = make_two_geom_setup(
            GeomType::Box,
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            GeomType::Cylinder,
            [0.5, 1.0, 0.0],
            [0.0, 0.0, 1.98],
        );
        let mut con = [MjPreContact::default(); 8];
        let ncon = convex(&model, &mut data, &mut con, 0, 1, 0.0);
        assert_eq!(ncon, 4);
        for item in &con[..ncon] {
            assert!((item.dist - (-0.02)).abs() < 1e-4);
            assert!((item.normal[2] - 1.0).abs() < 1e-4);
        }

        // Directed Hausdorff: smaller box inside unit sphere vs protruding corners.
        let (m_in, d_in) = make_two_geom_setup(
            GeomType::Box,
            [0.57, 0.57, 0.57],
            [0.0, 0.0, 0.0],
            GeomType::Sphere,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        );
        let mut o1 = init_ccd_obj(&m_in, Some(&d_in), 0, 0.0);
        let mut o2 = init_ccd_obj(&m_in, Some(&d_in), 1, 0.0);
        let h_in = hausdorff(&mut o1, &mut o2, 50, 0.5, 1e-6);
        assert!(h_in < 0.0);

        let (m_out, d_out) = make_two_geom_setup(
            GeomType::Box,
            [0.59, 0.59, 0.59],
            [0.0, 0.0, 0.0],
            GeomType::Sphere,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        );
        let mut p1 = init_ccd_obj(&m_out, Some(&d_out), 0, 0.0);
        let mut p2 = init_ccd_obj(&m_out, Some(&d_out), 1, 0.0);
        let h_out = hausdorff(&mut p1, &mut p2, 50, 0.5, 1e-6);
        assert!(h_out > 0.02);
    }

    #[test]
    fn hfield_prism_roundtrip_and_multicontact() {
        for r in 0..4 {
            for c in 0..5 {
                for tri in 0..2 {
                    let pid = hfield_prism_id(r, c, tri, 5);
                    assert_eq!(hfield_prism_coords(pid, 5), (r, c, tri));
                }
            }
        }

        let sizes = MjModelSizes {
            nbody: 1,
            ngeom: 2,
            nhfield: 1,
            nhfielddata: 4,
            narena: 4096,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("hfield model");
        model.body_mocapid[0] = -1;
        model.body_treeid[0] = -1;
        model.hfield_nrow[0] = 2;
        model.hfield_ncol[0] = 2;
        model.hfield_adr[0] = 0;
        model.hfield_size[0..4].copy_from_slice(&[2.0, 2.0, 0.1, 0.1]);
        model.hfield_data.fill(0.0);

        model.geom_type[0] = GeomType::Hfield as i32;
        model.geom_dataid[0] = 0;
        model.geom_type[1] = GeomType::Box as i32;
        model.geom_dataid[1] = -1;
        model.geom_size[3..6].copy_from_slice(&[0.1, 0.1, 0.1]);
        model.geom_rbound[1] = 0.2;

        let mut data = MjData::new(&model);
        let eye: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        data.geom_xmat[0..9].copy_from_slice(&eye);
        data.geom_xpos[3..6].copy_from_slice(&[-0.6, 0.6, 0.095]);
        data.geom_xmat[9..18].copy_from_slice(&eye);

        let mut con = [MjPreContact::default(); MJ_MAXCONPAIR];
        let ncon = convex_hfield(&model, &mut data, &mut con, 0, 1, 0.0);
        assert_eq!(ncon, 4);
        for item in &con[..ncon] {
            assert!((item.dist - (-0.005)).abs() < 1e-5);
            assert!((item.normal[2] - 1.0).abs() < 1e-5);
        }
    }
}

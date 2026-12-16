// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Continuous collision geometry, swept broadphase candidate generation, per-pair midsurface gap
//! linearization, deformable conservative advancement, and rigid-body speculative geom-pair CCD
//! (`src/engine/engine_collision_continuous.h` and `src/engine/engine_collision_continuous.c` port).

#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use core::mem::{align_of, size_of};
use std::cell::RefCell;

use mujoco_types::{
    DisableFlags, EnableFlags, FlexSelf, GeomType, MJ_MAXIMP, MJ_MINIMP, MJ_MINVAL, MJ_NIMP,
    MJ_NREF, MjData, MjModel, MjPreContact, MjSize, Real, WarningType, default_solref, f64_to_real,
    i32_to_real, usize_to_real,
};

use crate::collision::convex::{CcdObj, init_ccd_obj};
use crate::collision::flex::{cell_range_shared, vert_cell_range};
use crate::collision::gjk::{gjk, multicontact};
use crate::contact_param::{assign_imp, assign_margin, assign_ref, contact_param};
use crate::core_util::{
    is_metric, model_disabled, model_enabled, rod_box_size, seg_weights, tri_weights, warning,
};
use crate::math::{
    add_scl3, add_to_scl3, add_to3, add3, dot3, mju_max, mju_min, mul_mat_mat3, mul_mat_t_vec3,
    mul_mat_vec3, norm3, normalize3, scl3, sub3, zero3,
};
use crate::ray::{ray_geom, ray_mesh};
use crate::scratch::{SLOT_CONTINUOUS, reuse_fill, reuse_zero, with_slot};
use crate::spatial::{axis_angle_2_quat, cross, quat_2_mat, transform_spatial};

/// Sentinel distance returned for unbounded or unsupported continuous collision queries (`mjCONT_INF`).
const MJ_CONT_INF: Real = f64_to_real(1e30);

/// 64-bit Fibonacci hash multiplier (`floor(2^64 / phi)`, `mjCONT_FIBHASH64`).
const MJ_CONT_FIBHASH64: u64 = 11_400_714_819_323_198_485_u64;

/// Maximum directed conservative-advancement steps for rigid geom pairs (`mjRIGID_CCD_MAXITER`).
const MJ_RIGID_CCD_MAXITER: usize = 16;

// ------------------------------ Scalar, index & slice helpers ------------------------------

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn adr_or_zero(adr: i32) -> usize {
    usize::try_from(adr).unwrap_or(0)
}

#[inline]
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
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
#[allow(clippy::cast_sign_loss)]
const fn i32_as_u32(x: i32) -> u32 {
    x as u32
}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn i32_as_u64(x: i32) -> u64 {
    x as u64
}

#[inline]
const fn slice3(buf: &[Real], base: usize) -> [Real; 3] {
    [buf[base], buf[base + 1], buf[base + 2]]
}

#[inline]
const fn slice6(buf: &[Real], base: usize) -> [Real; 6] {
    [
        buf[base],
        buf[base + 1],
        buf[base + 2],
        buf[base + 3],
        buf[base + 4],
        buf[base + 5],
    ]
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

// ------------------------------ Public types ------------------------------

/// Continuous collision feature-pair kind (`mjcFlexPairType`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FlexPairType {
    /// Flex vertex against flex triangle (`mjcFLEX_VERT_TRI`).
    FlexVertTri = 0,
    /// Flex edge against flex edge (`mjcFLEX_EDGE_EDGE`).
    FlexEdgeEdge = 1,
    /// Flex vertex against static geom surface (`mjcFLEX_VERT_GEOM`).
    FlexVertGeom = 2,
    /// Static geom corner feature against flex triangle (`mjcGEOM_CORNER_TRI`).
    GeomCornerTri = 3,
    /// Static geom edge feature against flex edge (`mjcGEOM_EDGE_EDGE`).
    GeomEdgeEdge = 4,
    /// Static geom corner/sphere feature against 1D flex edge (`mjcGEOM_CORNER_EDGE`).
    GeomCornerEdge = 5,
}

/// Geometric identity of one continuous-collision candidate pair (`mjcFlexPair`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlexPair {
    /// Feature-pair category.
    pub pair_type: FlexPairType,
    /// Participant free-point (and feature) indices; interpretation depends on [`Self::pair_type`].
    pub idx: [i32; 4],
    /// Static geom index for [`FlexPairType::FlexVertGeom`] through [`FlexPairType::GeomCornerEdge`] (`-1` otherwise).
    pub g: i32,
}

/// Per-flex surface topology tables for swept candidate queries (`mjcCandSurf`).
///
/// Dimension-1 and dimension-2 flexes read element and edge connectivity directly from [`MjModel`];
/// dimension-3 boundary shell tables are built lazily when a 3D flex enters a live candidate pair.
#[derive(Clone, Debug, Default)]
pub struct CandSurf {
    /// `true` for 3D tetrahedral flexes whose boundary shell tables are populated lazily.
    pub is_dim3: bool,
    /// `true` once surface tables are ready (`true` upfront for dim 1/2, set on demand for dim 3).
    pub built: bool,
    /// `true` when every vertex of this flex carries the same radius within the current query.
    pub rad_unif: bool,
    /// Number of surface edges per surface element (`3` for dim >= 2, `1` for dim 1).
    pub ned: usize,
    /// Number of surface edges (`flex_edgenum` for dim 1/2, deduplicated shell edges for dim 3).
    pub edgenum: usize,
    /// Deduplicated boundary shell edge vertex pairs (`2 * edgenum`, dim 3 only).
    pub sedge: Vec<i32>,
    /// Boundary shell edge indices per shell triangle (`3 * shellnum`, dim 3 only).
    pub striedge: Vec<i32>,
    /// Up to 4 boundary shell triangle indices per tetrahedron (`4 * elemnum`, dim 3 only).
    pub tet_tri: Vec<i32>,
    /// Boundary shell triangle count (`0..=4`) per tetrahedron (`elemnum`, dim 3 only).
    pub tet_cnt: Vec<u8>,
}

/// Per-step broadphase topology and scratch buffers hoisted across repeated [`candidates_topo`]
/// queries within one timestep (`mjcCandTopo`).
#[derive(Clone, Debug, Default)]
pub struct CandTopo {
    /// Number of participating flexes in `flist`.
    pub nfd: usize,
    /// Total number of flex vertices across participating flexes.
    pub nfv: usize,
    /// Maximum `flex_bvhnum` across participating flexes (at least `1`).
    pub maxbvh: usize,
    /// Maximum `flex_elemnum` across participating flexes (at least `1`).
    pub maxel: usize,
    /// Maximum surface edge count across participating flexes (at least `1`).
    pub maxen: usize,
    /// Per-flex dynamic-vertex presence flag (`nfd`).
    pub fdyn: Vec<bool>,
    /// Per-point boundary-surface membership mask (`Some` with length `nfv` when any flex has `dim == 3`).
    pub is_surf: Option<Vec<bool>>,
    /// Static flex-pair collision eligibility matrix (`nfd * nfd`).
    pub fok: Vec<bool>,
    /// Per-query active flex-pair filter after root-`AABB` culling (`nfd * nfd`).
    pub fok_live: Vec<bool>,
    /// Per-query flag indicating overlap with static geom corner/edge features (`nfd`).
    pub geom_live: Vec<bool>,
    /// Per-point interpolation cell lower bounds or primary shell-cage node triples (`Some` of length `nfv`).
    pub vcell_lo: Option<Vec<[i32; 3]>>,
    /// Per-point interpolation cell upper bounds (`Some` of length `nfv`).
    pub vcell_hi: Option<Vec<[i32; 3]>>,
    /// Owning body index of each point (`-1` for interpolated flex vertices).
    pub ptbody: Vec<i32>,
    /// Per-point sweep travel distance scratch (`nfv`).
    pub dl: Vec<Real>,
    /// Per-flex maximum vertex sweep travel scratch (`nfd`).
    pub fsweep: Vec<Real>,
    /// Per-flex maximum `BVH` configuration staleness scratch (`nfd`).
    pub fstale: Vec<Real>,
    /// Per-flex maximum vertex radius scratch (`nfd`).
    pub rmax: Vec<Real>,
    /// Per-flex dynamic-vertex `AABB` `[center(3), half(3), margin]` (`7 * nfd`; `margin < 0` when empty).
    pub fbox: Vec<Real>,
    /// Per-flex surface topology descriptors (`nfd`).
    pub surf: Vec<CandSurf>,
}

/// Thread-local recycling pool for [`CandTopo`] internal buffers across steps.
struct CandTopoPool {
    fdyn: Vec<bool>,
    is_surf: Vec<bool>,
    fok: Vec<bool>,
    fok_live: Vec<bool>,
    geom_live: Vec<bool>,
    vcell_lo: Vec<[i32; 3]>,
    vcell_hi: Vec<[i32; 3]>,
    ptbody: Vec<i32>,
    dl: Vec<Real>,
    fsweep: Vec<Real>,
    fstale: Vec<Real>,
    rmax: Vec<Real>,
    fbox: Vec<Real>,
    surf: Vec<CandSurf>,
}

impl CandTopoPool {
    const fn empty() -> Self {
        Self {
            fdyn: Vec::new(),
            is_surf: Vec::new(),
            fok: Vec::new(),
            fok_live: Vec::new(),
            geom_live: Vec::new(),
            vcell_lo: Vec::new(),
            vcell_hi: Vec::new(),
            ptbody: Vec::new(),
            dl: Vec::new(),
            fsweep: Vec::new(),
            fstale: Vec::new(),
            rmax: Vec::new(),
            fbox: Vec::new(),
            surf: Vec::new(),
        }
    }
}

thread_local! {
    static CAND_TOPO_POOL: RefCell<CandTopoPool> = const { RefCell::new(CandTopoPool::empty()) };
}

#[inline]
fn recycle_vec<T>(dst: &mut Vec<T>, src: &mut Vec<T>) {
    if src.capacity() > dst.capacity() {
        *dst = core::mem::take(src);
    }
}

#[inline]
fn take_base_topo_pool() -> CandTopoPool {
    CAND_TOPO_POOL.with(|cell| match cell.try_borrow_mut() {
        Ok(mut pool) => CandTopoPool {
            fdyn: core::mem::take(&mut pool.fdyn),
            is_surf: Vec::new(),
            fok: core::mem::take(&mut pool.fok),
            fok_live: core::mem::take(&mut pool.fok_live),
            geom_live: core::mem::take(&mut pool.geom_live),
            vcell_lo: Vec::new(),
            vcell_hi: Vec::new(),
            ptbody: core::mem::take(&mut pool.ptbody),
            dl: core::mem::take(&mut pool.dl),
            fsweep: core::mem::take(&mut pool.fsweep),
            fstale: core::mem::take(&mut pool.fstale),
            rmax: core::mem::take(&mut pool.rmax),
            fbox: core::mem::take(&mut pool.fbox),
            surf: core::mem::take(&mut pool.surf),
        },
        Err(_) => CandTopoPool::empty(),
    })
}

#[inline]
fn take_pool_is_surf() -> Vec<bool> {
    CAND_TOPO_POOL.with(|cell| match cell.try_borrow_mut() {
        Ok(mut pool) => core::mem::take(&mut pool.is_surf),
        Err(_) => Vec::new(),
    })
}

#[inline]
fn take_pool_vcell() -> (Vec<[i32; 3]>, Vec<[i32; 3]>) {
    CAND_TOPO_POOL.with(|cell| match cell.try_borrow_mut() {
        Ok(mut pool) => (
            core::mem::take(&mut pool.vcell_lo),
            core::mem::take(&mut pool.vcell_hi),
        ),
        Err(_) => (Vec::new(), Vec::new()),
    })
}

impl Drop for CandTopo {
    fn drop(&mut self) {
        let _ = CAND_TOPO_POOL.try_with(|cell| {
            if let Ok(mut pool) = cell.try_borrow_mut() {
                recycle_vec(&mut pool.fdyn, &mut self.fdyn);
                if let Some(mut v) = self.is_surf.take() {
                    recycle_vec(&mut pool.is_surf, &mut v);
                }
                recycle_vec(&mut pool.fok, &mut self.fok);
                recycle_vec(&mut pool.fok_live, &mut self.fok_live);
                recycle_vec(&mut pool.geom_live, &mut self.geom_live);
                if let Some(mut v) = self.vcell_lo.take() {
                    recycle_vec(&mut pool.vcell_lo, &mut v);
                }
                if let Some(mut v) = self.vcell_hi.take() {
                    recycle_vec(&mut pool.vcell_hi, &mut v);
                }
                recycle_vec(&mut pool.ptbody, &mut self.ptbody);
                recycle_vec(&mut pool.dl, &mut self.dl);
                recycle_vec(&mut pool.fsweep, &mut self.fsweep);
                recycle_vec(&mut pool.fstale, &mut self.fstale);
                recycle_vec(&mut pool.rmax, &mut self.rmax);
                recycle_vec(&mut pool.fbox, &mut self.fbox);
                recycle_vec(&mut pool.surf, &mut self.surf);
            }
        });
    }
}

// ------------------------------ Distance & static-geom feature kernels ------------------------------

/// Closest-point distance from point `p` to triangle `(a, b, c)`, writing closest point `cp` and
/// barycentric weights `w` (`mjc_PtTri`).
pub fn pt_tri(
    p: &[Real; 3],
    a: &[Real; 3],
    b: &[Real; 3],
    c: &[Real; 3],
    cp: &mut [Real; 3],
    w: &mut [Real; 3],
) -> Real {
    *w = tri_weights(p, a, b, c);
    for k in 0..3 {
        cp[k] = w[0] * a[k] + w[1] * b[k] + w[2] * c[k];
    }
    let dd = sub3(p, cp);
    dot3(&dd, &dd).sqrt()
}

/// Closest distance between segment `(p1, p2)` and segment `(q1, q2)`, writing closest points
/// `cp1`, `cp2` and line parameters `st = [s, t]` (`mjc_SegSeg`).
pub fn seg_seg(
    p1: &[Real; 3],
    p2: &[Real; 3],
    q1: &[Real; 3],
    q2: &[Real; 3],
    cp1: &mut [Real; 3],
    cp2: &mut [Real; 3],
    st: &mut [Real; 2],
) -> Real {
    let mut w: [Real; 4] = [0.0; 4];
    let _ = seg_weights(&mut w, p1, p2, q1, q2);
    st[0] = w[0];
    st[1] = w[1];
    for k in 0..3 {
        cp1[k] = p1[k] + st[0] * (p2[k] - p1[k]);
        cp2[k] = q1[k] + st[1] * (q2[k] - q1[k]);
    }
    let dd = sub3(cp1, cp2);
    dot3(&dd, &dd).sqrt()
}

/// Return `true` if `geom_type` is supported by [`geom_dist`] and continuous collision
/// (`Plane`, `Sphere`, `Capsule`, `Ellipsoid`, `Cylinder`, `Box`, `Mesh`; `mjc_GeomSupported`).
#[inline]
#[must_use]
pub fn geom_supported(geom_type: i32) -> bool {
    matches!(
        GeomType::try_from(geom_type),
        Ok(GeomType::Plane
            | GeomType::Sphere
            | GeomType::Capsule
            | GeomType::Ellipsoid
            | GeomType::Cylinder
            | GeomType::Box
            | GeomType::Mesh)
    )
}

/// Signed distance (positive outside) and outward unit normal `n` from static geom `gi` at pose
/// `(gpos, gmat)` to world point `x`, returning a large sentinel beyond `distmax` (`mjc_GeomDist`).
#[allow(clippy::float_cmp)]
pub fn geom_dist(
    model: &MjModel,
    gi: usize,
    gpos: &[Real; 3],
    gmat: &[Real; 9],
    x: &[Real; 3],
    n: &mut [Real; 3],
    distmax: Real,
) -> Real {
    let gtype = GeomType::try_from(model.geom_type[gi]);
    let size = slice3(&model.geom_size, 3 * gi);
    let dx = [x[0] - gpos[0], x[1] - gpos[1], x[2] - gpos[2]];
    *n = [0.0, 0.0, 1.0];

    if gtype == Ok(GeomType::Plane) {
        *n = [gmat[2], gmat[5], gmat[8]];
        return dot3(n, &dx);
    }
    if gtype == Ok(GeomType::Sphere) {
        let l = dot3(&dx, &dx).sqrt();
        if l < f64_to_real(1e-12) {
            return -size[0];
        }
        *n = scl3(&dx, 1.0 / l);
        return l - size[0];
    }

    let p = mul_mat_t_vec3(gmat, &dx);
    let mut nl: [Real; 3] = [0.0, 0.0, 0.0];
    let dist = match gtype {
        Ok(GeomType::Capsule) => {
            let hz = size[1];
            let zc = if p[2] > hz {
                hz
            } else if p[2] < -hz {
                -hz
            } else {
                p[2]
            };
            let q = [p[0], p[1], p[2] - zc];
            let l = dot3(&q, &q).sqrt();
            if l < f64_to_real(1e-12) {
                nl[0] = 1.0;
            } else {
                nl = scl3(&q, 1.0 / l);
            }
            l - size[0]
        }
        Ok(GeomType::Box) => {
            let mut q: [Real; 3] = [0.0; 3];
            let mut outside = false;
            for k in 0..3 {
                let c = if p[k] > size[k] {
                    size[k]
                } else if p[k] < -size[k] {
                    -size[k]
                } else {
                    p[k]
                };
                q[k] = p[k] - c;
                if q[k] != 0.0 {
                    outside = true;
                }
            }
            if outside {
                let l = dot3(&q, &q).sqrt();
                nl = scl3(&q, 1.0 / l);
                l
            } else {
                let mut ax = 0_usize;
                let mut best = MJ_CONT_INF;
                for k in 0..3 {
                    let abs_pk = if p[k] < 0.0 { -p[k] } else { p[k] };
                    let pen = size[k] - abs_pk;
                    if pen < best {
                        best = pen;
                        ax = k;
                    }
                }
                nl[ax] = if p[ax] > 0.0 { 1.0 } else { -1.0 };
                -best
            }
        }
        Ok(GeomType::Mesh | GeomType::Cylinder | GeomType::Ellipsoid) => {
            if gtype == Ok(GeomType::Mesh) {
                let meshid = idx(model.geom_dataid[gi]);
                if model.mesh_polynum[meshid] <= 0 {
                    return MJ_CONT_INF;
                }
            }
            let mut obj_pt = init_ccd_obj(model, None, -1, 0.0);
            obj_pt.pos = *x;
            obj_pt.vertindex = 0;
            obj_pt.set_point_support();

            let mut obj_geom = init_ccd_obj(model, None, to_i32(gi), 0.0);
            obj_geom.pos = *gpos;
            obj_geom.mat = *gmat;

            let mut x1 = *x;
            let mut x2 = *gpos;
            let max_iter = usize::try_from(model.opt.ccd_iterations.max(0)).unwrap_or(0);
            let gdist = gjk(
                &mut obj_pt,
                &mut obj_geom,
                &mut x1,
                &mut x2,
                distmax,
                model.opt.ccd_tolerance,
                max_iter,
            );
            if gdist > distmax {
                return MJ_CONT_INF;
            }
            if gdist > 0.0 {
                let mut diff = [x[0] - x2[0], x[1] - x2[1], x[2] - x2[2]];
                if normalize3(&mut diff) > 0.0 {
                    *n = diff;
                    return gdist;
                }
            }

            // Inside or on surface: closed-form penetration depth and outward local normal.
            if gtype == Ok(GeomType::Mesh) {
                let meshid = idx(model.geom_dataid[gi]);
                let vbase = 3 * adr_or_zero(model.mesh_vertadr[meshid]);
                let polyadr = adr_or_zero(model.mesh_polyadr[meshid]);
                let pn = idx(model.mesh_polynum[meshid]);
                let mut best_dist = -MJ_CONT_INF;
                let mut bestn = slice3(&model.mesh_polynormal, 3 * polyadr);
                for i in 0..pn {
                    let pnl = slice3(&model.mesh_polynormal, 3 * (polyadr + i));
                    let pv = idx(model.mesh_polyvert[idx(model.mesh_polyvertadr[polyadr + i])]);
                    let v0 = vbase + 3 * pv;
                    let c = pnl[0] * f32_to_real(model.mesh_vert[v0])
                        + pnl[1] * f32_to_real(model.mesh_vert[v0 + 1])
                        + pnl[2] * f32_to_real(model.mesh_vert[v0 + 2]);
                    let dd = dot3(&pnl, &p) - c;
                    if dd > best_dist {
                        best_dist = dd;
                        bestn = pnl;
                    }
                }
                nl = bestn;
                best_dist
            } else if gtype == Ok(GeomType::Cylinder) {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let pr = size[0] - r;
                let pz = size[1] - p[2].abs();
                if pr < pz {
                    if r > MJ_MINVAL {
                        nl[0] = p[0] / r;
                        nl[1] = p[1] / r;
                    } else {
                        nl[0] = 1.0;
                    }
                    -pr
                } else {
                    nl[2] = if p[2] >= 0.0 { 1.0 } else { -1.0 };
                    -pz
                }
            } else {
                let q = [p[0] / size[0], p[1] / size[1], p[2] / size[2]];
                let qnorm = norm3(&q);
                let smin = mju_min(size[0], mju_min(size[1], size[2]));
                let d = (qnorm - 1.0) * smin;
                nl[0] = p[0] / (size[0] * size[0]);
                nl[1] = p[1] / (size[1] * size[1]);
                nl[2] = p[2] / (size[2] * size[2]);
                if normalize3(&mut nl) == 0.0 {
                    nl[0] = 0.0;
                    nl[2] = 1.0;
                }
                d
            }
        }
        _ => return MJ_CONT_INF,
    };

    *n = mul_mat_vec3(gmat, &nl);
    dist
}

/// Radius carried by a static geom's point/edge features (`size[0]` for spheres and capsules,
/// `0` otherwise; `featRadius`).
#[inline]
fn feat_radius(model: &MjModel, gi: i32) -> Real {
    let Ok(gu) = usize::try_from(gi) else {
        return 0.0;
    };
    match GeomType::try_from(model.geom_type[gu]) {
        Ok(GeomType::Sphere | GeomType::Capsule) => model.geom_size[3 * gu],
        _ => 0.0,
    }
}

/// Write world-space corner features of geom `gi` at pose `(gpos, gmat)` into `out` (`3 * count`
/// scalars: sphere center, capsule endpoints, 8 box corners, or mesh vertices), returning the
/// feature count (`mjc_GeomVerts`).
pub fn geom_verts(
    model: &MjModel,
    gi: usize,
    gpos: &[Real; 3],
    gmat: &[Real; 9],
    out: &mut [Real],
) -> usize {
    match GeomType::try_from(model.geom_type[gi]) {
        Ok(GeomType::Sphere) => {
            out[0..3].copy_from_slice(gpos);
            1
        }
        Ok(GeomType::Capsule) => {
            let axis = [0.0, 0.0, model.geom_size[3 * gi + 1]];
            let wa = mul_mat_vec3(gmat, &axis);
            for k in 0..3 {
                out[k] = gpos[k] - wa[k];
                out[3 + k] = gpos[k] + wa[k];
            }
            2
        }
        Ok(GeomType::Box) => {
            let size = slice3(&model.geom_size, 3 * gi);
            let mut n = 0_usize;
            for sx in [-1_i32, 1] {
                for sy in [-1_i32, 1] {
                    for sz in [-1_i32, 1] {
                        let loc = [
                            i32_to_real(sx) * size[0],
                            i32_to_real(sy) * size[1],
                            i32_to_real(sz) * size[2],
                        ];
                        let wc = mul_mat_vec3(gmat, &loc);
                        for k in 0..3 {
                            out[3 * n + k] = gpos[k] + wc[k];
                        }
                        n += 1;
                    }
                }
            }
            n
        }
        Ok(GeomType::Mesh) => {
            let mid = idx(model.geom_dataid[gi]);
            let nv = idx(model.mesh_vertnum[mid]);
            let vbase = 3 * adr_or_zero(model.mesh_vertadr[mid]);
            let vb = &model.mesh_vert[vbase..];
            for i in 0..nv {
                let lv = [
                    f32_to_real(vb[3 * i]),
                    f32_to_real(vb[3 * i + 1]),
                    f32_to_real(vb[3 * i + 2]),
                ];
                let wv = mul_mat_vec3(gmat, &lv);
                for k in 0..3 {
                    out[3 * i + k] = gpos[k] + wv[k];
                }
            }
            nv
        }
        _ => 0,
    }
}

/// Write world-space edge features of geom `gi` at pose `(gpos, gmat)` into `out` (`6 * count`
/// scalars: capsule axis, 12 box edges, or deduplicated mesh hull polygon edges), returning the
/// edge count (`mjc_GeomEdges`).
pub fn geom_edges(
    model: &MjModel,
    gi: usize,
    gpos: &[Real; 3],
    gmat: &[Real; 9],
    out: &mut [Real],
) -> usize {
    match GeomType::try_from(model.geom_type[gi]) {
        Ok(GeomType::Capsule) => usize::from(geom_verts(model, gi, gpos, gmat, out) == 2),
        Ok(GeomType::Box) => {
            let size = slice3(&model.geom_size, 3 * gi);
            let mut n = 0_usize;
            for axis in 0..3 {
                let a1 = (axis + 1) % 3;
                let a2 = (axis + 2) % 3;
                for s1 in [-1_i32, 1] {
                    for s2 in [-1_i32, 1] {
                        let mut lo: [Real; 3] = [0.0; 3];
                        let mut hi: [Real; 3] = [0.0; 3];
                        lo[axis] = -size[axis];
                        hi[axis] = size[axis];
                        let v1 = i32_to_real(s1) * size[a1];
                        let v2 = i32_to_real(s2) * size[a2];
                        lo[a1] = v1;
                        hi[a1] = v1;
                        lo[a2] = v2;
                        hi[a2] = v2;
                        let w1 = mul_mat_vec3(gmat, &lo);
                        let w2 = mul_mat_vec3(gmat, &hi);
                        for k in 0..3 {
                            out[6 * n + k] = gpos[k] + w1[k];
                            out[6 * n + 3 + k] = gpos[k] + w2[k];
                        }
                        n += 1;
                    }
                }
            }
            n
        }
        Ok(GeomType::Mesh) => {
            let mid = idx(model.geom_dataid[gi]);
            let vbase = 3 * adr_or_zero(model.mesh_vertadr[mid]);
            let vb = &model.mesh_vert[vbase..];
            let pa = adr_or_zero(model.mesh_polyadr[mid]);
            let pn = idx(model.mesh_polynum[mid]);
            let mut n = 0_usize;
            for p in 0..pn {
                let adr = idx(model.mesh_polyvertadr[pa + p]);
                let nvp = idx(model.mesh_polyvertnum[pa + p]);
                for j in 0..nvp {
                    let a = model.mesh_polyvert[adr + j];
                    let b = model.mesh_polyvert[adr + (j + 1) % nvp];
                    if a >= b {
                        continue;
                    }
                    let (au, bu) = (idx(a), idx(b));
                    let la = [
                        f32_to_real(vb[3 * au]),
                        f32_to_real(vb[3 * au + 1]),
                        f32_to_real(vb[3 * au + 2]),
                    ];
                    let lb = [
                        f32_to_real(vb[3 * bu]),
                        f32_to_real(vb[3 * bu + 1]),
                        f32_to_real(vb[3 * bu + 2]),
                    ];
                    let wa = mul_mat_vec3(gmat, &la);
                    let wb = mul_mat_vec3(gmat, &lb);
                    for k in 0..3 {
                        out[6 * n + k] = gpos[k] + wa[k];
                        out[6 * n + 3 + k] = gpos[k] + wb[k];
                    }
                    n += 1;
                }
            }
            n
        }
        _ => 0,
    }
}

// ------------------------------ Pair standoff, band, gap & deformable CCD ------------------------------

/// Contact rest standoff `min(band, cap)` for a pair with detection band `band` and ceiling `cap`
/// (`mjc_standoff`).
#[inline]
#[must_use]
pub fn standoff(band: Real, cap: Real) -> Real {
    if band < cap { band } else { cap }
}

#[inline]
fn gap_normal(n: &mut [Real; 3], p1: &[Real; 3], p2: &[Real; 3], dd: Real) {
    if dd < MJ_MINVAL {
        *n = [0.0, 0.0, 0.0];
        return;
    }
    for k in 0..3 {
        n[k] = (p1[k] - p2[k]) / dd;
    }
}

/// Evaluate the midsurface gap of `pair` at configuration `x`, populating gradient direction `n`,
/// involved flex point indices `idv[..nidx]`, and barycentric weights `cw[..nidx]`, and returning
/// `(gap, nidx)` (`mjc_pairGap`).
pub fn pair_gap(
    pair: &FlexPair,
    model: &MjModel,
    data: &MjData,
    x: &[Real],
    gv: &[Real],
    ge: &[Real],
    radii: &[Real],
    n: &mut [Real; 3],
    idv: &mut [i32; 4],
    cw: &mut [Real; 4],
    cutoff: Real,
) -> (Real, usize) {
    match pair.pair_type {
        FlexPairType::FlexVertTri => {
            let (v, a, b, c) = (pair.idx[0], pair.idx[1], pair.idx[2], pair.idx[3]);
            let xv = slice3(x, 3 * idx(v));
            let xa = slice3(x, 3 * idx(a));
            let xb = slice3(x, 3 * idx(b));
            let xc = slice3(x, 3 * idx(c));
            let mut cp: [Real; 3] = [0.0; 3];
            let mut w: [Real; 3] = [0.0; 3];
            let dd = pt_tri(&xv, &xa, &xb, &xc, &mut cp, &mut w);
            gap_normal(n, &xv, &cp, dd);
            *idv = [v, a, b, c];
            *cw = [1.0, -w[0], -w[1], -w[2]];
            (dd, 4)
        }
        FlexPairType::FlexEdgeEdge => {
            let (a1, b1, a2, b2) = (pair.idx[0], pair.idx[1], pair.idx[2], pair.idx[3]);
            let p1 = slice3(x, 3 * idx(a1));
            let p2 = slice3(x, 3 * idx(b1));
            let q1 = slice3(x, 3 * idx(a2));
            let q2 = slice3(x, 3 * idx(b2));
            let mut cp1: [Real; 3] = [0.0; 3];
            let mut cp2: [Real; 3] = [0.0; 3];
            let mut st: [Real; 2] = [0.0; 2];
            let dd = seg_seg(&p1, &p2, &q1, &q2, &mut cp1, &mut cp2, &mut st);
            gap_normal(n, &cp1, &cp2, dd);
            *idv = [a1, b1, a2, b2];
            *cw = [1.0 - st[0], st[0], -(1.0 - st[1]), -st[1]];
            (dd, 4)
        }
        FlexPairType::FlexVertGeom => {
            let v = pair.idx[0];
            let vu = idx(v);
            let gi = idx(pair.g);
            let gpos = slice3(&data.geom_xpos, 3 * gi);
            let gmat = slice9(&data.geom_xmat, 9 * gi);
            let xv = slice3(x, 3 * vu);
            let dd = geom_dist(model, gi, &gpos, &gmat, &xv, n, cutoff + radii[vu]);
            idv[0] = v;
            cw[0] = 1.0;
            (dd, 1)
        }
        FlexPairType::GeomCornerTri => {
            let corner = slice3(gv, 3 * idx(pair.idx[0]));
            let (a, b, c) = (pair.idx[1], pair.idx[2], pair.idx[3]);
            let xa = slice3(x, 3 * idx(a));
            let xb = slice3(x, 3 * idx(b));
            let xc = slice3(x, 3 * idx(c));
            let mut cp: [Real; 3] = [0.0; 3];
            let mut w: [Real; 3] = [0.0; 3];
            let dd = pt_tri(&corner, &xa, &xb, &xc, &mut cp, &mut w);
            gap_normal(n, &corner, &cp, dd);
            idv[0] = a;
            idv[1] = b;
            idv[2] = c;
            cw[0] = -w[0];
            cw[1] = -w[1];
            cw[2] = -w[2];
            (dd - feat_radius(model, pair.g), 3)
        }
        FlexPairType::GeomEdgeEdge | FlexPairType::GeomCornerEdge => {
            let i0 = idx(pair.idx[0]);
            let (p1, p2) = if pair.pair_type == FlexPairType::GeomEdgeEdge {
                (slice3(ge, 6 * i0), slice3(ge, 6 * i0 + 3))
            } else {
                let c = slice3(gv, 3 * i0);
                (c, c)
            };
            let (a, b) = (pair.idx[1], pair.idx[2]);
            let xa = slice3(x, 3 * idx(a));
            let xb = slice3(x, 3 * idx(b));
            let mut cp1: [Real; 3] = [0.0; 3];
            let mut cp2: [Real; 3] = [0.0; 3];
            let mut st: [Real; 2] = [0.0; 2];
            let dd = seg_seg(&p1, &p2, &xa, &xb, &mut cp1, &mut cp2, &mut st);
            gap_normal(n, &cp1, &cp2, dd);
            idv[0] = a;
            idv[1] = b;
            cw[0] = -(1.0 - st[1]);
            cw[1] = -st[1];
            (dd - feat_radius(model, pair.g), 2)
        }
    }
}

/// Copy the participating flex free-point indices of `pair` (excluding fixed geom features) into
/// `v[..nv]`, returning `nv` (`1..=4`, `mjc_pairVerts`).
#[inline]
pub fn pair_verts(v: &mut [i32; 4], pair: &FlexPair) -> usize {
    let (nv, off) = match pair.pair_type {
        FlexPairType::FlexVertTri | FlexPairType::FlexEdgeEdge => (4, 0),
        FlexPairType::FlexVertGeom => (1, 0),
        FlexPairType::GeomCornerTri => (3, 1),
        FlexPairType::GeomEdgeEdge | FlexPairType::GeomCornerEdge => (2, 1),
    };
    v[..nv].copy_from_slice(&pair.idx[off..off + nv]);
    nv
}

/// Per-pair barrier activation band: `min` over positive flex participant radii and global `band`,
/// ignoring zero radii when another participant carries a positive radius (`mjc_pairBand`).
#[must_use]
pub fn pair_band(pair: &FlexPair, radii: &[Real], band: Real) -> Real {
    let mut vv = [0_i32; 4];
    let nvv = pair_verts(&mut vv, pair);
    let mut g = band;
    let mut has_pos = false;
    for &vi in &vv[..nvv] {
        if radii[idx(vi)] > 0.0 {
            has_pos = true;
        }
    }
    for &vi in &vv[..nvv] {
        let r = radii[idx(vi)];
        if (!has_pos || r > 0.0) && r < g {
            g = r;
        }
    }
    g
}

#[inline]
fn pair_band_upper(r: Real, rmax_other: Real, band: Real) -> Real {
    let rb = if r > 0.0 { r } else { rmax_other };
    if rb > 0.0 { mju_min(band, rb) } else { 0.0 }
}

#[allow(clippy::float_cmp)]
fn con_gap_adv(
    con: &FlexPair,
    model: &MjModel,
    data: &MjData,
    x: &[Real],
    dxw: &[Real],
    t: Real,
    gv: &[Real],
    ge: &[Real],
    _radii: &[Real],
) -> Real {
    let mut v = [0_i32; 4];
    let nv = pair_verts(&mut v, con);
    let mut p: [[Real; 3]; 4] = [[0.0; 3]; 4];

    // Match C's explicit zero check so `x + t * dk` cannot contract into an FMA.
    for q in 0..nv {
        let base = 3 * idx(v[q]);
        for k in 0..3 {
            let dk = dxw[base + k];
            #[allow(clippy::float_cmp)]
            {
                p[q][k] = x[base + k] + if dk == 0.0 { 0.0 } else { t * dk };
            }
        }
    }

    let mut cp: [Real; 3] = [0.0; 3];
    let mut w: [Real; 3] = [0.0; 3];
    let mut c1: [Real; 3] = [0.0; 3];
    let mut c2: [Real; 3] = [0.0; 3];
    let mut st: [Real; 2] = [0.0; 2];
    match con.pair_type {
        FlexPairType::FlexVertTri => pt_tri(&p[0], &p[1], &p[2], &p[3], &mut cp, &mut w),
        FlexPairType::FlexEdgeEdge => {
            seg_seg(&p[0], &p[1], &p[2], &p[3], &mut c1, &mut c2, &mut st)
        }
        FlexPairType::FlexVertGeom => {
            let gi = idx(con.g);
            let gpos = slice3(&data.geom_xpos, 3 * gi);
            let gmat = slice9(&data.geom_xmat, 9 * gi);
            let mut nn: [Real; 3] = [0.0; 3];
            geom_dist(model, gi, &gpos, &gmat, &p[0], &mut nn, MJ_CONT_INF)
        }
        FlexPairType::GeomCornerTri => {
            let corner = slice3(gv, 3 * idx(con.idx[0]));
            pt_tri(&corner, &p[0], &p[1], &p[2], &mut cp, &mut w) - feat_radius(model, con.g)
        }
        FlexPairType::GeomEdgeEdge => {
            let i0 = idx(con.idx[0]);
            let eg0 = slice3(ge, 6 * i0);
            let eg1 = slice3(ge, 6 * i0 + 3);
            seg_seg(&eg0, &eg1, &p[0], &p[1], &mut c1, &mut c2, &mut st) - feat_radius(model, con.g)
        }
        FlexPairType::GeomCornerEdge => {
            let corner = slice3(gv, 3 * idx(con.idx[0]));
            seg_seg(&corner, &corner, &p[0], &p[1], &mut c1, &mut c2, &mut st)
                - feat_radius(model, con.g)
        }
    }
}

/// Conservative advancement over candidate deformable pairs: returns the largest step fraction
/// `alpha` in `[0, 1]` along displacement `dxw` from `x` that keeps every positive initial gap
/// `cgap[c]` above `20%` of its initial value (`mjc_advance`).
///
/// Optionally writes `approut[c] = 1` for pairs whose full step enters the active closing zone
/// and `toiout[c]` with each pair's individual time of impact (`1.0` when non-colliding).
#[must_use]
pub fn advance(
    model: &MjModel,
    data: &MjData,
    x: &[Real],
    dxw: &[Real],
    gv: &[Real],
    ge: &[Real],
    radii: &[Real],
    nfv: usize,
    cand: &[FlexPair],
    cgap: &[Real],
    pt2flex: &[i32],
    approut: Option<&mut [i32]>,
    toiout: Option<&mut [Real]>,
) -> Real {
    let mut approut = approut;
    let mut toiout = toiout;
    let ncand = cand.len();
    let mut alpha: Real = 1.0;

    if let Some(app) = approut.as_deref_mut() {
        app[..ncand].fill(0);
    }
    if let Some(toi) = toiout.as_deref_mut() {
        toi[..ncand].fill(1.0);
    }

    let nfv_i32 = to_i32(nfv);
    for (c, con) in cand.iter().enumerate() {
        let g0 = cgap[c];
        if g0 <= 0.0 {
            continue;
        }

        let other = if con.pair_type == FlexPairType::FlexVertTri {
            con.idx[1]
        } else {
            con.idx[2]
        };
        let is_self = matches!(
            con.pair_type,
            FlexPairType::FlexVertTri | FlexPairType::FlexEdgeEdge
        ) && con.idx[0] >= 0
            && con.idx[0] < nfv_i32
            && other >= 0
            && other < nfv_i32
            && pt2flex[idx(con.idx[0])] == pt2flex[idx(other)];

        let mut v = [0_i32; 4];
        let nv = pair_verts(&mut v, con);
        let l = if is_self {
            let mut dp: [[Real; 3]; 4] = [[0.0; 3]; 4];
            let mut mean: [Real; 3] = [0.0; 3];
            for q in 0..nv {
                let base = 3 * idx(v[q]);
                dp[q].copy_from_slice(&dxw[base..base + 3]);
                for k in 0..3 {
                    mean[k] += dp[q][k];
                }
            }
            let nv_r = usize_to_real(nv);
            for k in 0..3 {
                mean[k] /= nv_r;
            }
            for q in 0..nv {
                for k in 0..3 {
                    dp[q][k] -= mean[k];
                }
            }
            if con.pair_type == FlexPairType::FlexVertTri {
                let a2 = dot3(&dp[0], &dp[0]);
                let mut b2: Real = 0.0;
                for q in 1..4 {
                    let s2 = dot3(&dp[q], &dp[q]);
                    if s2 > b2 {
                        b2 = s2;
                    }
                }
                (if a2 > 0.0 { a2.sqrt() } else { 0.0 }) + (if b2 > 0.0 { b2.sqrt() } else { 0.0 })
            } else {
                let mut a2: Real = 0.0;
                let mut b2: Real = 0.0;
                for q in 0..2 {
                    let s2 = dot3(&dp[q], &dp[q]);
                    if s2 > a2 {
                        a2 = s2;
                    }
                }
                for q in 2..4 {
                    let s2 = dot3(&dp[q], &dp[q]);
                    if s2 > b2 {
                        b2 = s2;
                    }
                }
                (if a2 > 0.0 { a2.sqrt() } else { 0.0 }) + (if b2 > 0.0 { b2.sqrt() } else { 0.0 })
            }
        } else if con.pair_type == FlexPairType::FlexVertTri {
            let p0 = slice3(dxw, 3 * idx(v[0]));
            let a2 = dot3(&p0, &p0);
            let mut b2: Real = 0.0;
            for q in 1..4 {
                let pq = slice3(dxw, 3 * idx(v[q]));
                let s2 = dot3(&pq, &pq);
                if s2 > b2 {
                    b2 = s2;
                }
            }
            (if a2 > 0.0 { a2.sqrt() } else { 0.0 }) + (if b2 > 0.0 { b2.sqrt() } else { 0.0 })
        } else if con.pair_type == FlexPairType::FlexEdgeEdge {
            let mut a2: Real = 0.0;
            let mut b2: Real = 0.0;
            for q in 0..2 {
                let pq = slice3(dxw, 3 * idx(v[q]));
                let s2 = dot3(&pq, &pq);
                if s2 > a2 {
                    a2 = s2;
                }
            }
            for q in 2..4 {
                let pq = slice3(dxw, 3 * idx(v[q]));
                let s2 = dot3(&pq, &pq);
                if s2 > b2 {
                    b2 = s2;
                }
            }
            (if a2 > 0.0 { a2.sqrt() } else { 0.0 }) + (if b2 > 0.0 { b2.sqrt() } else { 0.0 })
        } else {
            let mut l2: Real = 0.0;
            for q in 0..nv {
                let pq = slice3(dxw, 3 * idx(v[q]));
                let s2 = dot3(&pq, &pq);
                if s2 > l2 {
                    l2 = s2;
                }
            }
            if l2 > 0.0 { l2.sqrt() } else { 0.0 }
        };

        if l < f64_to_real(1e-12) {
            continue;
        }
        if l <= f64_to_real(0.8) * g0 {
            continue;
        }
        if let Some(app) = approut.as_deref_mut() {
            app[c] = 1;
        }

        let gtarget = f64_to_real(0.2) * g0;
        let mut t: Real = 0.0;
        for it in 0..32 {
            let g = if it == 0 {
                g0
            } else {
                con_gap_adv(con, model, data, x, dxw, t, gv, ge, radii)
            };
            let room = g - gtarget;
            if room <= f64_to_real(1e-9) * g0 {
                break;
            }
            t += room / l;
            if t >= 1.0 {
                t = 1.0;
                break;
            }
        }
        if let Some(toi) = toiout.as_deref_mut() {
            toi[c] = t;
        }
        if t < alpha {
            alpha = t;
        }
    }
    alpha
}

// ------------------------------ Swept broadphase candidate generation ------------------------------

#[inline]
fn band_offset(con: &FlexPair, radii: &[Real]) -> Real {
    match con.pair_type {
        FlexPairType::FlexVertTri => radii[idx(con.idx[0])] + radii[idx(con.idx[1])],
        FlexPairType::FlexEdgeEdge => radii[idx(con.idx[0])] + radii[idx(con.idx[2])],
        FlexPairType::FlexVertGeom => radii[idx(con.idx[0])],
        FlexPairType::GeomCornerTri | FlexPairType::GeomEdgeEdge | FlexPairType::GeomCornerEdge => {
            radii[idx(con.idx[1])]
        }
    }
}

struct CandSink<'a> {
    out: &'a mut Vec<FlexPair>,
    full: bool,
}

impl CandSink<'_> {
    #[inline]
    fn push(&mut self, data: &mut MjData, con: FlexPair) {
        if self.full {
            return;
        }
        if data
            .arena
            .alloc_arena(size_of::<FlexPair>(), align_of::<FlexPair>())
            .is_err()
        {
            self.full = true;
            return;
        }
        self.out.push(con);
    }
}

#[inline]
fn pad_eps(v: Real) -> Real {
    v + (f64_to_real(1e-9) * v.abs() + f64_to_real(1e-12))
}

#[inline]
#[allow(clippy::float_cmp)]
fn pair_band4(pair_idx: &[i32; 4], radii: &[Real], band: Real) -> Real {
    let r0 = radii[idx(pair_idx[0])];
    let r1 = radii[idx(pair_idx[1])];
    let r2 = radii[idx(pair_idx[2])];
    let r3 = radii[idx(pair_idx[3])];
    if r0 == r1 && r1 == r2 && r2 == r3 {
        return if r0 < band { r0 } else { band };
    }
    let has_pos = r0 > 0.0 || r1 > 0.0 || r2 > 0.0 || r3 > 0.0;
    let mut g = band;
    if (!has_pos || r0 > 0.0) && r0 < g {
        g = r0;
    }
    if (!has_pos || r1 > 0.0) && r1 < g {
        g = r1;
    }
    if (!has_pos || r2 > 0.0) && r2 < g {
        g = r2;
    }
    if (!has_pos || r3 > 0.0) && r3 < g {
        g = r3;
    }
    g
}

#[inline]
#[allow(clippy::float_cmp)]
fn pair_band2(r0: Real, r1: Real, band: Real) -> Real {
    if r0 == r1 {
        return if r0 < band { r0 } else { band };
    }
    let has_pos = r0 > 0.0 || r1 > 0.0;
    let mut g = band;
    if (!has_pos || r0 > 0.0) && r0 < g {
        g = r0;
    }
    if (!has_pos || r1 > 0.0) && r1 < g {
        g = r1;
    }
    g
}

#[inline]
fn closing_bound2(pair_idx: &[i32; 4], n1: usize, dfrom: &[Real], dto: &[Real]) -> Real {
    let mut dv: [[Real; 3]; 4] = [[0.0; 3]; 4];
    for q in 0..4 {
        let vi = 3 * idx(pair_idx[q]);
        dv[q][0] = dto[vi] - dfrom[vi];
        dv[q][1] = dto[vi + 1] - dfrom[vi + 1];
        dv[q][2] = dto[vi + 2] - dfrom[vi + 2];
    }
    let mut bound2: Real = 0.0;
    for i in 0..n1 {
        for j in n1..4 {
            let d0 = dv[i][0] - dv[j][0];
            let d1 = dv[i][1] - dv[j][1];
            let d2 = dv[i][2] - dv[j][2];
            let l2 = d0 * d0 + d1 * d1 + d2 * d2;
            if l2 > bound2 {
                bound2 = l2;
            }
        }
    }
    bound2
}

#[inline]
#[allow(clippy::float_cmp)]
fn exceeds_sum_sq(d2: Real, m0e: Real, bound2: Real) -> bool {
    let m0e2 = m0e * m0e;
    if bound2 == 0.0 {
        return d2 > m0e2;
    }
    let b2e = bound2 * f64_to_real(1.0 + 2e-5) + f64_to_real(1e-24);
    let rem = d2 - m0e2 - b2e;
    rem > 0.0 && rem * rem > f64_to_real(4.0) * m0e2 * b2e * f64_to_real(1.0 + 1e-5)
}

#[allow(clippy::float_cmp)]
fn add_cand_ff(
    pair_type: FlexPairType,
    i0: i32,
    i1: i32,
    i2: i32,
    i3: i32,
    bo: Real,
    pb_hint: Real,
    dist2: Real,
    lim: Real,
    known_bound: Real,
    x: &[Real],
    radii: &[Real],
    dfrom: &[Real],
    dto: &[Real],
    ghat: Real,
    data: &mut MjData,
    sink: &mut CandSink<'_>,
) {
    if sink.full {
        return;
    }
    let n1 = if pair_type == FlexPairType::FlexEdgeEdge {
        2
    } else {
        1
    };
    let pair_idx = [i0, i1, i2, i3];
    let pb = if pb_hint >= 0.0 {
        pb_hint
    } else {
        pair_band4(&pair_idx, radii, ghat)
    };
    let m0 = bo + pb;
    #[cfg(feature = "single-precision")]
    let m0e = m0 * (1.0 + f64_to_real(1e-4)) + f64_to_real(1e-5);
    #[cfg(not(feature = "single-precision"))]
    let m0e = m0 * (1.0 + f64_to_real(1e-5)) + f64_to_real(1e-12);

    let mut have_bound = false;
    let mut bound2: Real = 0.0;
    if known_bound >= 0.0 {
        if pb_hint < 0.0 && dist2 > m0e * m0e {
            let mbe = m0e + known_bound * (1.0 + f64_to_real(1e-5));
            if dist2 > mbe * mbe {
                return;
            }
        }
    } else if dist2 > m0e * m0e {
        bound2 = closing_bound2(&pair_idx, n1, dfrom, dto);
        have_bound = true;
        if exceeds_sum_sq(dist2, m0e, bound2) {
            return;
        }
    }

    let dd2 = if pair_type == FlexPairType::FlexVertTri {
        let pv = slice3(x, 3 * idx(i0));
        let pa = slice3(x, 3 * idx(i1));
        let pbv = slice3(x, 3 * idx(i2));
        let pc = slice3(x, 3 * idx(i3));
        let w = tri_weights(&pv, &pa, &pbv, &pc);
        let d0 = pv[0] - (w[0] * pa[0] + w[1] * pbv[0] + w[2] * pc[0]);
        let d1 = pv[1] - (w[0] * pa[1] + w[1] * pbv[1] + w[2] * pc[1]);
        let d2 = pv[2] - (w[0] * pa[2] + w[1] * pbv[2] + w[2] * pc[2]);
        d0 * d0 + d1 * d1 + d2 * d2
    } else {
        let p1 = slice3(x, 3 * idx(i0));
        let p2 = slice3(x, 3 * idx(i1));
        let q1 = slice3(x, 3 * idx(i2));
        let q2 = slice3(x, 3 * idx(i3));
        let mut w: [Real; 4] = [0.0; 4];
        let _ = seg_weights(&mut w, &p1, &p2, &q1, &q2);
        let (s, t) = (w[0], w[1]);
        let d0 = (p1[0] + s * (p2[0] - p1[0])) - (q1[0] + t * (q2[0] - q1[0]));
        let d1 = (p1[1] + s * (p2[1] - p1[1])) - (q1[1] + t * (q2[1] - q1[1]));
        let d2 = (p1[2] + s * (p2[2] - p1[2])) - (q1[2] + t * (q2[2] - q1[2]));
        d0 * d0 + d1 * d1 + d2 * d2
    };
    if dd2 <= 0.0 {
        return;
    }
    let lim_sq = lim * (1.0 + f64_to_real(1e-5)) + f64_to_real(1e-12);
    if dd2 > lim_sq * lim_sq {
        return;
    }

    if known_bound >= 0.0 {
        let mbe = m0e + known_bound * (1.0 + f64_to_real(1e-5));
        if dd2 > mbe * mbe {
            return;
        }
        let g = dd2.sqrt();
        if g >= lim || g >= m0 + known_bound {
            return;
        }
    } else {
        if !have_bound && dd2 > m0e * m0e {
            bound2 = closing_bound2(&pair_idx, n1, dfrom, dto);
            have_bound = true;
        }
        if have_bound && exceeds_sum_sq(dd2, m0e, bound2) {
            return;
        }
        let g = dd2.sqrt();
        if g >= lim {
            return;
        }
        if g >= m0 {
            if !have_bound {
                bound2 = closing_bound2(&pair_idx, n1, dfrom, dto);
            }
            if bound2 == 0.0 || g >= m0 + bound2.sqrt() {
                return;
            }
        }
    }

    sink.push(
        data,
        FlexPair {
            pair_type,
            idx: pair_idx,
            g: -1,
        },
    );
}

fn add_cand(
    con: FlexPair,
    model: &MjModel,
    data: &mut MjData,
    x: &[Real],
    gv: &[Real],
    ge: &[Real],
    radii: &[Real],
    thresh: Real,
    dfrom: &[Real],
    dto: &[Real],
    ghat: Real,
    sink: &mut CandSink<'_>,
) {
    if sink.full {
        return;
    }
    let bo = band_offset(&con, radii);
    let mut n: [Real; 3] = [0.0; 3];
    let mut cw: [Real; 4] = [0.0; 4];
    let mut idv = [0_i32; 4];
    let (g, _) = pair_gap(
        &con, model, data, x, gv, ge, radii, &mut n, &mut idv, &mut cw, thresh,
    );
    if g >= bo + thresh {
        return;
    }

    let mut vv = [0_i32; 4];
    let nvv = pair_verts(&mut vv, &con);
    let mut bound2: Real = 0.0;
    for &vi in &vv[..nvv] {
        let base = 3 * idx(vi);
        let d0 = dto[base] - dfrom[base];
        let d1 = dto[base + 1] - dfrom[base + 1];
        let d2 = dto[base + 2] - dfrom[base + 2];
        let l2 = d0 * d0 + d1 * d1 + d2 * d2;
        if l2 > bound2 {
            bound2 = l2;
        }
    }
    let bound = if bound2 > 0.0 { bound2.sqrt() } else { 0.0 };
    let pb = pair_band(&con, radii, ghat);
    if g < bo + pb + bound {
        sink.push(data, con);
    }
}

#[inline]
fn aabb_hit(na: &[Real], cx: Real, cy: Real, cz: Real, hx: Real, hy: Real, hz: Real) -> bool {
    (na[0] - cx).abs() <= na[3] + hx
        && (na[1] - cy).abs() <= na[4] + hy
        && (na[2] - cz).abs() <= na[5] + hz
}

#[inline]
fn aabb_overlap(aa: &[Real], ab: &[Real], pad: Real) -> bool {
    (aa[0] - ab[0]).abs() <= aa[3] + ab[3] + pad
        && (aa[1] - ab[1]).abs() <= aa[4] + ab[4] + pad
        && (aa[2] - ab[2]).abs() <= aa[5] + ab[5] + pad
}

fn bvh_box(
    model: &MjModel,
    data: &MjData,
    f: usize,
    c: &[Real; 3],
    h: &[Real; 3],
    stack: &mut [i32],
    out: &mut [i32],
    maxout: usize,
) -> usize {
    let bvhadr_i = model.flex_bvhadr[f];
    if bvhadr_i < 0 {
        return 0;
    }
    let bvhadr = idx(bvhadr_i);
    let nbvhstatic = mjsize_usize(model.nbvhstatic);
    let aabb = &data.bvh_aabb_dyn[6 * (bvhadr - nbvhstatic)..];
    let (cx, cy, cz) = (c[0], c[1], c[2]);
    let (hx, hy, hz) = (h[0], h[1], h[2]);
    if !aabb_hit(aabb, cx, cy, cz, hx, hy, hz) {
        return 0;
    }
    let nodeid = &model.bvh_nodeid[bvhadr..];
    if nodeid[0] >= 0 {
        if maxout > 0 {
            out[0] = nodeid[0];
            return 1;
        }
        return 0;
    }
    let child = &model.bvh_child[2 * bvhadr..];
    let mut ns = 0_usize;
    let mut nout = 0_usize;
    stack[ns] = 0;
    ns += 1;
    while ns > 0 {
        ns -= 1;
        let node = idx(stack[ns]);
        let id = nodeid[node];
        if id >= 0 {
            if nout < maxout {
                out[nout] = id;
                nout += 1;
            }
            continue;
        }
        let c0 = child[2 * node];
        let c1 = child[2 * node + 1];
        let h0 = c0 >= 0 && aabb_hit(&aabb[6 * idx(c0)..], cx, cy, cz, hx, hy, hz);
        let mut h1 = c1 >= 0 && aabb_hit(&aabb[6 * idx(c1)..], cx, cy, cz, hx, hy, hz);
        if h1 {
            let id1 = nodeid[idx(c1)];
            if id1 >= 0 {
                if nout < maxout {
                    out[nout] = id1;
                    nout += 1;
                }
                h1 = false;
            }
        }
        if h0 {
            let id0 = nodeid[idx(c0)];
            if id0 >= 0 && !h1 {
                if nout < maxout {
                    out[nout] = id0;
                    nout += 1;
                }
            } else {
                stack[ns] = c0;
                ns += 1;
            }
        }
        if h1 {
            stack[ns] = c1;
            ns += 1;
        }
    }
    nout
}

#[inline]
const fn mask_filtered(contype1: i32, conaffinity1: i32, contype2: i32, conaffinity2: i32) -> bool {
    (contype1 & conaffinity2) == 0 && (contype2 & conaffinity1) == 0
}

#[inline]
fn ipc_flex_supported(model: &MjModel, f: usize) -> bool {
    if model.flex_interp[f] != 0 {
        if model.flex_nodebodyid.is_empty() {
            return false;
        }
        return model.flex_dim[f] == 2
            || (model.flex_dim[f] == 3 && model.flex_shellnum[f] > 0 && model.flex_bvhadr[f] >= 0);
    }
    model.flex_dim[f] == 2
        || (model.flex_dim[f] == 1
            && model.flex_radius[f] > 0.0
            && rod_box_size(model, f).is_none())
}

#[inline]
fn ipc_geom_supported(dim: i32, geom_type: i32) -> bool {
    if !geom_supported(geom_type) {
        return false;
    }
    if dim == 1
        && matches!(
            GeomType::try_from(geom_type),
            Ok(GeomType::Cylinder | GeomType::Ellipsoid)
        )
    {
        return false;
    }
    true
}

/// Return `true` when the `IPC` step owns contact detection and resolution between flex `f1` and
/// flex `f2` (`mjc_ipcOwnsFlexFlex`).
#[inline]
#[must_use]
pub fn ipc_owns_flex_flex(model: &MjModel, f1: usize, f2: usize) -> bool {
    model_enabled(model, EnableFlags::IPC)
        && ipc_flex_supported(model, f1)
        && ipc_flex_supported(model, f2)
}

/// Return `true` when the `IPC` step owns contact detection and resolution between flex `f` and
/// static geom `g` (`mjc_ipcOwnsFlexGeom`).
#[inline]
#[must_use]
pub fn ipc_owns_flex_geom(model: &MjModel, f: usize, g: usize) -> bool {
    model_enabled(model, EnableFlags::IPC)
        && ipc_flex_supported(model, f)
        && model.body_weldid[idx(model.geom_bodyid[g])] == 0
        && ipc_geom_supported(model.flex_dim[f], model.geom_type[g])
}

#[inline]
fn same_body(ptbody: &[i32], a: usize, b: usize) -> bool {
    ptbody[a] >= 0 && ptbody[a] == ptbody[b]
}

#[inline]
fn sort3i(a: &mut i32, b: &mut i32, c: &mut i32) {
    if *a > *b {
        core::mem::swap(a, b);
    }
    if *b > *c {
        core::mem::swap(b, c);
    }
    if *a > *b {
        core::mem::swap(a, b);
    }
}

#[inline]
const fn pack_face_key(a: i32, b: i32, c: i32) -> u64 {
    (i32_as_u64(a) << 42) | (i32_as_u64(b) << 21) | i32_as_u64(c)
}

#[inline]
const fn face_hash_key(a: i32, b: i32, c: i32, packed: bool) -> u64 {
    if packed {
        pack_face_key(a, b, c)
    } else {
        i32_as_u64(a)
            .wrapping_mul(1_000_003_u64)
            .wrapping_add(i32_as_u64(b))
            .wrapping_mul(1_000_003_u64)
            .wrapping_add(i32_as_u64(c))
    }
}

fn build_dim3_surf(
    model: &MjModel,
    fk: usize,
    is_surf_local: Option<&[bool]>,
    out: &mut CandSurf,
    ftab: &mut Vec<i32>,
    fkey: &mut Vec<u64>,
    etab: &mut Vec<i32>,
    ekey: &mut Vec<u64>,
) {
    const TET_FACE: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];

    let ne = idx(model.flex_elemnum[fk]);
    let ns = idx(model.flex_shellnum[fk]);
    let nv = idx(model.flex_vertnum[fk]);
    let el = &model.flex_elem[adr_or_zero(model.flex_elemdataadr[fk])..];
    let layer = &model.flex_elemlayer[adr_or_zero(model.flex_elemadr[fk])..];
    let shell = &model.flex_shell[adr_or_zero(model.flex_shelldataadr[fk])..];

    reuse_zero(&mut out.tet_tri, 4 * ne);
    reuse_zero(&mut out.tet_cnt, ne);
    reuse_zero(&mut out.sedge, 6 * ns);
    reuse_zero(&mut out.striedge, 3 * ns);

    // 1) Hash all shell faces by sorted vertex triple -> 1-based shell triangle index.
    let mut fbits = 3_u32;
    while (1_usize << fbits) < 2 * ns + 8 {
        fbits += 1;
    }
    let fcap = 1_usize << fbits;
    let fshift = 64 - fbits;
    let fmask = fcap - 1;
    let packed = nv < (1_usize << 21);
    reuse_zero(ftab, fcap);
    reuse_zero(fkey, fcap);
    for s in 0..ns {
        let mut a = shell[3 * s];
        let mut b = shell[3 * s + 1];
        let mut c = shell[3 * s + 2];
        sort3i(&mut a, &mut b, &mut c);
        let key = face_hash_key(a, b, c, packed);
        let mut h = usize::try_from(key.wrapping_mul(MJ_CONT_FIBHASH64) >> fshift).unwrap_or(0);
        while ftab[h] != 0 {
            h = (h + 1) & fmask;
        }
        ftab[h] = to_i32(s + 1);
        fkey[h] = key;
    }

    // 2) Match each boundary tetrahedron's faces against `ftab`.
    for e in 0..ne {
        if layer[e] != 0 {
            continue;
        }
        let tev = &el[4 * e..4 * e + 4];
        let mut f_lo = 0_usize;
        let mut f_hi = 4_usize;
        if let Some(surf_mask) = is_surf_local {
            let s0 = surf_mask[idx(tev[0])];
            let s1 = surf_mask[idx(tev[1])];
            let s2 = surf_mask[idx(tev[2])];
            let s3 = surf_mask[idx(tev[3])];
            let nsv = usize::from(s0) + usize::from(s1) + usize::from(s2) + usize::from(s3);
            if nsv < 3 {
                continue;
            }
            if nsv == 3 {
                let f_only = if !s3 {
                    0
                } else if !s2 {
                    1
                } else if !s1 {
                    2
                } else {
                    3
                };
                f_lo = f_only;
                f_hi = f_only + 1;
            }
        }
        for face in &TET_FACE[f_lo..f_hi] {
            let mut a = tev[face[0]];
            let mut b = tev[face[1]];
            let mut c = tev[face[2]];
            sort3i(&mut a, &mut b, &mut c);
            let key = face_hash_key(a, b, c, packed);
            let mut h = usize::try_from(key.wrapping_mul(MJ_CONT_FIBHASH64) >> fshift).unwrap_or(0);
            while ftab[h] != 0 {
                if fkey[h] == key {
                    let s = idx(ftab[h] - 1);
                    if packed {
                        let slot = usize::from(out.tet_cnt[e]);
                        out.tet_tri[4 * e + slot] = to_i32(s);
                        out.tet_cnt[e] += 1;
                        break;
                    }
                    let mut sa = shell[3 * s];
                    let mut sb = shell[3 * s + 1];
                    let mut sc = shell[3 * s + 2];
                    sort3i(&mut sa, &mut sb, &mut sc);
                    if sa == a && sb == b && sc == c {
                        let slot = usize::from(out.tet_cnt[e]);
                        out.tet_tri[4 * e + slot] = to_i32(s);
                        out.tet_cnt[e] += 1;
                        break;
                    }
                }
                h = (h + 1) & fmask;
            }
        }
    }

    // 3) Deduplicate boundary shell edges.
    let mut ebits = 3_u32;
    while (1_usize << ebits) < 6 * ns + 8 {
        ebits += 1;
    }
    let ecap = 1_usize << ebits;
    let eshift = 64 - ebits;
    let emask = ecap - 1;
    reuse_zero(etab, ecap);
    reuse_zero(ekey, ecap);
    let mut nse = 0_usize;
    for s in 0..ns {
        let sv = &shell[3 * s..3 * s + 3];
        for j in 0..3 {
            let mut u = sv[j];
            let mut v = sv[(j + 1) % 3];
            if u > v {
                core::mem::swap(&mut u, &mut v);
            }
            let key = (i32_as_u64(u) << 32) | i32_as_u64(v);
            let mut h = usize::try_from(key.wrapping_mul(MJ_CONT_FIBHASH64) >> eshift).unwrap_or(0);
            let mut eid: Option<usize> = None;
            while etab[h] != 0 {
                if ekey[h] == key {
                    eid = Some(idx(etab[h] - 1));
                    break;
                }
                h = (h + 1) & emask;
            }
            let edge_id = if let Some(found) = eid {
                found
            } else {
                let id = nse;
                nse += 1;
                out.sedge[2 * id] = u;
                out.sedge[2 * id + 1] = v;
                etab[h] = to_i32(id + 1);
                ekey[h] = key;
                id
            };
            out.striedge[3 * s + j] = to_i32(edge_id);
        }
    }
    out.sedge.truncate(2 * nse);

    out.is_dim3 = true;
    out.built = true;
    out.ned = 3;
    out.edgenum = nse;
}

/// Initialize per-step broadphase topology and scratch storage for [`candidates_topo`]
/// (`mjc_candTopoInit`).
#[must_use]
pub fn cand_topo_init(
    model: &MjModel,
    data: &MjData,
    nfv: usize,
    fidx: &[i32],
    pjnv: Option<&[i32]>,
    flist: &[i32],
    fxadr: &[i32],
    nfd: usize,
) -> CandTopo {
    let _ = data;
    let mut maxbvh = 1_usize;
    let mut maxel = 1_usize;
    let mut maxen = 1_usize;

    let mut pool = take_base_topo_pool();
    reuse_fill(&mut pool.fdyn, nfd, false);
    reuse_fill(&mut pool.geom_live, nfd, false);
    pool.surf.resize_with(nfd, CandSurf::default);

    let mut has_dim3 = false;
    for k in 0..nfd {
        let fk = idx(flist[k]);
        let off_k = idx(fxadr[k]);
        let nv_k = idx(model.flex_vertnum[fk]);
        if model.flex_dim[fk] == 3 {
            has_dim3 = true;
        }
        let mut is_dyn = false;
        for lv in 0..nv_k {
            let v = off_k + lv;
            if fidx[v] >= 0 || pjnv.is_some_and(|p| p[v] > 0) {
                is_dyn = true;
                break;
            }
        }
        pool.fdyn[k] = is_dyn;

        let bvh_num = usize::try_from(model.flex_bvhnum[fk]).unwrap_or(0);
        if bvh_num > maxbvh {
            maxbvh = bvh_num;
        }
        let elem_num = usize::try_from(model.flex_elemnum[fk]).unwrap_or(0);
        if elem_num > maxel {
            maxel = elem_num;
        }

        let sk = &mut pool.surf[k];
        sk.sedge.clear();
        sk.striedge.clear();
        sk.tet_tri.clear();
        sk.tet_cnt.clear();
        sk.rad_unif = false;
        if model.flex_dim[fk] == 3 {
            sk.is_dim3 = true;
            sk.built = false;
            sk.ned = 3;
            sk.edgenum = 0;
        } else {
            let edgenum = idx(model.flex_edgenum[fk]);
            if edgenum > maxen {
                maxen = edgenum;
            }
            sk.is_dim3 = false;
            sk.built = true;
            sk.ned = if model.flex_dim[fk] == 2 { 3 } else { 1 };
            sk.edgenum = edgenum;
        }
    }

    let is_surf = if has_dim3 && nfv > 0 {
        let mut mask = take_pool_is_surf();
        reuse_fill(&mut mask, nfv, false);
        for k in 0..nfd {
            let fk = idx(flist[k]);
            let off_k = idx(fxadr[k]);
            let nv_k = idx(model.flex_vertnum[fk]);
            if model.flex_dim[fk] == 3 {
                let ns = idx(model.flex_shellnum[fk]);
                let shell = &model.flex_shell[adr_or_zero(model.flex_shelldataadr[fk])..];
                for s in 0..ns {
                    mask[off_k + idx(shell[3 * s])] = true;
                    mask[off_k + idx(shell[3 * s + 1])] = true;
                    mask[off_k + idx(shell[3 * s + 2])] = true;
                }
            } else {
                mask[off_k..off_k + nv_k].fill(true);
            }
        }
        Some(mask)
    } else {
        None
    };

    reuse_fill(&mut pool.fok, nfd * nfd, false);
    let mut has_interp_self = false;
    for k in 0..nfd {
        for kj in 0..nfd {
            let fk = idx(flist[k]);
            let fj = idx(flist[kj]);
            let mut ok = (pool.fdyn[k] || pool.fdyn[kj])
                && !mask_filtered(
                    model.flex_contype[fk],
                    model.flex_conaffinity[fk],
                    model.flex_contype[fj],
                    model.flex_conaffinity[fj],
                );
            if kj == k {
                ok = ok && (model.flex_selfcollide[fk] != (FlexSelf::None as i32));
                if ok && model.flex_interp[fk] != 0 {
                    if model.flex_interp[fk] > 0 {
                        let cn = &model.flex_cellnum[3 * fk..3 * fk + 3];
                        if cn[0] <= 2 && cn[1] <= 2 && cn[2] <= 2 {
                            ok = false;
                        } else {
                            has_interp_self = true;
                        }
                    } else {
                        has_interp_self = true;
                    }
                }
            }
            pool.fok[k * nfd + kj] = ok;
        }
    }

    let (vcell_lo, vcell_hi) = if has_interp_self && nfv > 0 {
        let (mut lo_arr, mut hi_arr) = take_pool_vcell();
        reuse_fill(&mut lo_arr, nfv, [0_i32; 3]);
        reuse_fill(&mut hi_arr, nfv, [0_i32; 3]);
        for k in 0..nfd {
            let fk = idx(flist[k]);
            if model.flex_interp[fk] == 0 || !pool.fok[k * nfd + k] {
                continue;
            }
            let off_k = idx(fxadr[k]);
            let nv_k = idx(model.flex_vertnum[fk]);
            if model.flex_interp[fk] < 0 {
                let vn = &model.flex_vertnode[4 * adr_or_zero(model.flex_cagevertadr[fk])..];
                for lv in 0..nv_k {
                    lo_arr[off_k + lv] = [vn[4 * lv], vn[4 * lv + 1], vn[4 * lv + 2]];
                }
            } else {
                for lv in 0..nv_k {
                    let (lo, hi) = vert_cell_range(model, fk, lv);
                    lo_arr[off_k + lv] = lo;
                    hi_arr[off_k + lv] = hi;
                }
            }
        }
        (Some(lo_arr), Some(hi_arr))
    } else {
        (None, None)
    };

    let mut npt_all = 0_usize;
    for k in 0..nfd {
        let top = idx(fxadr[k]) + idx(model.flex_vertnum[idx(flist[k])]);
        if top > npt_all {
            npt_all = top;
        }
    }
    reuse_zero(&mut pool.ptbody, npt_all);
    for k in 0..nfd {
        let fk = idx(flist[k]);
        let off_k = idx(fxadr[k]);
        let va_k = adr_or_zero(model.flex_vertadr[fk]);
        let nv_k = idx(model.flex_vertnum[fk]);
        let interp = model.flex_interp[fk] != 0;
        for lv in 0..nv_k {
            pool.ptbody[off_k + lv] = if interp {
                -1
            } else {
                model.flex_vertbodyid[va_k + lv]
            };
        }
    }

    reuse_fill(&mut pool.fok_live, nfd * nfd, false);
    reuse_zero(&mut pool.dl, nfv);
    reuse_zero(&mut pool.fsweep, nfd);
    reuse_zero(&mut pool.fstale, nfd);
    reuse_zero(&mut pool.rmax, nfd);
    reuse_zero(&mut pool.fbox, 7 * nfd);

    CandTopo {
        nfd,
        nfv,
        maxbvh,
        maxel,
        maxen,
        fdyn: pool.fdyn,
        is_surf,
        fok: pool.fok,
        fok_live: pool.fok_live,
        geom_live: pool.geom_live,
        vcell_lo,
        vcell_hi,
        ptbody: pool.ptbody,
        dl: pool.dl,
        fsweep: pool.fsweep,
        fstale: pool.fstale,
        rmax: pool.rmax,
        fbox: pool.fbox,
        surf: pool.surf,
    }
}

struct CandCtx<'a> {
    model: &'a MjModel,
    x: &'a [Real],
    gv: &'a [Real],
    ge: &'a [Real],
    gvgeom: &'a [i32],
    gegeom: &'a [i32],
    ngv: usize,
    nge: usize,
    radii: &'a [Real],
    thresh: Real,
    thresh_geom: Real,
    dfrom: &'a [Real],
    dto: &'a [Real],
    ghat: Real,
    fidx: &'a [i32],
    pjnv: Option<&'a [i32]>,
    flist: &'a [i32],
    fxadr: &'a [i32],
    nfd: usize,
    dl: &'a [Real],
    fsweep: &'a [Real],
    fstale: &'a [Real],
    rmax: &'a [Real],
    fbox: &'a [Real],
    geom_live: &'a [bool],
    fok: &'a [bool],
    ptbody: &'a [i32],
    surf: &'a [CandSurf],
    is_surf: Option<&'a [bool]>,
    vcell_lo: Option<&'a [[i32; 3]]>,
    vcell_hi: Option<&'a [[i32; 3]]>,
    pglo: [Real; 3],
    pghi: [Real; 3],
    pgmarg: Real,
    npg: usize,
}

struct CandScratch<'a> {
    stk: &'a mut [i32],
    outel: &'a mut [i32],
    stamp_g: &'a mut [i32],
    qid: i32,
}

/// Reusable per-`MjData` scratch buffers for continuous broadphase candidate generation.
#[derive(Default)]
struct ContinuousScratch {
    ftab: Vec<i32>,
    fkey: Vec<u64>,
    etab: Vec<i32>,
    ekey: Vec<u64>,
    stk: Vec<i32>,
    outel: Vec<i32>,
    stamp_g: Vec<i32>,
    units: Vec<CandUnit>,
}

#[derive(Clone, Copy)]
enum CandKind {
    GeomVert,
    Corner,
    GEdge,
    Vert,
    Edge,
}

#[derive(Clone, Copy)]
struct CandUnit {
    kind: CandKind,
    k: usize,
    kj: usize,
    lo: usize,
    hi: usize,
}

#[inline]
fn vert_cage_shared(vcell_lo: &[[i32; 3]], u: usize, v: usize) -> bool {
    let a = &vcell_lo[u];
    let b = &vcell_lo[v];
    a[0] == b[0]
        || a[0] == b[1]
        || a[0] == b[2]
        || a[1] == b[0]
        || a[1] == b[1]
        || a[1] == b[2]
        || a[2] == b[0]
        || a[2] == b[1]
        || a[2] == b[2]
}

#[inline]
fn vert_interp_shared(
    vcell_lo: Option<&[[i32; 3]]>,
    vcell_hi: Option<&[[i32; 3]]>,
    check_cell: u8,
    u: usize,
    v: usize,
) -> bool {
    let Some(lo) = vcell_lo else {
        return false;
    };
    if check_cell == 2 {
        vert_cage_shared(lo, u, v)
    } else if let Some(hi) = vcell_hi {
        cell_range_shared(&lo[u], &hi[u], &lo[v], &hi[v])
    } else {
        false
    }
}

#[allow(clippy::float_cmp)]
fn cand_vert_tri(
    cx: &CandCtx<'_>,
    data: &mut MjData,
    kt: usize,
    kv: usize,
    v: usize,
    a: usize,
    b: usize,
    c: usize,
    pb_v: Real,
    bo_hint: Real,
    pb_hint: Real,
    check_cell: u8,
    sink: &mut CandSink<'_>,
) {
    if kv == kt && (v == a || v == b || v == c) {
        return;
    }
    if check_cell != 0
        && (vert_interp_shared(cx.vcell_lo, cx.vcell_hi, check_cell, v, a)
            || vert_interp_shared(cx.vcell_lo, cx.vcell_hi, check_cell, v, b)
            || vert_interp_shared(cx.vcell_lo, cx.vcell_hi, check_cell, v, c))
    {
        return;
    }
    if same_body(cx.ptbody, v, a) || same_body(cx.ptbody, v, b) || same_body(cx.ptbody, v, c) {
        return;
    }

    let dl = cx.dl;
    let mut dlt = dl[a];
    if dl[b] > dlt {
        dlt = dl[b];
    }
    if dl[c] > dlt {
        dlt = dl[c];
    }
    let thv = pad_eps(pb_v + dl[v] + dlt);
    let radii = cx.radii;
    let bo = if bo_hint >= 0.0 {
        bo_hint
    } else {
        radii[v] + radii[a]
    };
    let lim = bo + thv;
    if lim <= 0.0 {
        return;
    }
    let lim_e = pad_eps(lim);
    let x = cx.x;
    let mut dist2: Real = 0.0;
    let xv = slice3(x, 3 * v);
    let xa = slice3(x, 3 * a);
    let xb = slice3(x, 3 * b);
    let xc = slice3(x, 3 * c);
    for axis in 0..3 {
        let mut lo = xa[axis];
        let mut hi = lo;
        if xb[axis] < lo {
            lo = xb[axis];
        } else if xb[axis] > hi {
            hi = xb[axis];
        }
        if xc[axis] < lo {
            lo = xc[axis];
        } else if xc[axis] > hi {
            hi = xc[axis];
        }
        let d_lo = lo - xv[axis];
        let d_hi = xv[axis] - hi;
        let gap = if d_lo > d_hi { d_lo } else { d_hi };
        if gap > 0.0 {
            dist2 += gap * gap;
        }
    }
    if dist2 > lim_e * lim_e {
        return;
    }
    let kb = if dl[v] == 0.0 || dlt == 0.0 {
        dl[v] + dlt
    } else {
        -1.0
    };
    add_cand_ff(
        FlexPairType::FlexVertTri,
        to_i32(v),
        to_i32(a),
        to_i32(b),
        to_i32(c),
        bo,
        pb_hint,
        dist2,
        lim,
        kb,
        x,
        radii,
        cx.dfrom,
        cx.dto,
        cx.ghat,
        data,
        sink,
    );
}

#[allow(clippy::float_cmp)]
fn cand_edge_pair(
    cx: &CandCtx<'_>,
    data: &mut MjData,
    is_self: bool,
    e1: usize,
    a1: usize,
    b1: usize,
    lo1: &[Real; 3],
    hi1: &[Real; 3],
    off_k: usize,
    edge_k: &[i32],
    e2: usize,
    pb_e1: Real,
    bo_hint: Real,
    pb_hint: Real,
    d1: Real,
    check_cell: u8,
    qid: i32,
    stamp_g: &mut [i32],
    sink: &mut CandSink<'_>,
) {
    if is_self && e2 <= e1 {
        return;
    }
    if stamp_g[e2] == qid {
        return;
    }
    stamp_g[e2] = qid;

    let a2 = off_k + idx(edge_k[2 * e2]);
    let b2 = off_k + idx(edge_k[2 * e2 + 1]);
    if a1 == a2 || a1 == b2 || b1 == a2 || b1 == b2 {
        return;
    }
    if check_cell != 0
        && (vert_interp_shared(cx.vcell_lo, cx.vcell_hi, check_cell, a1, a2)
            || vert_interp_shared(cx.vcell_lo, cx.vcell_hi, check_cell, a1, b2)
            || vert_interp_shared(cx.vcell_lo, cx.vcell_hi, check_cell, b1, a2)
            || vert_interp_shared(cx.vcell_lo, cx.vcell_hi, check_cell, b1, b2))
    {
        return;
    }
    if same_body(cx.ptbody, a1, a2)
        || same_body(cx.ptbody, a1, b2)
        || same_body(cx.ptbody, b1, a2)
        || same_body(cx.ptbody, b1, b2)
    {
        return;
    }

    let radii = cx.radii;
    let d2 = if cx.dl[a2] > cx.dl[b2] {
        cx.dl[a2]
    } else {
        cx.dl[b2]
    };
    let the = pad_eps(pb_e1 + d1 + d2);
    let bo = if bo_hint >= 0.0 {
        bo_hint
    } else {
        radii[a1] + radii[a2]
    };
    let lim = bo + the;
    if lim <= 0.0 {
        return;
    }
    let lim_e = pad_eps(lim);
    let x = cx.x;
    let xa = slice3(x, 3 * a2);
    let xb = slice3(x, 3 * b2);
    let mut d2box: Real = 0.0;
    for axis in 0..3 {
        let lo2 = if xa[axis] < xb[axis] {
            xa[axis]
        } else {
            xb[axis]
        };
        let hi2 = if xa[axis] > xb[axis] {
            xa[axis]
        } else {
            xb[axis]
        };
        let d_lo = lo2 - hi1[axis];
        let d_hi = lo1[axis] - hi2;
        let gap = if d_lo > d_hi { d_lo } else { d_hi };
        if gap > 0.0 {
            d2box += gap * gap;
        }
    }
    if d2box > lim_e * lim_e {
        return;
    }
    let kb = if d1 == 0.0 || d2 == 0.0 {
        d1 + d2
    } else {
        -1.0
    };
    add_cand_ff(
        FlexPairType::FlexEdgeEdge,
        to_i32(a1),
        to_i32(b1),
        to_i32(a2),
        to_i32(b2),
        bo,
        pb_hint,
        d2box,
        lim,
        kb,
        x,
        radii,
        cx.dfrom,
        cx.dto,
        cx.ghat,
        data,
        sink,
    );
}

#[inline]
fn surf_tri_slice<'a>(model: &'a MjModel, fk: usize, sk: &CandSurf) -> &'a [i32] {
    if sk.is_dim3 {
        &model.flex_shell[adr_or_zero(model.flex_shelldataadr[fk])..]
    } else {
        &model.flex_elem[adr_or_zero(model.flex_elemdataadr[fk])..]
    }
}

#[inline]
fn surf_edge_slice<'a>(model: &'a MjModel, fk: usize, sk: &'a CandSurf) -> &'a [i32] {
    if sk.is_dim3 {
        &sk.sedge
    } else {
        &model.flex_edge[2 * adr_or_zero(model.flex_edgeadr[fk])..]
    }
}

#[inline]
fn surf_triedge_slice<'a>(model: &'a MjModel, fk: usize, sk: &'a CandSurf) -> &'a [i32] {
    if sk.is_dim3 {
        &sk.striedge
    } else {
        &model.flex_elemedge[adr_or_zero(model.flex_elemedgeadr[fk])..]
    }
}

fn cand_run(
    cx: &CandCtx<'_>,
    data: &mut MjData,
    u: &CandUnit,
    scratch: Option<&mut CandScratch<'_>>,
    sink: &mut CandSink<'_>,
) {
    let model = cx.model;
    let x = cx.x;
    let gv = cx.gv;
    let ge = cx.ge;
    let radii = cx.radii;
    let dfrom = cx.dfrom;
    let dto = cx.dto;
    let dl = cx.dl;
    let ghat = cx.ghat;
    let nfd = cx.nfd;

    if matches!(u.kind, CandKind::GeomVert) {
        if cx.npg == 0 {
            return;
        }
        for gi in u.lo..u.hi {
            if model.geom_contype[gi] == 0 && model.geom_conaffinity[gi] == 0 {
                continue;
            }
            let gtype = model.geom_type[gi];
            if !geom_supported(gtype) {
                continue;
            }
            if model.body_weldid[idx(model.geom_bodyid[gi])] != 0 {
                continue;
            }
            let gp = slice3(&data.geom_xpos, 3 * gi);
            let gr = slice9(&data.geom_xmat, 9 * gi);
            let gct = model.geom_contype[gi];
            let gca = model.geom_conaffinity[gi];

            if gtype == (GeomType::Plane as i32) {
                let pn = [gr[2], gr[5], gr[8]];
                let apn = [pn[0].abs(), pn[1].abs(), pn[2].abs()];
                for k in 0..nfd {
                    if sink.full {
                        break;
                    }
                    let fb = &cx.fbox[7 * k..7 * k + 7];
                    if fb[6] < 0.0 {
                        continue;
                    }
                    let fk = idx(cx.flist[k]);
                    if !ipc_geom_supported(model.flex_dim[fk], gtype) {
                        continue;
                    }
                    if mask_filtered(gct, gca, model.flex_contype[fk], model.flex_conaffinity[fk]) {
                        continue;
                    }
                    let dmin =
                        pn[0] * (fb[0] - gp[0]) + pn[1] * (fb[1] - gp[1]) + pn[2] * (fb[2] - gp[2])
                            - (apn[0] * fb[3] + apn[1] * fb[4] + apn[2] * fb[5]);
                    if dmin > fb[6] {
                        continue;
                    }
                    let off_k = idx(cx.fxadr[k]);
                    let nv_k = idx(model.flex_vertnum[fk]);
                    for lv in 0..nv_k {
                        if sink.full {
                            break;
                        }
                        let v = off_k + lv;
                        if cx.fidx[v] < 0 && cx.pjnv.is_none_or(|p| p[v] <= 0) {
                            continue;
                        }
                        if cx.is_surf.is_some_and(|s| !s[v]) {
                            continue;
                        }
                        let g = pn[0] * (x[3 * v] - gp[0])
                            + pn[1] * (x[3 * v + 1] - gp[1])
                            + pn[2] * (x[3 * v + 2] - gp[2]);
                        let rv = radii[v];
                        let pb = if rv < ghat { rv } else { ghat };
                        if g < rv + (cx.thresh + dl[v]) && g < rv + pb + dl[v] {
                            sink.push(
                                data,
                                FlexPair {
                                    pair_type: FlexPairType::FlexVertGeom,
                                    idx: [to_i32(v), 0, 0, 0],
                                    g: to_i32(gi),
                                },
                            );
                        }
                    }
                }
                continue;
            }

            // Non-plane static geom: compute rotated world AABB once and cull against point/flex boxes.
            let la_pos = slice3(&model.geom_aabb, 6 * gi);
            let la_half = slice3(&model.geom_aabb, 6 * gi + 3);
            let mut wc = mul_mat_vec3(&gr, &la_pos);
            for c in 0..3 {
                wc[c] += gp[c];
            }
            let mut wh: [Real; 3] = [0.0; 3];
            for c in 0..3 {
                wh[c] = gr[3 * c].abs() * la_half[0]
                    + gr[3 * c + 1].abs() * la_half[1]
                    + gr[3 * c + 2].abs() * la_half[2];
            }
            if wc[0] - wh[0] - cx.pgmarg > cx.pghi[0]
                || wc[0] + wh[0] + cx.pgmarg < cx.pglo[0]
                || wc[1] - wh[1] - cx.pgmarg > cx.pghi[1]
                || wc[1] + wh[1] + cx.pgmarg < cx.pglo[1]
                || wc[2] - wh[2] - cx.pgmarg > cx.pghi[2]
                || wc[2] + wh[2] + cx.pgmarg < cx.pglo[2]
            {
                continue;
            }
            let gbox = [wc[0], wc[1], wc[2], wh[0], wh[1], wh[2]];
            for k in 0..nfd {
                if sink.full {
                    break;
                }
                let fb = &cx.fbox[7 * k..7 * k + 7];
                if fb[6] < 0.0 {
                    continue;
                }
                let fk = idx(cx.flist[k]);
                if !ipc_geom_supported(model.flex_dim[fk], gtype) {
                    continue;
                }
                if mask_filtered(gct, gca, model.flex_contype[fk], model.flex_conaffinity[fk]) {
                    continue;
                }
                if !aabb_overlap(fb, &gbox, fb[6]) {
                    continue;
                }
                let off_k = idx(cx.fxadr[k]);
                let nv_k = idx(model.flex_vertnum[fk]);
                for lv in 0..nv_k {
                    if sink.full {
                        break;
                    }
                    let v = off_k + lv;
                    if cx.fidx[v] < 0 && cx.pjnv.is_none_or(|p| p[v] <= 0) {
                        continue;
                    }
                    if cx.is_surf.is_some_and(|s| !s[v]) {
                        continue;
                    }
                    let reach = cx.thresh + dl[v];
                    let marg = reach + radii[v];
                    if !aabb_hit(
                        &gbox,
                        x[3 * v],
                        x[3 * v + 1],
                        x[3 * v + 2],
                        marg,
                        marg,
                        marg,
                    ) {
                        continue;
                    }
                    add_cand(
                        FlexPair {
                            pair_type: FlexPairType::FlexVertGeom,
                            idx: [to_i32(v), 0, 0, 0],
                            g: to_i32(gi),
                        },
                        model,
                        data,
                        x,
                        gv,
                        ge,
                        radii,
                        reach,
                        dfrom,
                        dto,
                        ghat,
                        sink,
                    );
                }
            }
        }
        return;
    }

    let Some(w) = scratch else {
        return;
    };

    let k = u.k;
    let fk = idx(cx.flist[k]);
    let dim_k = model.flex_dim[fk];
    let sk = &cx.surf[k];
    let ned_k = sk.ned;
    let ne_k = idx(model.flex_elemnum[fk]);
    let off_k = idx(cx.fxadr[k]);
    let tri_k = surf_tri_slice(model, fk, sk);
    let edge_k = surf_edge_slice(model, fk, sk);
    let triedge_k = surf_triedge_slice(model, fk, sk);
    let rk = model.flex_radius[fk];
    let ct_k = model.flex_contype[fk];
    let ca_k = model.flex_conaffinity[fk];
    let fsweep_k = cx.fsweep[k];
    let fstale_k = cx.fstale[k];

    let rmax_k = cx.rmax[k];
    let dr_k = if rmax_k > rk { rmax_k - rk } else { 0.0 };
    let reach_g = cx.thresh_geom + fsweep_k;
    let box_g = reach_g + rk + fstale_k + dr_k;

    if matches!(u.kind, CandKind::Corner) {
        for c in u.lo..u.hi {
            let gi_i = cx.gvgeom[c];
            let gi = idx(gi_i);
            if dim_k == 1 && model.geom_type[gi] != (GeomType::Sphere as i32) {
                continue;
            }
            if mask_filtered(
                model.geom_contype[gi],
                model.geom_conaffinity[gi],
                ct_k,
                ca_k,
            ) {
                continue;
            }
            let bx = box_g + feat_radius(model, gi_i);
            let qhv_g = [bx, bx, bx];
            let gvc = slice3(gv, 3 * c);
            let n = bvh_box(model, data, fk, &gvc, &qhv_g, w.stk, w.outel, ne_k);
            for i in 0..n {
                let e = idx(w.outel[i]);
                if sk.is_dim3 {
                    let tc = usize::from(sk.tet_cnt[e]);
                    for t in 0..tc {
                        let s = idx(sk.tet_tri[4 * e + t]);
                        add_cand(
                            FlexPair {
                                pair_type: FlexPairType::GeomCornerTri,
                                idx: [
                                    to_i32(c),
                                    to_i32(off_k) + tri_k[3 * s],
                                    to_i32(off_k) + tri_k[3 * s + 1],
                                    to_i32(off_k) + tri_k[3 * s + 2],
                                ],
                                g: gi_i,
                            },
                            model,
                            data,
                            x,
                            gv,
                            ge,
                            radii,
                            reach_g,
                            dfrom,
                            dto,
                            ghat,
                            sink,
                        );
                    }
                } else if dim_k == 2 {
                    add_cand(
                        FlexPair {
                            pair_type: FlexPairType::GeomCornerTri,
                            idx: [
                                to_i32(c),
                                to_i32(off_k) + tri_k[3 * e],
                                to_i32(off_k) + tri_k[3 * e + 1],
                                to_i32(off_k) + tri_k[3 * e + 2],
                            ],
                            g: gi_i,
                        },
                        model,
                        data,
                        x,
                        gv,
                        ge,
                        radii,
                        reach_g,
                        dfrom,
                        dto,
                        ghat,
                        sink,
                    );
                } else {
                    let el_k = &model.flex_elem[adr_or_zero(model.flex_elemdataadr[fk])..];
                    add_cand(
                        FlexPair {
                            pair_type: FlexPairType::GeomCornerEdge,
                            idx: [
                                to_i32(c),
                                to_i32(off_k) + el_k[2 * e],
                                to_i32(off_k) + el_k[2 * e + 1],
                                0,
                            ],
                            g: gi_i,
                        },
                        model,
                        data,
                        x,
                        gv,
                        ge,
                        radii,
                        reach_g,
                        dfrom,
                        dto,
                        ghat,
                        sink,
                    );
                }
            }
        }
        return;
    }

    if matches!(u.kind, CandKind::GEdge) {
        for c in u.lo..u.hi {
            let gi_i = cx.gegeom[c];
            let gi = idx(gi_i);
            if mask_filtered(
                model.geom_contype[gi],
                model.geom_conaffinity[gi],
                ct_k,
                ca_k,
            ) {
                continue;
            }
            let p0 = slice3(ge, 6 * c);
            let p1 = slice3(ge, 6 * c + 3);
            let bx = box_g + feat_radius(model, gi_i);
            let mut qc: [Real; 3] = [0.0; 3];
            let mut qh: [Real; 3] = [0.0; 3];
            for kk in 0..3 {
                qc[kk] = (p0[kk] + p1[kk]) / 2.0;
                qh[kk] = (p1[kk] - p0[kk]).abs() / 2.0 + bx;
            }
            let n = bvh_box(model, data, fk, &qc, &qh, w.stk, w.outel, ne_k);
            w.qid += 1;
            let qid = w.qid;
            for i in 0..n {
                let e = idx(w.outel[i]);
                if sk.is_dim3 {
                    let tc = usize::from(sk.tet_cnt[e]);
                    for t in 0..tc {
                        let s = idx(sk.tet_tri[4 * e + t]);
                        for j in 0..3 {
                            let e2 = idx(triedge_k[3 * s + j]);
                            if w.stamp_g[e2] == qid {
                                continue;
                            }
                            w.stamp_g[e2] = qid;
                            add_cand(
                                FlexPair {
                                    pair_type: FlexPairType::GeomEdgeEdge,
                                    idx: [
                                        to_i32(c),
                                        to_i32(off_k) + edge_k[2 * e2],
                                        to_i32(off_k) + edge_k[2 * e2 + 1],
                                        0,
                                    ],
                                    g: gi_i,
                                },
                                model,
                                data,
                                x,
                                gv,
                                ge,
                                radii,
                                reach_g,
                                dfrom,
                                dto,
                                ghat,
                                sink,
                            );
                        }
                    }
                } else {
                    for j in 0..ned_k {
                        let e2 = idx(triedge_k[ned_k * e + j]);
                        if w.stamp_g[e2] == qid {
                            continue;
                        }
                        w.stamp_g[e2] = qid;
                        add_cand(
                            FlexPair {
                                pair_type: FlexPairType::GeomEdgeEdge,
                                idx: [
                                    to_i32(c),
                                    to_i32(off_k) + edge_k[2 * e2],
                                    to_i32(off_k) + edge_k[2 * e2 + 1],
                                    0,
                                ],
                                g: gi_i,
                            },
                            model,
                            data,
                            x,
                            gv,
                            ge,
                            radii,
                            reach_g,
                            dfrom,
                            dto,
                            ghat,
                            sink,
                        );
                    }
                }
            }
        }
        return;
    }

    let root_k = slice6(
        &data.bvh_aabb_dyn,
        6 * (idx(model.flex_bvhadr[fk]) - mjsize_usize(model.nbvhstatic)),
    );
    let rmax_j = cx.rmax[u.kj];
    let rad_unif = sk.rad_unif && cx.surf[u.kj].rad_unif;
    let bo_hint = if rad_unif { rmax_j + rmax_k } else { -1.0 };
    let pb_hint = if rad_unif {
        pair_band2(rmax_j, rmax_k, ghat)
    } else {
        -1.0
    };
    let rmax_pair = if rmax_j > rmax_k { rmax_j } else { rmax_k };
    let root_pad = pad_eps(
        pair_band_upper(rmax_pair, 0.0, ghat)
            + cx.fsweep[u.kj]
            + fsweep_k
            + rmax_j
            + fstale_k
            + dr_k,
    );

    if matches!(u.kind, CandKind::Vert) {
        if dim_k < 2 {
            return;
        }
        let kv = u.kj;
        let check_cell = if kv == k && cx.vcell_lo.is_some() && model.flex_interp[fk] != 0 {
            if model.flex_interp[fk] < 0 { 2 } else { 1 }
        } else {
            0
        };
        let off_v = idx(cx.fxadr[kv]);
        for lv in u.lo..u.hi {
            let v = off_v + lv;
            if cx.is_surf.is_some_and(|s| !s[v]) {
                continue;
            }
            let xv = slice3(x, 3 * v);
            if !aabb_hit(&root_k, xv[0], xv[1], xv[2], root_pad, root_pad, root_pad) {
                continue;
            }
            let rv = radii[v];
            let pb = pair_band_upper(rv, rmax_k, ghat);
            let bv = pad_eps(pb + dl[v] + fsweep_k + rv + fstale_k + dr_k);
            let qh = [bv, bv, bv];
            let n = bvh_box(model, data, fk, &xv, &qh, w.stk, w.outel, ne_k);
            for i in 0..n {
                let e = idx(w.outel[i]);
                if sk.is_dim3 {
                    let tc = usize::from(sk.tet_cnt[e]);
                    for t in 0..tc {
                        let s = idx(sk.tet_tri[4 * e + t]);
                        cand_vert_tri(
                            cx,
                            data,
                            k,
                            kv,
                            v,
                            off_k + idx(tri_k[3 * s]),
                            off_k + idx(tri_k[3 * s + 1]),
                            off_k + idx(tri_k[3 * s + 2]),
                            pb,
                            bo_hint,
                            pb_hint,
                            check_cell,
                            sink,
                        );
                    }
                } else {
                    cand_vert_tri(
                        cx,
                        data,
                        k,
                        kv,
                        v,
                        off_k + idx(tri_k[3 * e]),
                        off_k + idx(tri_k[3 * e + 1]),
                        off_k + idx(tri_k[3 * e + 2]),
                        pb,
                        bo_hint,
                        pb_hint,
                        check_cell,
                        sink,
                    );
                }
            }
        }
        return;
    }

    // Flex edge (of flex `kj`) vs flex edge (of flex `k`).
    let kj = u.kj;
    let fj = idx(cx.flist[kj]);
    let is_self = kj == k;
    let check_cell = if is_self && cx.vcell_lo.is_some() && model.flex_interp[fk] != 0 {
        if model.flex_interp[fk] < 0 { 2 } else { 1 }
    } else {
        0
    };
    let sj = &cx.surf[kj];
    let edge_j = surf_edge_slice(model, fj, sj);
    let off_j = idx(cx.fxadr[kj]);
    for e1 in u.lo..u.hi {
        let a1 = off_j + idx(edge_j[2 * e1]);
        let b1 = off_j + idx(edge_j[2 * e1 + 1]);
        let xa1 = slice3(x, 3 * a1);
        let xb1 = slice3(x, 3 * b1);
        let mut lo1: [Real; 3] = [0.0; 3];
        let mut hi1: [Real; 3] = [0.0; 3];
        let mut qc: [Real; 3] = [0.0; 3];
        let mut qh0: [Real; 3] = [0.0; 3];
        for kk in 0..3 {
            let (va, vb) = (xa1[kk], xb1[kk]);
            lo1[kk] = if va < vb { va } else { vb };
            hi1[kk] = if va > vb { va } else { vb };
            qc[kk] = (va + vb) / 2.0;
            qh0[kk] = (hi1[kk] - lo1[kk]) / 2.0;
        }
        if !aabb_hit(
            &root_k,
            qc[0],
            qc[1],
            qc[2],
            qh0[0] + root_pad,
            qh0[1] + root_pad,
            qh0[2] + root_pad,
        ) {
            continue;
        }
        let r1 = if radii[a1] > radii[b1] {
            radii[a1]
        } else {
            radii[b1]
        };
        let pb = pair_band_upper(r1, rmax_k, ghat);
        let d1 = if dl[a1] > dl[b1] { dl[a1] } else { dl[b1] };
        let pad = pad_eps(pb + d1 + fsweep_k + r1 + fstale_k + dr_k);
        let qh = [qh0[0] + pad, qh0[1] + pad, qh0[2] + pad];
        let n = bvh_box(model, data, fk, &qc, &qh, w.stk, w.outel, ne_k);
        if n == 0 {
            continue;
        }
        w.qid += 1;
        let qid = w.qid;
        for i in 0..n {
            let e = idx(w.outel[i]);
            if sk.is_dim3 {
                let tc = usize::from(sk.tet_cnt[e]);
                for t in 0..tc {
                    let s = idx(sk.tet_tri[4 * e + t]);
                    for j in 0..3 {
                        cand_edge_pair(
                            cx,
                            data,
                            is_self,
                            e1,
                            a1,
                            b1,
                            &lo1,
                            &hi1,
                            off_k,
                            edge_k,
                            idx(triedge_k[3 * s + j]),
                            pb,
                            bo_hint,
                            pb_hint,
                            d1,
                            check_cell,
                            qid,
                            w.stamp_g,
                            sink,
                        );
                    }
                }
            } else {
                for j in 0..ned_k {
                    cand_edge_pair(
                        cx,
                        data,
                        is_self,
                        e1,
                        a1,
                        b1,
                        &lo1,
                        &hi1,
                        off_k,
                        edge_k,
                        idx(triedge_k[ned_k * e + j]),
                        pb,
                        bo_hint,
                        pb_hint,
                        d1,
                        check_cell,
                        qid,
                        w.stamp_g,
                        sink,
                    );
                }
            }
        }
    }
}

fn cand_segment(
    out: &mut Vec<CandUnit>,
    kind: CandKind,
    k: usize,
    kj: usize,
    n: usize,
    chunk: usize,
) {
    let mut lo = 0_usize;
    while lo < n {
        let hi = if n - lo < chunk { n } else { lo + chunk };
        out.push(CandUnit {
            kind,
            k,
            kj,
            lo,
            hi,
        });
        lo = hi;
    }
}

fn cand_units(cx: &CandCtx<'_>, units: &mut Vec<CandUnit>) {
    let model = cx.model;
    units.clear();
    for k in 0..cx.nfd {
        let fk = idx(cx.flist[k]);
        if model.flex_bvhadr[fk] < 0 || model.flex_elemnum[fk] == 0 {
            continue;
        }
        if cx.geom_live[k] {
            cand_segment(units, CandKind::Corner, k, 0, cx.ngv, usize::MAX);
            cand_segment(units, CandKind::GEdge, k, 0, cx.nge, usize::MAX);
        }
        if model.flex_dim[fk] >= 2 {
            for kv in 0..cx.nfd {
                if !cx.fok[k * cx.nfd + kv] {
                    continue;
                }
                let nvk = idx(model.flex_vertnum[idx(cx.flist[kv])]);
                cand_segment(units, CandKind::Vert, k, kv, nvk, usize::MAX);
            }
        }
        for kj in 0..=k {
            if !cx.fok[k * cx.nfd + kj] {
                continue;
            }
            let mut qt = k;
            let mut qe = kj;
            if kj < k && cx.surf[k].edgenum < cx.surf[kj].edgenum {
                qt = kj;
                qe = k;
            }
            let en = cx.surf[qe].edgenum;
            cand_segment(units, CandKind::Edge, qt, qe, en, usize::MAX);
        }
    }
}

/// Swept broadphase candidate generation reusing per-step [`CandTopo`] (`mjc_candidatesTopo`).
///
/// Tracks `sizeof(FlexPair)` allocations on `data.arena` (`parena` / `maxuse_arena`) identically
/// to C's arena candidate sink, raising [`WarningType::ContactFull`] and dropping remaining pairs
/// if the arena fills.
#[must_use]
#[allow(clippy::float_cmp)]
pub fn candidates_topo(
    model: &MjModel,
    data: &mut MjData,
    x: &[Real],
    gv: &[Real],
    ge: &[Real],
    gvgeom: &[i32],
    gegeom: &[i32],
    ngv: usize,
    nge: usize,
    radii: &[Real],
    thresh: Real,
    thresh_geom: Real,
    dfrom: &[Real],
    dto: &[Real],
    ghat: Real,
    nfv: usize,
    npt: usize,
    fidx: &[i32],
    pjnv: Option<&[i32]>,
    flist: &[i32],
    fxadr: &[i32],
    nfd: usize,
    pt2flex: &[i32],
    topo: &mut CandTopo,
) -> Vec<FlexPair> {
    let mut out = Vec::new();
    candidates_topo_into(
        model,
        data,
        x,
        gv,
        ge,
        gvgeom,
        gegeom,
        ngv,
        nge,
        radii,
        thresh,
        thresh_geom,
        dfrom,
        dto,
        ghat,
        nfv,
        npt,
        fidx,
        pjnv,
        flist,
        fxadr,
        nfd,
        pt2flex,
        topo,
        &mut out,
    );
    out
}

/// Zero-allocation swept broadphase candidate query writing pairs directly into `out`.
#[allow(clippy::float_cmp)]
pub(crate) fn candidates_topo_into(
    model: &MjModel,
    data: &mut MjData,
    x: &[Real],
    gv: &[Real],
    ge: &[Real],
    gvgeom: &[i32],
    gegeom: &[i32],
    ngv: usize,
    nge: usize,
    radii: &[Real],
    thresh: Real,
    thresh_geom: Real,
    dfrom: &[Real],
    dto: &[Real],
    ghat: Real,
    nfv: usize,
    npt: usize,
    fidx: &[i32],
    pjnv: Option<&[i32]>,
    flist: &[i32],
    fxadr: &[i32],
    nfd: usize,
    pt2flex: &[i32],
    topo: &mut CandTopo,
    out: &mut Vec<FlexPair>,
) {
    out.clear();
    let _ = (nfv, npt, pt2flex);
    if model_disabled(model, DisableFlags::CONSTRAINT)
        || model_disabled(model, DisableFlags::CONTACT)
    {
        return;
    }

    // 1) Per-point sweep travel (`dl`), per-flex max travel (`fsweep`), BVH staleness (`fstale`), `rmax`.
    for k in 0..nfd {
        let fk = idx(flist[k]);
        let off_k = idx(fxadr[k]);
        let nv_k = idx(model.flex_vertnum[fk]);
        let va_k = adr_or_zero(model.flex_vertadr[fk]);
        if !topo.fdyn[k] {
            topo.dl[off_k..off_k + nv_k].fill(0.0);
            topo.fsweep[k] = 0.0;
            topo.fstale[k] = 0.0;
            let mut rlo = if nv_k > 0 { radii[off_k] } else { 0.0 };
            let mut rm = rlo;
            for lv in 0..nv_k {
                let rv = radii[off_k + lv];
                if rv < rlo {
                    rlo = rv;
                }
                if rv > rm {
                    rm = rv;
                }
            }
            topo.surf[k].rad_unif = rlo == rm;
            topo.rmax[k] = rm;
            continue;
        }
        let mut sw2: Real = 0.0;
        let mut st2: Real = 0.0;
        let mut rlo = if nv_k > 0 { radii[off_k] } else { 0.0 };
        let mut rm = rlo;
        for lv in 0..nv_k {
            let v = off_k + lv;
            let vg = va_k + lv;
            let d0 = dto[3 * v] - dfrom[3 * v];
            let d1 = dto[3 * v + 1] - dfrom[3 * v + 1];
            let d2 = dto[3 * v + 2] - dfrom[3 * v + 2];
            let dd2 = d0 * d0 + d1 * d1 + d2 * d2;
            let s0 = x[3 * v] - data.flexvert_xpos[3 * vg];
            let s1 = x[3 * v + 1] - data.flexvert_xpos[3 * vg + 1];
            let s2 = x[3 * v + 2] - data.flexvert_xpos[3 * vg + 2];
            let ss2 = s0 * s0 + s1 * s1 + s2 * s2;
            topo.dl[v] = if dd2 > 0.0 { dd2.sqrt() } else { 0.0 };
            if dd2 > sw2 {
                sw2 = dd2;
            }
            if ss2 > st2 {
                st2 = ss2;
            }
            let rv = radii[v];
            if rv < rlo {
                rlo = rv;
            }
            if rv > rm {
                rm = rv;
            }
        }
        topo.fsweep[k] = if sw2 > 0.0 { sw2.sqrt() } else { 0.0 };
        topo.fstale[k] = if st2 > 0.0 { st2.sqrt() } else { 0.0 };
        topo.surf[k].rad_unif = rlo == rm;
        topo.rmax[k] = rm;
    }

    // 2) Flex-pair root-AABB cull and per-flex static geom-feature overlap check.
    let nbvhstatic = mjsize_usize(model.nbvhstatic);
    let mut any_bvh = false;
    let mut need_stamp = false;
    for k in 0..nfd {
        let fk = idx(flist[k]);
        let ba = model.flex_bvhadr[fk];
        let ne_k = model.flex_elemnum[fk];
        let mut gl = false;
        if topo.fdyn[k] && ba >= 0 && ne_k > 0 && (ngv > 0 || nge > 0) {
            let ra = &data.bvh_aabb_dyn[6 * (idx(ba) - nbvhstatic)..];
            let dr = if topo.rmax[k] > model.flex_radius[fk] {
                topo.rmax[k] - model.flex_radius[fk]
            } else {
                0.0
            };
            let box_g = thresh_geom + topo.fsweep[k] + model.flex_radius[fk] + topo.fstale[k] + dr;
            let ct_k = model.flex_contype[fk];
            let ca_k = model.flex_conaffinity[fk];
            let dim_k = model.flex_dim[fk];
            for c in 0..ngv {
                if gl {
                    break;
                }
                let gi_i = gvgeom[c];
                let gi = idx(gi_i);
                if dim_k == 1 && model.geom_type[gi] != (GeomType::Sphere as i32) {
                    continue;
                }
                if mask_filtered(
                    model.geom_contype[gi],
                    model.geom_conaffinity[gi],
                    ct_k,
                    ca_k,
                ) {
                    continue;
                }
                let bx = box_g + feat_radius(model, gi_i);
                if aabb_hit(ra, gv[3 * c], gv[3 * c + 1], gv[3 * c + 2], bx, bx, bx) {
                    gl = true;
                }
            }
            for c in 0..nge {
                if gl {
                    break;
                }
                let gi_i = gegeom[c];
                let gi = idx(gi_i);
                if mask_filtered(
                    model.geom_contype[gi],
                    model.geom_conaffinity[gi],
                    ct_k,
                    ca_k,
                ) {
                    continue;
                }
                let p0 = slice3(ge, 6 * c);
                let p1 = slice3(ge, 6 * c + 3);
                let bx = box_g + feat_radius(model, gi_i);
                let qbox = [
                    (p0[0] + p1[0]) / 2.0,
                    (p0[1] + p1[1]) / 2.0,
                    (p0[2] + p1[2]) / 2.0,
                    (p1[0] - p0[0]).abs() / 2.0 + bx,
                    (p1[1] - p0[1]).abs() / 2.0 + bx,
                    (p1[2] - p0[2]).abs() / 2.0 + bx,
                ];
                if aabb_overlap(ra, &qbox, 0.0) {
                    gl = true;
                }
            }
        }
        topo.geom_live[k] = gl;
        if gl {
            any_bvh = true;
            if nge > 0 {
                need_stamp = true;
            }
        }

        for kj in 0..=k {
            let mut ok = topo.fok[k * nfd + kj];
            if ok {
                let fj = idx(flist[kj]);
                let bb = model.flex_bvhadr[fj];
                if ba < 0 || bb < 0 || ne_k == 0 || model.flex_elemnum[fj] == 0 {
                    ok = false;
                } else if kj < k {
                    let ra = &data.bvh_aabb_dyn[6 * (idx(ba) - nbvhstatic)..];
                    let rb = &data.bvh_aabb_dyn[6 * (idx(bb) - nbvhstatic)..];
                    let rk = topo.rmax[k];
                    let rj = topo.rmax[kj];
                    let drk = if rk > model.flex_radius[fk] {
                        rk - model.flex_radius[fk]
                    } else {
                        0.0
                    };
                    let drj = if rj > model.flex_radius[fj] {
                        rj - model.flex_radius[fj]
                    } else {
                        0.0
                    };
                    let rpair = if rk > rj { rk } else { rj };
                    let pad = pad_eps(
                        pair_band_upper(rpair, 0.0, ghat)
                            + topo.fsweep[k]
                            + topo.fsweep[kj]
                            + topo.fstale[k]
                            + topo.fstale[kj]
                            + drk
                            + drj,
                    );
                    if !aabb_overlap(ra, rb, pad) {
                        ok = false;
                    }
                }
            }
            topo.fok_live[k * nfd + kj] = ok;
            topo.fok_live[kj * nfd + k] = ok;
            if ok {
                any_bvh = true;
                need_stamp = true;
            }
        }
    }

    with_slot::<ContinuousScratch, _>(data, SLOT_CONTINUOUS, |data, sc| {
        // 3) Lazily build dim-3 boundary surface tables when needed.
        for k in 0..nfd {
            if topo.surf[k].built {
                continue;
            }
            let mut need = topo.geom_live[k];
            if !need {
                for kj in 0..nfd {
                    if topo.fok_live[k * nfd + kj] {
                        need = true;
                        break;
                    }
                }
            }
            if !need {
                continue;
            }
            let off_k = idx(fxadr[k]);
            let is_surf_local = topo.is_surf.as_deref().map(|s| &s[off_k..]);
            build_dim3_surf(
                model,
                idx(flist[k]),
                is_surf_local,
                &mut topo.surf[k],
                &mut sc.ftab,
                &mut sc.fkey,
                &mut sc.etab,
                &mut sc.ekey,
            );
            if topo.surf[k].edgenum > topo.maxen {
                topo.maxen = topo.surf[k].edgenum;
            }
        }

        // 4) Per-flex dynamic-vertex bounding boxes and combined point-vs-geom bounding box.
        let mut pglo: [Real; 3] = [0.0; 3];
        let mut pghi: [Real; 3] = [0.0; 3];
        let mut pgmarg: Real = 0.0;
        let mut npg = 0_usize;
        for k in 0..nfd {
            let fb = &mut topo.fbox[7 * k..7 * k + 7];
            fb[6] = -1.0;
            if !topo.fdyn[k] {
                continue;
            }
            let off_k = idx(fxadr[k]);
            let nv_k = idx(model.flex_vertnum[idx(flist[k])]);
            let mut flo: [Real; 3] = [0.0; 3];
            let mut fhi: [Real; 3] = [0.0; 3];
            let mut fmarg: Real = 0.0;
            let mut fnpg = 0_usize;
            for lv in 0..nv_k {
                let v = off_k + lv;
                if fidx[v] < 0 && pjnv.is_none_or(|p| p[v] <= 0) {
                    continue;
                }
                if topo.is_surf.as_deref().is_some_and(|s| !s[v]) {
                    continue;
                }
                let marg = thresh + topo.dl[v] + radii[v];
                if fnpg == 0 || marg > fmarg {
                    fmarg = marg;
                }
                for c in 0..3 {
                    let xv = x[3 * v + c];
                    if fnpg == 0 || xv < flo[c] {
                        flo[c] = xv;
                    }
                    if fnpg == 0 || xv > fhi[c] {
                        fhi[c] = xv;
                    }
                }
                fnpg += 1;
            }
            if fnpg > 0 {
                for c in 0..3 {
                    fb[c] = (flo[c] + fhi[c]) / 2.0;
                    fb[3 + c] = (fhi[c] - flo[c]) / 2.0;
                    if npg == 0 || flo[c] < pglo[c] {
                        pglo[c] = flo[c];
                    }
                    if npg == 0 || fhi[c] > pghi[c] {
                        pghi[c] = fhi[c];
                    }
                }
                if npg == 0 || fmarg > pgmarg {
                    pgmarg = fmarg;
                }
                fb[6] = fmarg + f64_to_real(1e-9) * fmarg.abs() + f64_to_real(1e-9);
                npg += fnpg;
            }
        }
        pgmarg += f64_to_real(1e-9) * pgmarg.abs() + f64_to_real(1e-9);

        let cx = CandCtx {
            model,
            x,
            gv,
            ge,
            gvgeom,
            gegeom,
            ngv,
            nge,
            radii,
            thresh,
            thresh_geom,
            dfrom,
            dto,
            ghat,
            fidx,
            pjnv,
            flist,
            fxadr,
            nfd,
            dl: &topo.dl,
            fsweep: &topo.fsweep,
            fstale: &topo.fstale,
            rmax: &topo.rmax,
            fbox: &topo.fbox,
            geom_live: &topo.geom_live,
            fok: &topo.fok_live,
            ptbody: &topo.ptbody,
            surf: &topo.surf,
            is_surf: topo.is_surf.as_deref(),
            vcell_lo: topo.vcell_lo.as_deref(),
            vcell_hi: topo.vcell_hi.as_deref(),
            pglo,
            pghi,
            pgmarg,
            npg,
        };

        out.clear();
        let mut sink = CandSink { out, full: false };

        // 5) Serial candidate evaluation: point-vs-static-geom followed by BVH feature units.
        if cx.npg > 0 {
            let u = CandUnit {
                kind: CandKind::GeomVert,
                k: 0,
                kj: 0,
                lo: 0,
                hi: mjsize_usize(model.ngeom),
            };
            cand_run(&cx, data, &u, None, &mut sink);
        }

        if any_bvh {
            reuse_zero(&mut sc.stk, topo.maxbvh);
            reuse_zero(&mut sc.outel, topo.maxel);
            if need_stamp {
                reuse_fill(&mut sc.stamp_g, topo.maxen, -1_i32);
            } else {
                sc.stamp_g.clear();
            }
            let mut scratch = CandScratch {
                stk: &mut sc.stk,
                outel: &mut sc.outel,
                stamp_g: &mut sc.stamp_g,
                qid: 0,
            };
            cand_units(&cx, &mut sc.units);
            for unit in &sc.units {
                if sink.full {
                    break;
                }
                cand_run(&cx, data, unit, Some(&mut scratch), &mut sink);
            }
        }

        let full = sink.full;
        let nout = sink.out.len();
        if full {
            warning(
                data,
                WarningType::ContactFull,
                to_i32(nout).saturating_add(1),
            );
        }
    });
}

/// Standalone swept broadphase candidate query allocating a temporary [`CandTopo`]
/// (`mjc_candidates`).
#[must_use]
pub fn candidates(
    model: &MjModel,
    data: &mut MjData,
    x: &[Real],
    gv: &[Real],
    ge: &[Real],
    gvgeom: &[i32],
    gegeom: &[i32],
    ngv: usize,
    nge: usize,
    radii: &[Real],
    thresh: Real,
    thresh_geom: Real,
    dfrom: &[Real],
    dto: &[Real],
    ghat: Real,
    nfv: usize,
    npt: usize,
    fidx: &[i32],
    pjnv: Option<&[i32]>,
    flist: &[i32],
    fxadr: &[i32],
    nfd: usize,
    pt2flex: &[i32],
) -> Vec<FlexPair> {
    if model_disabled(model, DisableFlags::CONSTRAINT)
        || model_disabled(model, DisableFlags::CONTACT)
    {
        return Vec::new();
    }
    let mut topo = cand_topo_init(model, data, nfv, fidx, pjnv, flist, fxadr, nfd);
    candidates_topo(
        model,
        data,
        x,
        gv,
        ge,
        gvgeom,
        gegeom,
        ngv,
        nge,
        radii,
        thresh,
        thresh_geom,
        dfrom,
        dto,
        ghat,
        nfv,
        npt,
        fidx,
        pjnv,
        flist,
        fxadr,
        nfd,
        pt2flex,
        &mut topo,
    )
}

// ------------------------------ Rigid-body speculative geom-pair CCD ------------------------------

/// Compute linear (`dx`) and angular (`dw`) displacement of geom `g` over `[0, t]` from
/// `data.cdof * data.qvel`, returning an upper bound on the travel distance of any point on the
/// geom's surface (`mjc_geomStepMotion`).
#[allow(clippy::float_cmp)]
pub fn geom_step_motion(
    model: &MjModel,
    data: &MjData,
    g: usize,
    t: Real,
    dx: &mut [Real; 3],
    dw: &mut [Real; 3],
) -> Real {
    zero3(dx);
    zero3(dw);
    if g >= mjsize_usize(model.ngeom) {
        return 0.0;
    }
    let bodyid = idx(model.geom_bodyid[g]);
    let weld = idx(model.body_weldid[bodyid]);
    if weld == 0 {
        return 0.0;
    }

    let mut cvel: [Real; 6] = [0.0; 6];
    let mut b = weld;
    while b > 0 {
        let dofnum = idx(model.body_dofnum[b]);
        if dofnum > 0 {
            let bda = idx(model.body_dofadr[b]);
            for j in 0..dofnum {
                let qv = data.qvel[bda + j];
                if qv != 0.0 {
                    let cdof = &data.cdof[6 * (bda + j)..6 * (bda + j) + 6];
                    for k in 0..6 {
                        cvel[k] += cdof[k] * qv;
                    }
                }
            }
        }
        b = idx(model.body_parentid[b]);
    }

    let gpos = slice3(&data.geom_xpos, 3 * g);
    let root = idx(model.body_rootid[bodyid]);
    let com = slice3(&data.subtree_com, 3 * root);
    let gvel = transform_spatial(&cvel, false, &gpos, &com, None);

    if model.geom_type[g] != (GeomType::Sphere as i32) {
        *dw = scl3(&[gvel[0], gvel[1], gvel[2]], t);
    }
    *dx = scl3(&[gvel[3], gvel[4], gvel[5]], t);

    norm3(dx) + norm3(dw) * model.geom_rbound[g]
}

#[inline]
fn advance_geom_pose(obj: &mut CcdObj<'_>, dx: &[Real; 3], dw: &[Real; 3], step: Real) {
    add_to_scl3(&mut obj.pos, dx, step);

    let wnorm = norm3(dw);
    if wnorm * step < MJ_MINVAL {
        return;
    }

    let mat = obj.mat;
    let axis = scl3(dw, 1.0 / wnorm);
    let dq = axis_angle_2_quat(&axis, wnorm * step);
    let dmat = quat_2_mat(&dq);
    obj.mat = mul_mat_mat3(&dmat, &mat);
}

#[inline]
fn eval_geom_pair_dist(
    model: &MjModel,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    distmax: Real,
    x1: &mut [Real; 3],
    x2: &mut [Real; 3],
    normal: &mut [Real; 3],
) -> Real {
    let type1 = obj1.geom_type;
    let type2 = obj2.geom_type;
    let r1 = if type1 == (GeomType::Sphere as i32) || type1 == (GeomType::Capsule as i32) {
        obj1.size[0]
    } else {
        0.0
    };
    let r2 = if type2 == (GeomType::Sphere as i32) || type2 == (GeomType::Capsule as i32) {
        obj2.size[0]
    } else {
        0.0
    };
    let cutoff = distmax + r1 + r2;

    if type1 == (GeomType::Plane as i32) {
        let n = [obj1.mat[2], obj1.mat[5], obj1.mat[8]];
        let dir = [-n[0], -n[1], -n[2]];
        let s = obj2.support(&dir);
        obj2.nsupp = 1;
        obj2.suppind[0] = obj2.vertindex;
        obj2.suppvert[0..3].copy_from_slice(&s);

        *x2 = add_scl3(&s, &n, -r2);
        let dist = dot3(&n, x2) - dot3(&n, &obj1.pos);
        *x1 = add_scl3(x2, &n, -dist);
        *normal = scl3(&n, 1.0);
        return dist;
    }
    if type2 == (GeomType::Plane as i32) {
        let n = [obj2.mat[2], obj2.mat[5], obj2.mat[8]];
        let dir = [-n[0], -n[1], -n[2]];
        let s = obj1.support(&dir);
        obj1.nsupp = 1;
        obj1.suppind[0] = obj1.vertindex;
        obj1.suppvert[0..3].copy_from_slice(&s);

        *x1 = add_scl3(&s, &n, -r1);
        let dist = dot3(&n, x1) - dot3(&n, &obj2.pos);
        *x2 = add_scl3(x1, &n, -dist);
        *normal = scl3(&n, -1.0);
        return dist;
    }

    *normal = [0.0, 0.0, 1.0];
    let max_iter = usize::try_from(model.opt.ccd_iterations.max(0)).unwrap_or(0);
    let dist = gjk(
        obj1,
        obj2,
        x1,
        x2,
        cutoff,
        model.opt.ccd_tolerance,
        max_iter,
    );
    if dist <= cutoff {
        let mut diff = [x2[0] - x1[0], x2[1] - x1[1], x2[2] - x1[2]];
        if normalize3(&mut diff) > 0.0 {
            *normal = diff;
        }
        add_to_scl3(x1, normal, r1);
        add_to_scl3(x2, normal, -r2);
    }
    dist - (r1 + r2)
}

#[inline]
fn find_explicit_geom_pair(model: &MjModel, g1: usize, g2: usize) -> Option<usize> {
    let (g1_i, g2_i) = (to_i32(g1), to_i32(g2));
    let npair = mjsize_usize(model.npair);
    for i in 0..npair {
        let p1 = model.pair_geom1[i];
        let p2 = model.pair_geom2[i];
        if (p1 == g1_i && p2 == g2_i) || (p1 == g2_i && p2 == g1_i) {
            return Some(i);
        }
    }
    None
}

#[inline]
fn contact_dist(
    model: &MjModel,
    g1: usize,
    g2: usize,
    margin: Real,
    t: Real,
    closing_dist: Real,
) -> Real {
    let mut solref: [Real; MJ_NREF] = [0.0; MJ_NREF];
    let mut solimp: [Real; MJ_NIMP] = [0.0; MJ_NIMP];
    if let Some(ipair) = find_explicit_geom_pair(model, g1, g2) {
        solref.copy_from_slice(&model.pair_solref[MJ_NREF * ipair..MJ_NREF * (ipair + 1)]);
        solimp.copy_from_slice(&model.pair_solimp[MJ_NIMP * ipair..MJ_NIMP * (ipair + 1)]);
    } else {
        let mut condim = 0_i32;
        let mut friction: [Real; 5] = [0.0; 5];
        let mut adhesion: Real = 0.0;
        contact_param(
            model,
            &mut condim,
            &mut solref,
            &mut solimp,
            &mut friction,
            &mut adhesion,
            to_i32(g1),
            to_i32(g2),
            -1,
            -1,
        );
    }
    let raw_ref = solref;
    let raw_imp = solimp;
    assign_ref(model, &mut solref, &raw_ref);
    assign_imp(model, &mut solimp, &raw_imp);
    if (solref[0] > 0.0) ^ (solref[1] > 0.0) {
        solref = default_solref();
    }

    let dt = model.opt.timestep;
    let imp = mju_min(MJ_MAXIMP, mju_max(MJ_MINIMP, solimp[1]));
    let mut delta = mju_max(f64_to_real(1e-4), solimp[2]);
    if dt > 0.0 {
        let (mut k0, mut b0) = if solref[0] > 0.0 {
            let tau_ref = if !model_disabled(model, DisableFlags::REFSAFE) && !is_metric(model) {
                mju_max(2.0 * dt, solref[0])
            } else {
                mju_max(MJ_MINVAL, solref[0])
            };
            let d_ratio = mju_max(MJ_MINVAL, solref[1]);
            let denom = mju_max(MJ_MINVAL, tau_ref * tau_ref * d_ratio * d_ratio);
            ((dt * dt) / denom, 2.0 * dt / tau_ref)
        } else {
            (-solref[0] * dt * dt, -solref[1] * dt)
        };

        if is_metric(model) {
            if !model_disabled(model, DisableFlags::REFSAFE) && solref[0] > 0.0 && k0 > imp {
                let excess = k0 / imp;
                let fmax = MJ_MAXIMP * (1.0 - imp) / mju_max(MJ_MINVAL, imp * (1.0 - MJ_MAXIMP));
                k0 = imp;
                b0 = mju_min(b0 / excess.sqrt(), imp * mju_max(0.0, fmax - 2.0));
            }
            if k0 > MJ_MINVAL {
                let rem = 1.0 - t - t * (b0 + k0);
                delta = (rem / k0) * closing_dist;
            }
        } else if k0 > MJ_MINVAL {
            let rem = 1.0 - t - b0;
            delta = (rem / k0) * closing_dist;
        }
    }
    margin - delta
}

#[inline]
fn pullback_geom_point(obj: &CcdObj<'_>, data: &MjData, x_t: &[Real; 3]) -> [Real; 3] {
    let g = idx(obj.geom);
    let diff = sub3(x_t, &obj.pos);
    let local = mul_mat_t_vec3(&obj.mat, &diff);
    let gmat = slice9(&data.geom_xmat, 9 * g);
    let gpos = slice3(&data.geom_xpos, 3 * g);
    let mut x_0 = mul_mat_vec3(&gmat, &local);
    add_to3(&mut x_0, &gpos);
    x_0
}

#[inline]
fn is_body_pair_excluded(model: &MjModel, b1: i32, b2: i32) -> bool {
    let lo = i32_as_u32(b1.min(b2));
    let hi = i32_as_u32(b1.max(b2));
    let sig = (lo << 16).wrapping_add(hi);
    let nexclude = mjsize_usize(model.nexclude);
    for i in 0..nexclude {
        if i32_as_u32(model.exclude_signature[i]) == sig {
            return true;
        }
    }
    false
}

#[inline]
fn is_geom_pair_within_margin(
    model: &MjModel,
    data: &MjData,
    g1: usize,
    g2: usize,
    margin: Real,
) -> bool {
    let type1 = model.geom_type[g1];
    let type2 = model.geom_type[g2];
    if type1 == (GeomType::Plane as i32) && type2 == (GeomType::Plane as i32) {
        return false;
    }
    let mut obj1 = init_ccd_obj(model, Some(data), to_i32(g1), 0.0);
    let mut obj2 = init_ccd_obj(model, Some(data), to_i32(g2), 0.0);
    if type1 == (GeomType::Sphere as i32) {
        obj1.set_point_support();
    }
    if type1 == (GeomType::Capsule as i32) {
        obj1.set_line_support();
    }
    if type2 == (GeomType::Sphere as i32) {
        obj2.set_point_support();
    }
    if type2 == (GeomType::Capsule as i32) {
        obj2.set_line_support();
    }

    let tol = margin + model.opt.ccd_tolerance;
    let mut x1 = obj1.pos;
    let mut x2 = obj2.pos;
    let mut normal: [Real; 3] = [0.0; 3];
    eval_geom_pair_dist(
        model,
        &mut obj1,
        &mut obj2,
        tol,
        &mut x1,
        &mut x2,
        &mut normal,
    ) <= tol
}

fn is_ray_occluded(
    model: &MjModel,
    data: &MjData,
    g1: usize,
    g2: usize,
    a: &[Real; 3],
    b: &[Real; 3],
) -> bool {
    let ab = sub3(b, a);
    let len2 = dot3(&ab, &ab);
    if len2 < MJ_MINVAL * MJ_MINVAL {
        return false;
    }

    let eps = f64_to_real(1e-5);
    let pnt = add_scl3(a, &ab, eps);
    let vec = scl3(&ab, 1.0 - 2.0 * eps);

    let mid = add_scl3(a, &ab, 0.5);
    let half_len = len2.sqrt() / 2.0;

    let b1 = model.geom_bodyid[g1];
    let b2 = model.geom_bodyid[g2];
    let weld1 = model.body_weldid[idx(b1)];
    let weld2 = model.body_weldid[idx(b2)];
    let p1 = model.body_weldid[idx(model.body_parentid[idx(weld1)])];
    let fltparent = !model_disabled(model, DisableFlags::FILTERPARENT);
    let ct1 = model.geom_contype[g1];
    let ca1 = model.geom_conaffinity[g1];

    let ngeom = mjsize_usize(model.ngeom);
    for g3 in 0..ngeom {
        let gtype = model.geom_type[g3];
        if g3 == g1 || g3 == g2 || !geom_supported(gtype) {
            continue;
        }

        if model.geom_rbound[g3] > 0.0 {
            let g3_pos = slice3(&data.geom_xpos, 3 * g3);
            let diff = sub3(&g3_pos, &mid);
            let max_r = model.geom_rbound[g3] + half_len;
            if dot3(&diff, &diff) > max_r * max_r {
                continue;
            }
        }

        let b3 = model.geom_bodyid[g3];
        let weld3 = model.body_weldid[idx(b3)];
        if weld3 == weld1 || (weld3 == weld2 && weld2 != 0) {
            continue;
        }
        let p3 = model.body_weldid[idx(model.body_parentid[idx(weld3)])];
        let ct3 = model.geom_contype[g3];
        let ca3 = model.geom_conaffinity[g3];
        let ipair = find_explicit_geom_pair(model, g1, g3);
        if ipair.is_none()
            && (((ct1 & ca3) == 0 && (ct3 & ca1) == 0)
                || is_body_pair_excluded(model, b1, b3)
                || (fltparent && weld1 != 0 && weld3 != 0 && (weld1 == p3 || weld3 == p1)))
        {
            continue;
        }

        let hit = if gtype == (GeomType::Plane as i32) {
            let gpos = slice3(&data.geom_xpos, 3 * g3);
            let gmat = slice9(&data.geom_xmat, 9 * g3);
            let n = [gmat[2], gmat[5], gmat[8]];
            let diff = sub3(a, &gpos);
            let da = dot3(&diff, &n);
            let db = da + dot3(&ab, &n);
            da * db <= 0.0 && (da.abs() > eps || db.abs() > eps)
        } else if gtype == (GeomType::Mesh as i32) {
            let x = ray_mesh(model, data, g3, &pnt, &vec, None);
            (0.0..=1.0).contains(&x)
        } else {
            let gpos = slice3(&data.geom_xpos, 3 * g3);
            let gmat = slice9(&data.geom_xmat, 9 * g3);
            let gsize = slice3(&model.geom_size, 3 * g3);
            let x = ray_geom(&gpos, &gmat, &gsize, &pnt, &vec, gtype, None);
            (0.0..=1.0).contains(&x)
        };

        if hit {
            let raw_margin = match ipair {
                Some(ip) => model.pair_margin[ip],
                None => model.geom_margin[g1] + model.geom_margin[g3],
            };
            let margin3 = assign_margin(model, raw_margin);
            if !is_geom_pair_within_margin(model, data, g1, g3, margin3) {
                return true;
            }
        }
    }
    false
}

fn is_witness_occluded(
    model: &MjModel,
    data: &MjData,
    g1: usize,
    g2: usize,
    g_fast: usize,
    g_slow: usize,
    obj1: &CcdObj<'_>,
    obj2: &CcdObj<'_>,
    x1_t: &[Real; 3],
    x2_t: &[Real; 3],
) -> Option<([Real; 3], [Real; 3])> {
    let x1_0 = pullback_geom_point(obj1, data, x1_t);
    let x2_0 = pullback_geom_point(obj2, data, x2_t);
    if is_ray_occluded(model, data, g1, g2, &x1_0, x1_t)
        || is_ray_occluded(model, data, g2, g1, &x2_0, x2_t)
        || is_ray_occluded(model, data, g_fast, g_slow, x1_t, x2_t)
    {
        None
    } else {
        Some((x1_0, x2_0))
    }
}

/// Directed conservative advancement between rigid geoms `g1` and `g2` over `model.opt.timestep`,
/// writing up to 4 speculative contacts into `con` (or testing unoccluded impact when `con` is
/// empty) and returning the number of contacts (`mjc_advanceGeomPair`).
pub fn advance_geom_pair(
    model: &MjModel,
    data: &MjData,
    g1: usize,
    g2: usize,
    margin: Real,
    con: &mut [MjPreContact],
) -> usize {
    let ngeom = mjsize_usize(model.ngeom);
    if g1 >= ngeom || g2 >= ngeom {
        return 0;
    }
    let type1 = model.geom_type[g1];
    let type2 = model.geom_type[g2];
    if !geom_supported(type1)
        || !geom_supported(type2)
        || (type1 == (GeomType::Plane as i32) && type2 == (GeomType::Plane as i32))
    {
        return 0;
    }

    let mut dx1: [Real; 3] = [0.0; 3];
    let mut dw1: [Real; 3] = [0.0; 3];
    let mut dx2: [Real; 3] = [0.0; 3];
    let mut dw2: [Real; 3] = [0.0; 3];
    let s1 = geom_step_motion(model, data, g1, model.opt.timestep, &mut dx1, &mut dw1);
    let s2 = geom_step_motion(model, data, g2, model.opt.timestep, &mut dx2, &mut dw2);
    let sweep = s1 + s2;
    if sweep < MJ_MINVAL {
        return 0;
    }

    let dx = sub3(&dx1, &dx2);
    let rot_sweep = (s1 - norm3(&dx1)) + (s2 - norm3(&dx2));

    let mut obj1 = init_ccd_obj(model, Some(data), to_i32(g1), 0.0);
    let mut obj2 = init_ccd_obj(model, Some(data), to_i32(g2), 0.0);
    if type1 == (GeomType::Sphere as i32) {
        obj1.set_point_support();
    }
    if type1 == (GeomType::Capsule as i32) {
        obj1.set_line_support();
    }
    if type2 == (GeomType::Sphere as i32) {
        obj2.set_point_support();
    }
    if type2 == (GeomType::Capsule as i32) {
        obj2.set_line_support();
    }

    let r1 = if type1 == (GeomType::Sphere as i32) || type1 == (GeomType::Capsule as i32) {
        obj1.size[0]
    } else {
        0.0
    };
    let r2 = if type2 == (GeomType::Sphere as i32) || type2 == (GeomType::Capsule as i32) {
        obj2.size[0]
    } else {
        0.0
    };
    let distmax = sweep + margin;

    let mut x1 = obj1.pos;
    let mut x2 = obj2.pos;
    let mut normal: [Real; 3] = [0.0; 3];
    let dist0 = eval_geom_pair_dist(
        model,
        &mut obj1,
        &mut obj2,
        distmax,
        &mut x1,
        &mut x2,
        &mut normal,
    );

    if dist0 <= margin || dist0 - margin > sweep {
        return 0;
    }

    let target = f64_to_real(0.02) * (dist0 - margin) + margin;
    let rel_tol = mju_max(model.opt.ccd_tolerance, (target - margin) / 2.0);
    let mut t: Real = 0.0;
    let mut dist = dist0;

    for _ in 0..MJ_RIGID_CCD_MAXITER {
        let clearance = dist - target;
        if clearance <= rel_tol {
            break;
        }

        let dir_sweep = dot3(&normal, &dx) + rot_sweep;
        if dir_sweep <= MJ_MINVAL {
            return 0;
        }

        let step = clearance / dir_sweep;
        t += step;
        if t >= 1.0 {
            return 0;
        }

        let core1 = add_scl3(&x1, &normal, -r1);
        let core2 = add_scl3(&x2, &normal, r2);
        let diff1 = sub3(&core1, &obj1.pos);
        let diff2 = sub3(&core2, &obj2.pos);
        let local1 = mul_mat_t_vec3(&obj1.mat, &diff1);
        let local2 = mul_mat_t_vec3(&obj2.mat, &diff2);

        advance_geom_pose(&mut obj1, &dx1, &dw1, step);
        advance_geom_pose(&mut obj2, &dx2, &dw2, step);

        let tmp1 = mul_mat_vec3(&obj1.mat, &local1);
        x1 = add3(&obj1.pos, &tmp1);
        let tmp2 = mul_mat_vec3(&obj2.mat, &local2);
        x2 = add3(&obj2.pos, &tmp2);

        dist = eval_geom_pair_dist(
            model,
            &mut obj1,
            &mut obj2,
            distmax,
            &mut x1,
            &mut x2,
            &mut normal,
        );

        if dist - margin > (1.0 - t) * sweep {
            return 0;
        }
    }

    let rel1 = sub3(&x1, &obj1.pos);
    let rel2 = sub3(&x2, &obj2.pos);
    let rot1 = cross(&dw1, &rel1);
    let rot2 = cross(&dw2, &rel2);
    let dp1 = add3(&dx1, &rot1);
    let dp2 = add3(&dx2, &rot2);

    let drel = sub3(&dp1, &dp2);
    let vn = dot3(&normal, &drel);
    let closing_dist = mju_max(vn, (dist0 - dist) / mju_max(t, MJ_MINVAL));

    if dist - target > rel_tol {
        if vn <= MJ_MINVAL || dist - margin > (1.0 - t) * vn {
            return 0;
        }
        t += (dist - target) / vn;
    }
    if closing_dist <= 0.0 {
        return 0;
    }

    let (g_fast, g_slow) = if s1 >= s2 { (g1, g2) } else { (g2, g1) };
    if con.is_empty() {
        return usize::from(
            is_witness_occluded(model, data, g1, g2, g_fast, g_slow, &obj1, &obj2, &x1, &x2)
                .is_some(),
        );
    }

    let mut nx = 1_usize;
    let mut x1_all: [[Real; 3]; 4] = [[0.0; 3]; 4];
    let mut x2_all: [[Real; 3]; 4] = [[0.0; 3]; 4];
    let mut dist_all: [Real; 4] = [0.0; 4];
    x1_all[0] = x1;
    x2_all[0] = x2;
    dist_all[0] = dist;

    let has_plane = type1 == (GeomType::Plane as i32) || type2 == (GeomType::Plane as i32);
    if !model_disabled(model, DisableFlags::NATIVECCD)
        && (has_plane || !model_disabled(model, DisableFlags::MULTICCD))
    {
        let pad = 2.0 * mju_max(0.0, dist) + (1.0 - t) * closing_dist + model.opt.ccd_tolerance;
        obj1.margin = pad;
        obj2.margin = pad;
        add_to_scl3(&mut x1_all[0], &normal, pad / 2.0);
        add_to_scl3(&mut x2_all[0], &normal, -pad / 2.0);
        nx = multicontact(
            &mut obj1,
            &mut obj2,
            &mut x1_all,
            &mut x2_all,
            &mut dist_all,
            4,
            mjsize_usize(model.nmeshdegmax),
            mjsize_usize(model.npolygonmax),
        );
        for i in 0..nx {
            add_to_scl3(&mut x1_all[i], &normal, -pad / 2.0);
            add_to_scl3(&mut x2_all[i], &normal, pad / 2.0);
        }
    }

    let cdist = contact_dist(model, g1, g2, margin, t, closing_dist);
    let w1 = s1 / sweep;
    let w2 = s2 / sweep;
    let mut ncon = 0_usize;
    for i in 0..nx {
        if let Some((x1_0, x2_0)) = is_witness_occluded(
            model, data, g1, g2, g_fast, g_slow, &obj1, &obj2, &x1_all[i], &x2_all[i],
        ) && ncon < con.len()
        {
            con[ncon].pos = [
                w1 * x1_0[0] + w2 * x2_0[0],
                w1 * x1_0[1] + w2 * x2_0[1],
                w1 * x1_0[2] + w2 * x2_0[2],
            ];
            con[ncon].dist = cdist;
            con[ncon].normal = normal;
            con[ncon].tangent = [0.0, 0.0, 0.0];
            ncon += 1;
        }
    }
    ncon
}

#[cfg(test)]
mod tests {
    use mujoco_types::{JointType, MjModelSizes};

    use super::*;

    const EYE: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    #[test]
    fn flex_pair_layout_and_distance_kernels() {
        assert_eq!(size_of::<FlexPair>(), 24);
        assert_eq!(align_of::<FlexPair>(), 4);
        assert!(
            (standoff(f64_to_real(0.05), f64_to_real(0.02)) - f64_to_real(0.02)).abs()
                <= f64_to_real(1e-12)
        );

        // Point above right triangle in z = 0 plane.
        let p = [f64_to_real(0.25), f64_to_real(0.25), f64_to_real(0.5)];
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        let mut cp: [Real; 3] = [0.0; 3];
        let mut w: [Real; 3] = [0.0; 3];
        let d_tri = pt_tri(&p, &a, &b, &c, &mut cp, &mut w);
        assert!((d_tri - f64_to_real(0.5)).abs() < f64_to_real(1e-6));
        assert!((w[0] - f64_to_real(0.5)).abs() < f64_to_real(1e-6));
        assert!((w[1] - f64_to_real(0.25)).abs() < f64_to_real(1e-6));
        assert!((w[2] - f64_to_real(0.25)).abs() < f64_to_real(1e-6));

        // Orthogonal skew segments separated by 0.4 along z.
        let p1 = [-1.0, 0.0, 0.0];
        let p2 = [1.0, 0.0, 0.0];
        let q1 = [0.0, -1.0, f64_to_real(0.4)];
        let q2 = [0.0, 1.0, f64_to_real(0.4)];
        let mut cp1: [Real; 3] = [0.0; 3];
        let mut cp2: [Real; 3] = [0.0; 3];
        let mut st: [Real; 2] = [0.0; 2];
        let d_seg = seg_seg(&p1, &p2, &q1, &q2, &mut cp1, &mut cp2, &mut st);
        assert!((d_seg - f64_to_real(0.4)).abs() < f64_to_real(1e-6));
        assert!((st[0] - f64_to_real(0.5)).abs() < f64_to_real(1e-6));
        assert!((st[1] - f64_to_real(0.5)).abs() < f64_to_real(1e-6));
    }

    #[test]
    fn pair_band_zero_ignoring_and_deformable_advance() {
        let pair = FlexPair {
            pair_type: FlexPairType::FlexVertTri,
            idx: [0, 1, 2, 3],
            g: -1,
        };
        let mut verts = [0_i32; 4];
        assert_eq!(pair_verts(&mut verts, &pair), 4);
        assert_eq!(verts, [0, 1, 2, 3]);

        // Zero radius on vertex 0 is ignored because triangle vertices carry positive radius 0.03.
        let radii = [0.0, f64_to_real(0.03), f64_to_real(0.03), f64_to_real(0.03)];
        let pb = pair_band(&pair, &radii, f64_to_real(0.1));
        assert!((pb - f64_to_real(0.03)).abs() < f64_to_real(1e-6));

        let sizes = MjModelSizes {
            nbody: 1,
            narena: 1024,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("world model");
        model.body_mocapid[0] = -1;
        model.body_treeid[0] = -1;
        let data = MjData::new(&model);

        let x = [
            f64_to_real(0.2),
            f64_to_real(0.2),
            f64_to_real(0.5),
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ];
        // Vertex 0 plunges -2.0 along z toward triangle (1, 2, 3) on a different flex.
        let dxw = [
            0.0,
            0.0,
            f64_to_real(-2.0),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let pt2flex = [0_i32, 1, 1, 1];
        let mut n: [Real; 3] = [0.0; 3];
        let mut idv = [0_i32; 4];
        let mut cw: [Real; 4] = [0.0; 4];
        let (g0, nidx) = pair_gap(
            &pair,
            &model,
            &data,
            &x,
            &[],
            &[],
            &radii,
            &mut n,
            &mut idv,
            &mut cw,
            10.0,
        );
        assert_eq!(nidx, 4);
        assert!((g0 - f64_to_real(0.5)).abs() < f64_to_real(1e-6));

        let mut app = [0_i32; 1];
        let mut toi: [Real; 1] = [0.0; 1];
        let alpha = advance(
            &model,
            &data,
            &x,
            &dxw,
            &[],
            &[],
            &radii,
            4,
            &[pair],
            &[g0],
            &pt2flex,
            Some(&mut app),
            Some(&mut toi),
        );
        // Gap shrinks from 0.5 to 0.2 * 0.5 = 0.1 over dz = -0.4 -> alpha = 0.4 / 2.0 = 0.2.
        assert_eq!(app[0], 1);
        assert!((alpha - f64_to_real(0.2)).abs() < f64_to_real(1e-5));
        assert!((toi[0] - alpha).abs() < f64_to_real(1e-6));
    }

    #[test]
    fn speculative_advance_geom_pair_catches_fast_sphere_vs_plane() {
        let sizes = MjModelSizes {
            nq: 1,
            nv: 1,
            nbody: 2,
            njnt: 1,
            ntree: 1,
            ngeom: 2,
            narena: 4096,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("sphere-plane model");
        model.opt.timestep = f64_to_real(0.01);
        model.body_mocapid.fill(-1);
        model.body_treeid[0] = -1;
        model.body_treeid[1] = 0;
        model.body_parentid[1] = 0;
        model.body_rootid[1] = 1;
        model.body_weldid[1] = 1;
        model.body_jntadr[1] = 0;
        model.body_jntnum[1] = 1;
        model.body_dofadr[1] = 0;
        model.body_dofnum[1] = 1;
        model.jnt_type[0] = JointType::Slide as i32;
        model.jnt_bodyid[0] = 1;
        model.jnt_dofadr[0] = 0;
        model.dof_bodyid[0] = 1;
        model.dof_parentid[0] = -1;

        // Geom 0: static ground plane at z = 0.
        model.geom_type[0] = GeomType::Plane as i32;
        model.geom_bodyid[0] = 0;
        model.geom_dataid[0] = -1;
        model.geom_contype[0] = 1;
        model.geom_conaffinity[0] = 1;

        // Geom 1: sphere of radius 0.1 at z = 0.25 moving at vz = -50 m/s (dz = -0.5 in dt = 0.01).
        model.geom_type[1] = GeomType::Sphere as i32;
        model.geom_bodyid[1] = 1;
        model.geom_dataid[1] = -1;
        model.geom_contype[1] = 1;
        model.geom_conaffinity[1] = 1;
        model.geom_size[3] = f64_to_real(0.1);
        model.geom_rbound[1] = f64_to_real(0.1);

        let mut data = MjData::new(&model);
        data.geom_xpos[0..3].copy_from_slice(&[0.0, 0.0, 0.0]);
        data.geom_xmat[0..9].copy_from_slice(&EYE);
        data.geom_xpos[3..6].copy_from_slice(&[0.0, 0.0, f64_to_real(0.25)]);
        data.geom_xmat[9..18].copy_from_slice(&EYE);
        data.subtree_com[3..6].copy_from_slice(&[0.0, 0.0, f64_to_real(0.25)]);
        data.cdof[5] = 1.0;
        data.qvel[0] = f64_to_real(-50.0);

        let mut out = [MjPreContact::default(); 4];
        let ncon = advance_geom_pair(&model, &data, 0, 1, 0.0, &mut out);
        assert_eq!(ncon, 1);
        assert!(out[0].dist < 0.0);
        assert!((out[0].normal[2] - 1.0).abs() < f64_to_real(1e-6));
    }
}

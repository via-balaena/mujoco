// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Position-, velocity-, and acceleration-stage sensor evaluation (`mj_sensorPos`, `mj_sensorVel`,
//! `mj_sensorAcc`, `mj_computeSensor`), delayed/interval history buffer reads, contact/rangefinder/
//! tactile/distance queries, user sensor callbacks, and potential/kinetic energy re-exports
//! (`src/engine/engine_sensor.h` and `src/engine/engine_sensor.c` port).

#![forbid(unsafe_code)]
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

use core::cmp::Ordering;

use mujoco_types::{
    ConDataField, ConstraintType, DataType, DisableFlags, EnableFlags, GeomType, MJ_CONDATA_SIZE,
    MJ_MAXCONPAIR, MJ_MAXVAL, MJ_MINVAL, MJ_NCONDATA, MJ_NSENS, MJ_PI, MjContact, MjData, MjModel,
    MjPreContact, MjSize, ObjType, ProjectionType, RayDataField, Real, SdfType, SensorType,
    SleepState, Stage, TrnType, condata_size, f64_to_real, i32_to_real, usize_to_real,
};

use crate::collision::{
    box_box,
    convex::{self, CcdObj, hausdorff, init_ccd_obj, init_ccd_obj_site},
    gjk::{CcdConfig, CcdStatus, ccd},
    primitive,
    sdf::{self, MjSdf, distance, init_single_sdf},
};
use crate::core_util::{
    JacSumScratch, MJ_MAX_FLEX_INTERP_W, contact_body_weight, contact_force, flex_body, is_sparse,
    jac_dif_pair, jac_sum_with_scratch, model_disabled, model_enabled, object_acceleration,
    object_velocity, rod_has_twist,
};
use crate::flex_util::rod_contact_jac;
use crate::math::{
    add_scl3, add_to_scl3, add_to3, add3, dot3, mju_clip, mju_max, mju_min, mul_mat_t_vec,
    mul_mat_t_vec3, mul_mat_vec, mul_mat_vec3, norm3, normalize3, normalize4, scl_in_place, scl3,
    sub, sub3, zero, zero3,
};
pub use crate::passive::{energy_pos, energy_vel};
use crate::ray::{multi_ray, ray, ray_geom, ray_site_mesh};
use crate::scratch::{SLOT_MISC, reuse_cap, reuse_fill, reuse_zero, with_slot};
use crate::sleep::sleep_state;
use crate::smooth::{rne_post_constraint, subtree_vel};
use crate::sort::mj_partial_sort;
use crate::spatial::{cross, mul_quat, neg_quat, quat_2_mat, transform_spatial};
use crate::support::{cam_intrinsics, read_sensor};

// ------------------------------ Index & slice helpers ------------------------------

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
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

#[inline]
#[allow(clippy::cast_lossless, clippy::unnecessary_cast)]
const fn f32_to_real(x: f32) -> Real {
    x as Real
}

#[inline]
#[allow(clippy::cast_precision_loss)]
const fn i32_to_f32(x: i32) -> f32 {
    x as f32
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

// ------------------------------ Geometry, camera & contact Jacobian helpers ------------------------------

/// Compute pixel center ray `(origin, direction)` for `(col, row)` in a camera image (`mju_camPixelRay`).
fn cam_pixel_ray(
    cam_xpos: &[Real; 3],
    cam_xmat: &[Real; 9],
    col: i32,
    row: i32,
    fx: Real,
    fy: Real,
    cx: Real,
    cy: Real,
    projection: i32,
    ortho_extent: Real,
) -> ([Real; 3], [Real; 3]) {
    let px = i32_to_real(col) + f64_to_real(0.5) - cx;
    let py = i32_to_real(row) + f64_to_real(0.5) - cy;

    if projection == (ProjectionType::Perspective as i32) {
        let dir_cam = [px / fx, -py / fy, -1.0];
        let mut direction = mul_mat_vec3(cam_xmat, &dir_cam);
        let _ = normalize3(&mut direction);
        (*cam_xpos, direction)
    } else {
        let direction = [-cam_xmat[2], -cam_xmat[5], -cam_xmat[8]];
        let half_extent = ortho_extent / 2.0;
        let offset_cam = [(px / fx) * half_extent, (-py / fy) * half_extent, 0.0];
        let offset_world = mul_mat_vec3(cam_xmat, &offset_cam);
        let origin = add3(cam_xpos, &offset_world);
        (origin, direction)
    }
}

/// Return `true` if `point` lies strictly inside primitive shape `(pos, mat, size, geom_type)`
/// (`mju_insidePrimitive`).
fn inside_primitive(
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    geom_type: GeomType,
    point: &[Real; 3],
) -> bool {
    let vec = sub3(point, pos);
    if geom_type == GeomType::Sphere {
        return dot3(&vec, &vec) < size[0] * size[0];
    }

    let plocal = mul_mat_t_vec3(mat, &vec);
    match geom_type {
        GeomType::Capsule => {
            let z = plocal[2];
            let z_clamped = mju_clip(z, -size[1], size[1]);
            let z_diff = z - z_clamped;
            let z_dist_sq = z_diff * z_diff;
            plocal[0] * plocal[0] + plocal[1] * plocal[1] + z_dist_sq < size[0] * size[0]
        }
        GeomType::Ellipsoid => {
            (plocal[0] * plocal[0]) / (size[0] * size[0])
                + (plocal[1] * plocal[1]) / (size[1] * size[1])
                + (plocal[2] * plocal[2]) / (size[2] * size[2])
                < 1.0
        }
        GeomType::Cylinder => {
            plocal[2].abs() < size[1]
                && plocal[0] * plocal[0] + plocal[1] * plocal[1] < size[0] * size[0]
        }
        GeomType::Box => {
            plocal[0].abs() < size[0] && plocal[1].abs() < size[1] && plocal[2].abs() < size[2]
        }
        GeomType::Plane => plocal[2] < 0.0,
        _ => false,
    }
}

/// Return `true` if `point` lies inside site `siteid` (convex hull for mesh sites, `mj_insideSite`).
fn inside_site(model: &MjModel, data: &MjData, siteid: usize, point: &[Real; 3]) -> bool {
    let Ok(gtype) = GeomType::try_from(model.site_type[siteid]) else {
        return false;
    };
    let pos = slice3(&data.site_xpos, 3 * siteid);
    let mat = slice9(&data.site_xmat, 9 * siteid);
    let size = slice3(&model.site_size, 3 * siteid);

    if gtype == GeomType::Mesh {
        let Ok(meshid) = usize::try_from(model.site_dataid[siteid]) else {
            return false;
        };
        let pn_raw = model.mesh_polynum[meshid];
        if pn_raw <= 0 {
            return false;
        }
        let pn = idx(pn_raw);

        let vec_site = sub3(point, &pos);
        let plocal_site = mul_mat_t_vec3(&mat, &vec_site);

        let vec_mesh = sub3(&plocal_site, &slice3(&model.mesh_pos, 3 * meshid));
        let meshmat = quat_2_mat(&slice4(&model.mesh_quat, 4 * meshid));
        let plocal = mul_mat_t_vec3(&meshmat, &vec_mesh);

        if plocal[0].abs() > size[0] || plocal[1].abs() > size[1] || plocal[2].abs() > size[2] {
            return false;
        }

        let vbase = 3 * idx(model.mesh_vertadr[meshid]);
        let polyadr = idx(model.mesh_polyadr[meshid]);
        for p in 0..pn {
            let pnl = slice3(&model.mesh_polynormal, 3 * (polyadr + p));
            let pv_adr = idx(model.mesh_polyvertadr[polyadr + p]);
            let v0_idx = vbase + 3 * idx(model.mesh_polyvert[pv_adr]);
            let v0 = &model.mesh_vert[v0_idx..v0_idx + 3];
            let c = pnl[0] * f32_to_real(v0[0])
                + pnl[1] * f32_to_real(v0[1])
                + pnl[2] * f32_to_real(v0[2]);
            let dd = pnl[0] * plocal[0] + pnl[1] * plocal[1] + pnl[2] * plocal[2] - c;
            if dd > 0.0 {
                return false;
            }
        }
        return true;
    }

    inside_primitive(&pos, &mat, &size, gtype, point)
}

/// Smallest signed distance between two [`CcdObj`] descriptors via native GJK/EPA (`ccdDistance`).
fn ccd_distance(
    model: &MjModel,
    obj1: &mut CcdObj<'_>,
    obj2: &mut CcdObj<'_>,
    distmax: Real,
    fromto: &mut [Real; 6],
) -> Real {
    let config = CcdConfig {
        max_iterations: usize::try_from(model.opt.ccd_iterations.max(0)).unwrap_or(0),
        tolerance: model.opt.ccd_tolerance,
        max_contacts: 1,
        dist_cutoff: distmax,
        npolygonmax: 0,
        nmeshdegmax: 0,
    };
    let mut status = CcdStatus::default();
    let dist = ccd(&config, &mut status, obj1, obj2);
    if status.nx > 0 {
        fromto[0..3].copy_from_slice(&status.x1[0]);
        fromto[3..6].copy_from_slice(&status.x2[0]);
    }
    if dist < distmax { dist } else { distmax }
}

/// Pairwise narrowphase kernel lookup matching `mjCOLLISIONFUNC[type1][type2]` (`type1 <= type2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DistCollider {
    PlaneSphere,
    PlaneCapsule,
    PlaneCylinder,
    PlaneBox,
    PlaneConvex,
    ConvexHfield,
    HfieldSdf,
    SphereSphere,
    SphereCapsule,
    SphereCylinder,
    SphereBox,
    CapsuleCapsule,
    CapsuleBox,
    BoxBox,
    Convex,
    MeshSdf,
    Sdf,
}

#[inline]
const fn lookup_dist_collider(type1: i32, type2: i32) -> Option<DistCollider> {
    const PLANE: i32 = GeomType::Plane as i32;
    const HFIELD: i32 = GeomType::Hfield as i32;
    const SPHERE: i32 = GeomType::Sphere as i32;
    const CAPSULE: i32 = GeomType::Capsule as i32;
    const ELLIPSOID: i32 = GeomType::Ellipsoid as i32;
    const CYLINDER: i32 = GeomType::Cylinder as i32;
    const BOX: i32 = GeomType::Box as i32;
    const MESH: i32 = GeomType::Mesh as i32;
    const SDF: i32 = GeomType::Sdf as i32;

    match (type1, type2) {
        (PLANE, SPHERE) => Some(DistCollider::PlaneSphere),
        (PLANE, CAPSULE) => Some(DistCollider::PlaneCapsule),
        (PLANE, CYLINDER) => Some(DistCollider::PlaneCylinder),
        (PLANE, BOX) => Some(DistCollider::PlaneBox),
        (PLANE, ELLIPSOID | MESH | SDF) => Some(DistCollider::PlaneConvex),

        (HFIELD, SPHERE | CAPSULE | ELLIPSOID | CYLINDER | BOX | MESH) => {
            Some(DistCollider::ConvexHfield)
        }
        (HFIELD, SDF) => Some(DistCollider::HfieldSdf),

        (SPHERE, SPHERE) => Some(DistCollider::SphereSphere),
        (SPHERE, CAPSULE) => Some(DistCollider::SphereCapsule),
        (SPHERE, CYLINDER) => Some(DistCollider::SphereCylinder),
        (SPHERE, BOX) => Some(DistCollider::SphereBox),
        (CAPSULE, CAPSULE) => Some(DistCollider::CapsuleCapsule),
        (CAPSULE, BOX) => Some(DistCollider::CapsuleBox),
        (SPHERE | CAPSULE | ELLIPSOID | CYLINDER | BOX | SDF, SDF) => Some(DistCollider::Sdf),

        (SPHERE, ELLIPSOID | MESH)
        | (CAPSULE, ELLIPSOID | CYLINDER | MESH)
        | (ELLIPSOID, ELLIPSOID | CYLINDER | BOX | MESH)
        | (CYLINDER, CYLINDER | BOX | MESH)
        | (BOX | MESH, MESH) => Some(DistCollider::Convex),

        (BOX, BOX) => Some(DistCollider::BoxBox),
        (MESH, SDF) => Some(DistCollider::MeshSdf),

        _ => None,
    }
}

/// Smallest signed distance and witness segment between geoms `geom1` and `geom2` (`mj_geomDistance`).
fn geom_distance_pair(
    model: &MjModel,
    data: &mut MjData,
    geom1: usize,
    geom2: usize,
    distmax: Real,
    fromto: &mut [Real; 6],
) -> Real {
    *fromto = [0.0; 6];

    let flip = model.geom_type[geom1] > model.geom_type[geom2];
    let (g1, g2) = if flip { (geom2, geom1) } else { (geom1, geom2) };
    let type1 = model.geom_type[g1];
    let type2 = model.geom_type[g2];

    let Some(kind) = lookup_dist_collider(type1, type2) else {
        return distmax;
    };

    if !model_disabled(model, DisableFlags::NATIVECCD)
        && matches!(kind, DistCollider::Convex | DistCollider::BoxBox)
    {
        let mut obj1 = init_ccd_obj(model, Some(data), to_i32(geom1), 0.0);
        let mut obj2 = init_ccd_obj(model, Some(data), to_i32(geom2), 0.0);
        return ccd_distance(model, &mut obj1, &mut obj2, distmax, fromto);
    }

    let mut con = [MjPreContact::default(); MJ_MAXCONPAIR];
    let num = match kind {
        DistCollider::PlaneSphere => {
            primitive::plane_sphere(model, data, &mut con, g1, g2, distmax)
        }
        DistCollider::PlaneCapsule => {
            primitive::plane_capsule(model, data, &mut con, g1, g2, distmax)
        }
        DistCollider::PlaneCylinder => {
            primitive::plane_cylinder(model, data, &mut con, g1, g2, distmax)
        }
        DistCollider::PlaneBox => primitive::plane_box(model, data, &mut con, g1, g2, distmax),
        DistCollider::PlaneConvex => convex::plane_convex(model, data, &mut con, g1, g2, distmax),
        DistCollider::ConvexHfield => convex::convex_hfield(model, data, &mut con, g1, g2, distmax),
        DistCollider::HfieldSdf => sdf::hfield_sdf(model, data, &mut con, g1, g2, distmax),
        DistCollider::SphereSphere => {
            primitive::sphere_sphere(model, data, &mut con, g1, g2, distmax)
        }
        DistCollider::SphereCapsule => {
            primitive::sphere_capsule(model, data, &mut con, g1, g2, distmax)
        }
        DistCollider::SphereCylinder => {
            primitive::sphere_cylinder(model, data, &mut con, g1, g2, distmax)
        }
        DistCollider::SphereBox => box_box::sphere_box(model, data, &mut con, g1, g2, distmax),
        DistCollider::CapsuleCapsule => {
            primitive::capsule_capsule(model, data, &mut con, g1, g2, distmax)
        }
        DistCollider::CapsuleBox => box_box::capsule_box(model, data, &mut con, g1, g2, distmax),
        DistCollider::BoxBox => box_box::box_box(model, data, &mut con, g1, g2, distmax),
        DistCollider::Convex => convex::convex(model, data, &mut con, g1, g2, distmax),
        DistCollider::MeshSdf => sdf::mesh_sdf(model, data, &mut con, g1, g2, distmax),
        DistCollider::Sdf => sdf::sdf(model, data, &mut con, g1, g2, distmax),
    };

    let mut dist = distmax;
    let mut smallest: Option<usize> = None;
    for (i, item) in con.iter().enumerate().take(num) {
        let dist_i = item.dist;
        if dist_i < dist || (dist_i == dist && smallest.is_none()) {
            dist = dist_i;
            smallest = Some(i);
        }
    }

    if let Some(best) = smallest {
        let sign: Real = if flip { -1.0 } else { 1.0 };
        let p0 = add_scl3(&con[best].pos, &con[best].normal, -sign * dist / 2.0);
        let p1 = add_scl3(&con[best].pos, &con[best].normal, sign * dist / 2.0);
        fromto[0..3].copy_from_slice(&p0);
        fromto[3..6].copy_from_slice(&p1);
    }

    dist
}

/// Smallest signed distance between an infinite plane geom and a site (`planeSiteDistance`).
fn plane_site_distance(
    model: &MjModel,
    data: &MjData,
    plane_id: usize,
    site_id: usize,
    flip: bool,
    distmax: Real,
    fromto: &mut [Real; 6],
) -> Real {
    let mut site_obj = init_ccd_obj_site(model, Some(data), site_id, 0.0);
    let pmat = slice9(&data.geom_xmat, 9 * plane_id);
    let ppos = slice3(&data.geom_xpos, 3 * plane_id);
    let normal = [pmat[2], pmat[5], pmat[8]];
    let neg_normal = [-normal[0], -normal[1], -normal[2]];

    let pt_site = site_obj.support(&neg_normal);
    let diff = sub3(&pt_site, &ppos);
    let dist = dot3(&diff, &normal);
    if dist >= distmax {
        return distmax;
    }

    let pt_plane = add_scl3(&pt_site, &normal, -dist);
    if flip {
        fromto[0..3].copy_from_slice(&pt_site);
        fromto[3..6].copy_from_slice(&pt_plane);
    } else {
        fromto[0..3].copy_from_slice(&pt_plane);
        fromto[3..6].copy_from_slice(&pt_site);
    }
    dist
}

/// Smallest signed distance and witness segment between two objects (geom or site, `mj_objectDistance`).
fn object_distance(
    model: &MjModel,
    data: &mut MjData,
    type1: ObjType,
    id1: usize,
    type2: ObjType,
    id2: usize,
    distmax: Real,
    fromto: &mut [Real; 6],
) -> Real {
    *fromto = [0.0; 6];

    if type1 == ObjType::Geom && type2 == ObjType::Geom {
        return geom_distance_pair(model, data, id1, id2, distmax, fromto);
    }

    if type1 == ObjType::Geom && model.geom_type[id1] == (GeomType::Plane as i32) {
        return plane_site_distance(model, data, id1, id2, false, distmax, fromto);
    }
    if type2 == ObjType::Geom && model.geom_type[id2] == (GeomType::Plane as i32) {
        return plane_site_distance(model, data, id2, id1, true, distmax, fromto);
    }

    let mut obj1 = if type1 == ObjType::Site {
        init_ccd_obj_site(model, Some(data), id1, 0.0)
    } else {
        init_ccd_obj(model, Some(data), to_i32(id1), 0.0)
    };
    let mut obj2 = if type2 == ObjType::Site {
        init_ccd_obj_site(model, Some(data), id2, 0.0)
    } else {
        init_ccd_obj(model, Some(data), to_i32(id2), 0.0)
    };

    ccd_distance(model, &mut obj1, &mut obj2, distmax, fromto)
}

#[inline]
fn no_dofs(model: &MjModel, body: &[i32]) -> bool {
    let b0 = idx(body[0]);
    let wid0 = if model.body_treeid[b0] >= 0 {
        model.body_weldid[b0]
    } else {
        0
    };
    for &b_raw in &body[1..] {
        let bu = idx(b_raw);
        let wid = if model.body_treeid[bu] >= 0 {
            model.body_weldid[bu]
        } else {
            0
        };
        if wid != wid0 {
            return false;
        }
    }
    true
}

#[inline]
fn contact_single_body(model: &MjModel, con: &MjContact) -> Option<[usize; 2]> {
    let mut bid = [0_usize; 2];
    for side in 0..2 {
        if let Ok(g) = usize::try_from(con.geom[side]) {
            bid[side] = idx(model.geom_bodyid[g]);
        } else if con.vert[side] >= 0 {
            let f = idx(con.flex[side]);
            if model.flex_interp[f] == 0 && !rod_has_twist(model, f) {
                let gv = idx(model.flex_vertadr[f] + con.vert[side]);
                bid[side] = idx(model.flex_vertbodyid[gv]);
            } else {
                return None;
            }
        } else {
            return None;
        }
    }
    Some(bid)
}

#[derive(Default)]
struct ContactJacScratch {
    jacdifp: Vec<Real>,
    jacdifr: Vec<Real>,
    jac1p: Vec<Real>,
    jac2p: Vec<Real>,
    jac1r: Vec<Real>,
    jac2r: Vec<Real>,
    chain: Vec<i32>,
    jac_sum: JacSumScratch,
}

#[derive(Default)]
struct SensorScratch {
    con_jac: ContactJacScratch,
    matches: Vec<ContactInfo>,
    heap: Vec<ContactInfo>,
    wrench: Vec<Real>,
    pos: Vec<Real>,
    frame: Vec<Real>,
    ray_vec: Vec<Real>,
    ray_geomid: Vec<i32>,
    ray_dist: Vec<Real>,
    ray_normals: Vec<Real>,
    seen_geom: Vec<bool>,
    contact_geom_ids: Vec<usize>,
    read_buf: Vec<Real>,
}

/// Compute contact translational (and optional rotational) Jacobian difference for flex contact
/// velocity queries (`mj_contactJacobian`).
fn contact_jacobian_vel(
    model: &MjModel,
    data: &MjData,
    con: &MjContact,
    need_ang: bool,
    sc: &mut ContactJacScratch,
) -> usize {
    let nv = mjsize_usize(model.nv);
    let issparse = is_sparse(model);

    if let Some(body) = contact_single_body(model, con) {
        let body_i32 = [to_i32(body[0]), to_i32(body[1])];
        if no_dofs(model, &body_i32) {
            return 0;
        }
        reuse_zero(&mut sc.jac1p, 3 * nv);
        reuse_zero(&mut sc.jac2p, 3 * nv);
        if need_ang {
            reuse_zero(&mut sc.jac1r, 3 * nv);
            reuse_zero(&mut sc.jac2r, 3 * nv);
            return jac_dif_pair(
                model,
                data,
                if issparse { Some(&mut sc.chain) } else { None },
                body[0],
                body[1],
                &con.pos,
                &con.pos,
                Some(&mut sc.jac1p),
                Some(&mut sc.jac2p),
                Some(&mut sc.jacdifp),
                Some(&mut sc.jac1r),
                Some(&mut sc.jac2r),
                Some(&mut sc.jacdifr),
                issparse,
                true,
            );
        }
        return jac_dif_pair(
            model,
            data,
            if issparse { Some(&mut sc.chain) } else { None },
            body[0],
            body[1],
            &con.pos,
            &con.pos,
            Some(&mut sc.jac1p),
            Some(&mut sc.jac2p),
            Some(&mut sc.jacdifp),
            None,
            None,
            None,
            issparse,
            true,
        );
    }

    let mut bid = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
    let mut bweight = [0.0 as Real; 2 * MJ_MAX_FLEX_INTERP_W];
    let nb0 = contact_body_weight(model, data, con, 0, &mut bid, Some(&mut bweight));
    scl_in_place(&mut bweight[..nb0], -1.0);
    let nb1 = contact_body_weight(
        model,
        data,
        con,
        1,
        &mut bid[nb0..],
        Some(&mut bweight[nb0..]),
    );
    let nb = nb0 + nb1;
    if nb == 0 || no_dofs(model, &bid[..nb]) {
        return 0;
    }

    let nv_chain = jac_sum_with_scratch(
        model,
        data,
        &mut sc.chain,
        &bid[..nb],
        &bweight[..nb],
        &con.pos,
        &mut sc.jacdifp,
        if need_ang {
            Some(&mut sc.jacdifr)
        } else {
            None
        },
        need_ang,
        &mut sc.jac_sum,
    );
    if nv_chain > 0 {
        let chain_slice: &[i32] = if issparse { &sc.chain[..nv_chain] } else { &[] };
        for side in 0..2 {
            if let Ok(f) = usize::try_from(con.flex[side])
                && rod_has_twist(model, f)
            {
                rod_contact_jac(
                    model,
                    data,
                    con,
                    side,
                    nv_chain,
                    chain_slice,
                    Some(&mut sc.jacdifp),
                    if need_ang {
                        Some(&mut sc.jacdifr)
                    } else {
                        None
                    },
                );
            }
        }
    }
    nv_chain
}

// ------------------------------ Sensor utilities (`engine_sensor.c`) ------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct ContactInfo {
    criterion: Real,
    id: usize,
    flip: bool,
}

#[inline]
fn contact_info_cmp(a: &ContactInfo, b: &ContactInfo) -> Ordering {
    if a.criterion < b.criterion {
        Ordering::Less
    } else if a.criterion > b.criterion {
        Ordering::Greater
    } else {
        a.id.cmp(&b.id)
    }
}

/// Evaluate tactile penetration depth and optional tangential slip speeds across all taxels of
/// `mesh_id` on `geom_id` (`tactileTaxelBatch`).
fn tactile_taxel_batch(
    model: &MjModel,
    data: &MjData,
    mesh_id: usize,
    geom_id: usize,
    parent_weld: usize,
    contact_geom_ids: &[usize],
    sensordata: &mut [Real],
) {
    let ncon = idx(model.mesh_vertnum[mesh_id]);
    if ncon == 0 {
        return;
    }

    let geom_pos = slice3(&data.geom_xpos, 3 * geom_id);
    let geom_mat = slice9(&data.geom_xmat, 9 * geom_id);
    let vert_adr = 3 * idx(model.mesh_vertadr[mesh_id]);
    let norm_adr = 3 * idx(model.mesh_normaladr[mesh_id]);

    let has_frame = model.mesh_normalnum[mesh_id] == 3 * model.mesh_vertnum[mesh_id];
    let normal_stride = if has_frame { 9 } else { 3 };

    for j in 0..ncon {
        let pos = [
            f32_to_real(model.mesh_vert[vert_adr + 3 * j]),
            f32_to_real(model.mesh_vert[vert_adr + 3 * j + 1]),
            f32_to_real(model.mesh_vert[vert_adr + 3 * j + 2]),
        ];

        let mut xpos = mul_mat_vec3(&geom_mat, &pos);
        add_to3(&mut xpos, &geom_pos);

        for &geom in contact_geom_ids {
            if geom == geom_id {
                continue;
            }
            let body = idx(model.geom_bodyid[geom]);
            let gtype_raw = model.geom_type[geom];

            let geom_sdf = if gtype_raw == (GeomType::Sdf as i32) {
                init_single_sdf(model, geom)
            } else if gtype_raw == (GeomType::Mesh as i32) {
                let did_raw = model.geom_dataid[geom];
                let Ok(did) = usize::try_from(did_raw) else {
                    continue;
                };
                if model.mesh_octadr[did] == -1 {
                    continue;
                }
                MjSdf {
                    plugin: [None, None],
                    id: [did_raw, -1],
                    sdf_type: SdfType::Single,
                    geomtype: [GeomType::Mesh, GeomType::Sphere],
                    ..MjSdf::default()
                }
            } else if gtype_raw == (GeomType::Hfield as i32) {
                continue;
            } else {
                let Ok(gt) = GeomType::try_from(gtype_raw) else {
                    continue;
                };
                MjSdf {
                    plugin: [None, None],
                    id: [to_i32(geom), -1],
                    sdf_type: SdfType::Single,
                    geomtype: [gt, GeomType::Sphere],
                    ..MjSdf::default()
                }
            };

            let tmp = sub3(&xpos, &slice3(&data.geom_xpos, 3 * geom));
            let mut lpos = mul_mat_t_vec3(&slice9(&data.geom_xmat, 9 * geom), &tmp);

            if geom_sdf.plugin[0].is_some()
                && let Ok(did) = usize::try_from(model.geom_dataid[geom])
            {
                let mesh_mat = quat_2_mat(&slice4(&model.mesh_quat, 4 * did));
                lpos = mul_mat_vec3(&mesh_mat, &lpos);
                add_to3(&mut lpos, &slice3(&model.mesh_pos, 3 * did));
            }

            let depth = mju_min(distance(model, data, &geom_sdf, &lpos), 0.0);
            if depth == 0.0 {
                continue;
            }

            let vel_sensor = transform_spatial(
                &slice6(&data.cvel, 6 * parent_weld),
                false,
                &xpos,
                &slice3(&data.subtree_com, 3 * idx(model.body_rootid[parent_weld])),
                None,
            );
            let vel_other = transform_spatial(
                &slice6(&data.cvel, 6 * body),
                false,
                &xpos,
                &slice3(&data.subtree_com, 3 * idx(model.body_rootid[body])),
                None,
            );
            let vel_rel = sub3(
                &[vel_sensor[3], vel_sensor[4], vel_sensor[5]],
                &[vel_other[3], vel_other[4], vel_other[5]],
            );

            sensordata[j] = mju_max(sensordata[j], -depth);

            if has_frame {
                let vel_rel_geom = mul_mat_t_vec3(&geom_mat, &vel_rel);
                let nbase = norm_adr + normal_stride * j;
                let tang1 = [
                    f32_to_real(model.mesh_normal[nbase + 3]),
                    f32_to_real(model.mesh_normal[nbase + 4]),
                    f32_to_real(model.mesh_normal[nbase + 5]),
                ];
                let tang2 = [
                    f32_to_real(model.mesh_normal[nbase + 6]),
                    f32_to_real(model.mesh_normal[nbase + 7]),
                    f32_to_real(model.mesh_normal[nbase + 8]),
                ];
                sensordata[ncon + j] += dot3(&vel_rel_geom, &tang1).abs();
                sensordata[2 * ncon + j] += dot3(&vel_rel_geom, &tang2).abs();
            }
        }
    }
}

#[inline]
fn contact_body_id(model: &MjModel, con: &MjContact, side: usize) -> i32 {
    if let Ok(g) = usize::try_from(con.geom[side]) {
        model.geom_bodyid[g]
    } else {
        flex_body(model, con, side)
    }
}

#[inline]
fn is_body_in_subtree(model: &MjModel, mut body: usize, root: usize) -> bool {
    while body > root {
        body = idx(model.body_parentid[body]);
    }
    body == root
}

#[inline]
fn find_limit_constraint(data: &MjData, ctype: ConstraintType, objid: i32) -> Option<usize> {
    let start = idx(data.ne + data.nf);
    let end = idx(data.nefc);
    let ctype_raw = ctype as i32;
    (start..end).find(|&j| data.efc_type[j] == ctype_raw && data.efc_id[j] == objid)
}

#[inline]
fn resolve_dist_target(model: &MjModel, type_raw: i32, id: usize) -> (ObjType, usize, usize) {
    let out_type = if type_raw == (ObjType::Site as i32) {
        ObjType::Site
    } else {
        ObjType::Geom
    };
    if type_raw == (ObjType::Body as i32) {
        (
            out_type,
            idx(model.body_geomadr[id]),
            idx(model.body_geomnum[id]),
        )
    } else {
        (out_type, id, 1)
    }
}

/// Apply `model.sensor_cutoff[i]` clamping to `data_buf` according to `model.sensor_datatype[i]`
/// (`applyCutoff`).
fn apply_cutoff(model: &MjModel, i: usize, data_buf: &mut [Real]) {
    let cutoff = model.sensor_cutoff[i];
    if cutoff <= 0.0 {
        return;
    }

    let stype = model.sensor_type[i];
    if stype == (SensorType::Contact as i32) || stype == (SensorType::GeomFromTo as i32) {
        return;
    }

    let dim = idx(model.sensor_dim[i]).min(data_buf.len());
    let dtype = model.sensor_datatype[i];
    if dtype == (DataType::Real as i32) {
        for slot in &mut data_buf[..dim] {
            *slot = mju_clip(*slot, -cutoff, cutoff);
        }
    } else if dtype == (DataType::Positive as i32) {
        for slot in &mut data_buf[..dim] {
            *slot = mju_min(cutoff, *slot);
        }
    }
}

fn get_xpos_xmat(
    data: &MjData,
    type_raw: i32,
    id: usize,
    sensor_id: usize,
) -> ([Real; 3], [Real; 9]) {
    match ObjType::try_from(type_raw) {
        Ok(ObjType::XBody) => (slice3(&data.xpos, 3 * id), slice9(&data.xmat, 9 * id)),
        Ok(ObjType::Body) => (slice3(&data.xipos, 3 * id), slice9(&data.ximat, 9 * id)),
        Ok(ObjType::Geom) => (
            slice3(&data.geom_xpos, 3 * id),
            slice9(&data.geom_xmat, 9 * id),
        ),
        Ok(ObjType::Site) => (
            slice3(&data.site_xpos, 3 * id),
            slice9(&data.site_xmat, 9 * id),
        ),
        Ok(ObjType::Camera) => (
            slice3(&data.cam_xpos, 3 * id),
            slice9(&data.cam_xmat, 9 * id),
        ),
        _ => panic!("invalid object type {type_raw} in sensor {sensor_id}"),
    }
}

fn get_xquat(
    model: &MjModel,
    data: &MjData,
    type_raw: i32,
    id: usize,
    sensor_id: usize,
) -> [Real; 4] {
    match ObjType::try_from(type_raw) {
        Ok(ObjType::XBody) => slice4(&data.xquat, 4 * id),
        Ok(ObjType::Body) => slice4(&data.xiquat, 4 * id),
        Ok(ObjType::Geom) => slice4(&data.geom_xquat, 4 * id),
        Ok(ObjType::Site) => slice4(&data.site_xquat, 4 * id),
        Ok(ObjType::Camera) => {
            let body_q = slice4(&data.xquat, 4 * idx(model.cam_bodyid[id]));
            let cam_q = slice4(&model.cam_quat, 4 * id);
            mul_quat(&body_q, &cam_q)
        }
        _ => panic!("invalid object type {type_raw} in sensor {sensor_id}"),
    }
}

/// Project 3D world position `target_xpos` onto camera image plane in pixels (`camProject`).
fn cam_project(
    sensordata: &mut [Real],
    target_xpos: &[Real; 3],
    cam_xpos: &[Real; 3],
    cam_xmat: &[Real; 9],
    cam_res: &[i32; 2],
    cam_fovy: Real,
    cam_intrinsic: &[f32],
    cam_sensorsize: &[f32],
) {
    let (fx, fy) = if cam_sensorsize[0] != 0.0 && cam_sensorsize[1] != 0.0 {
        // Match C float arithmetic `(cam_intrinsic[k] / cam_sensorsize[k]) * cam_res[k]` before widening.
        (
            f32_to_real((cam_intrinsic[0] / cam_sensorsize[0]) * i32_to_f32(cam_res[0])),
            f32_to_real((cam_intrinsic[1] / cam_sensorsize[1]) * i32_to_f32(cam_res[1])),
        )
    } else {
        let f = f64_to_real(0.5) / (cam_fovy * MJ_PI / f64_to_real(360.0)).tan()
            * i32_to_real(cam_res[1]);
        (f, f)
    };

    let relative_pos = sub3(target_xpos, cam_xpos);
    let mut cam_pos = [0.0 as Real; 3];
    mul_mat_t_vec(&mut cam_pos, cam_xmat, &relative_pos, 3, 3);

    let mut denom = cam_pos[2];
    if denom.abs() < MJ_MINVAL {
        if denom < 0.0 {
            denom = mju_min(denom, -MJ_MINVAL);
        } else {
            denom = mju_max(denom, MJ_MINVAL);
        }
    }

    sensordata[0] = -fx * (cam_pos[0] / denom) + i32_to_real(cam_res[0]) / 2.0;
    sensordata[1] = fy * (cam_pos[1] / denom) + i32_to_real(cam_res[1]) / 2.0;
}

#[inline]
fn check_match(model: &MjModel, body: i32, geom: i32, type_raw: i32, id: i32) -> bool {
    if type_raw == (ObjType::Unknown as i32) || type_raw == (ObjType::Site as i32) {
        return true;
    }
    if type_raw == (ObjType::Geom as i32) {
        return id == geom;
    }
    if type_raw == (ObjType::Body as i32) {
        return id == body;
    }
    if type_raw == (ObjType::XBody as i32) {
        return body >= 0 && id >= 0 && is_body_in_subtree(model, idx(body), idx(id));
    }
    false
}

/// Match contact `conid` against sensor object pair `(type1, id1)` and `(type2, id2)`, returning
/// `0` on mismatch, `1` for regular normal, or `-1` for flipped normal (`matchContact`).
fn match_contact(
    model: &MjModel,
    data: &MjData,
    conid: usize,
    type1: i32,
    id1: i32,
    type2: i32,
    id2: i32,
) -> i32 {
    let unknown = ObjType::Unknown as i32;
    if type1 == unknown && type2 == unknown {
        return 1;
    }

    let con = &data.contact[conid];
    if type1 == (ObjType::Site as i32) && (id1 < 0 || !inside_site(model, data, idx(id1), &con.pos))
    {
        return 0;
    }

    let geom1 = con.geom[0];
    let geom2 = con.geom[1];
    let body1 = contact_body_id(model, con, 0);
    let body2 = contact_body_id(model, con, 1);

    let match11 = check_match(model, body1, geom1, type1, id1);
    let match12 = check_match(model, body2, geom2, type1, id1);
    let match21 = check_match(model, body1, geom1, type2, id2);
    let match22 = check_match(model, body2, geom2, type2, id2);

    if !match11 && !match12 {
        return 0;
    }
    if !match21 && !match22 {
        return 0;
    }

    if type1 != unknown && type2 != unknown {
        let order_regular = match11 && match22;
        let order_reverse = match12 && match21;
        if order_regular && !order_reverse {
            return 1;
        }
        if order_reverse && !order_regular {
            return -1;
        }
        if order_regular && order_reverse {
            return 1;
        }
    } else if type1 != unknown {
        return if match11 { 1 } else { -1 };
    } else if type2 != unknown {
        return if match22 { 1 } else { -1 };
    }

    0
}

/// Populate one contact sensor slot for all enabled `mjNCONDATA` fields (`copySensorData`).
fn copy_sensor_data(
    model: &MjModel,
    data: &MjData,
    slot: &mut [Real],
    offsets: &[Option<usize>; MJ_NCONDATA],
    id: usize,
    flg_flip: bool,
    nfound: usize,
    sc: &mut ContactJacScratch,
) {
    if let Some(off) = offsets[ConDataField::Found as usize] {
        slot[off] = usize_to_real(nfound);
    }

    let off_force = offsets[ConDataField::Force as usize];
    let off_torque = offsets[ConDataField::Torque as usize];
    if off_force.is_some() || off_torque.is_some() {
        let forcetorque = contact_force(model, data, id);
        if let Some(off) = off_force {
            slot[off..off + 3].copy_from_slice(&forcetorque[0..3]);
            if flg_flip {
                slot[off + 2] *= -1.0;
            }
        }
        if let Some(off) = off_torque {
            slot[off..off + 3].copy_from_slice(&forcetorque[3..6]);
            if flg_flip {
                slot[off + 2] *= -1.0;
            }
        }
    }

    if let Some(off) = offsets[ConDataField::Dist as usize] {
        slot[off] = data.contact[id].dist;
    }

    if let Some(off) = offsets[ConDataField::Pos as usize] {
        slot[off..off + 3].copy_from_slice(&data.contact[id].pos);
    }

    if let Some(off) = offsets[ConDataField::Normal as usize] {
        let mut nrm = slice3(&data.contact[id].frame, 0);
        if flg_flip {
            nrm = scl3(&nrm, -1.0);
        }
        slot[off..off + 3].copy_from_slice(&nrm);
    }

    if let Some(off) = offsets[ConDataField::Tangent as usize] {
        let mut tng = slice3(&data.contact[id].frame, 3);
        if flg_flip {
            tng = scl3(&tng, -1.0);
        }
        slot[off..off + 3].copy_from_slice(&tng);
    }

    let off_linvel = offsets[ConDataField::LinVel as usize];
    let off_angvel = offsets[ConDataField::AngVel as usize];
    if off_linvel.is_some() || off_angvel.is_some() {
        let con = &data.contact[id];
        let mut linvel = [0.0 as Real; 3];
        let mut angvel = [0.0 as Real; 3];

        let side0_single =
            con.geom[0] >= 0 || (con.vert[0] >= 0 && model.flex_interp[idx(con.flex[0])] == 0);
        let side1_single =
            con.geom[1] >= 0 || (con.vert[1] >= 0 && model.flex_interp[idx(con.flex[1])] == 0);

        if side0_single && side1_single {
            let mut vel = [[0.0 as Real; 6]; 2];
            for s in 0..2 {
                let bid = if let Ok(g) = usize::try_from(con.geom[s]) {
                    idx(model.geom_bodyid[g])
                } else {
                    let f = idx(con.flex[s]);
                    idx(model.flex_vertbodyid[idx(model.flex_vertadr[f] + con.vert[s])])
                };
                vel[s] = transform_spatial(
                    &slice6(&data.cvel, 6 * bid),
                    false,
                    &con.pos,
                    &slice3(&data.subtree_com, 3 * idx(model.body_rootid[bid])),
                    None,
                );
            }
            angvel = sub3(
                &[vel[1][0], vel[1][1], vel[1][2]],
                &[vel[0][0], vel[0][1], vel[0][2]],
            );
            linvel = sub3(
                &[vel[1][3], vel[1][4], vel[1][5]],
                &[vel[0][3], vel[0][4], vel[0][5]],
            );
        } else if model.nv > 0 {
            let nv = mjsize_usize(model.nv);
            let issparse = is_sparse(model);
            let need_ang = off_angvel.is_some();
            reuse_zero(&mut sc.jacdifp, 3 * nv);
            if need_ang {
                reuse_zero(&mut sc.jacdifr, 3 * nv);
            } else {
                sc.jacdifr.clear();
            }
            if issparse {
                reuse_zero(&mut sc.chain, nv);
            } else {
                sc.chain.clear();
            }
            let nv_chain = contact_jacobian_vel(model, data, con, need_ang, sc);
            if nv_chain > 0 {
                if issparse {
                    for j in 0..nv_chain {
                        let qv = data.qvel[idx(sc.chain[j])];
                        for k in 0..3 {
                            linvel[k] += sc.jacdifp[k * nv_chain + j] * qv;
                            if need_ang {
                                angvel[k] += sc.jacdifr[k * nv_chain + j] * qv;
                            }
                        }
                    }
                } else {
                    mul_mat_vec(&mut linvel, &sc.jacdifp, &data.qvel[..nv], 3, nv);
                    if need_ang {
                        mul_mat_vec(&mut angvel, &sc.jacdifr, &data.qvel[..nv], 3, nv);
                    }
                }
            }
        }

        if let Some(off) = off_linvel {
            let mut lv = mul_mat_vec3(&con.frame, &linvel);
            if flg_flip {
                lv[2] *= -1.0;
            }
            slot[off..off + 3].copy_from_slice(&lv);
        }
        if let Some(off) = off_angvel {
            let mut av = mul_mat_vec3(&con.frame, &angvel);
            if flg_flip {
                av[2] *= -1.0;
            }
            slot[off..off + 3].copy_from_slice(&av);
        }
    }
}

/// Compute net global-frame force and torque about `point` across `n` contact wrenches (`totalWrench`).
fn total_wrench(
    point: &[Real; 3],
    n: usize,
    wrench: &[Real],
    pos: &[Real],
    frame: &[Real],
) -> ([Real; 3], [Real; 3]) {
    let mut force = [0.0 as Real; 3];
    let mut torque = [0.0 as Real; 3];

    for j in 0..n {
        let frame_j = slice9(frame, 9 * j);
        let force_j = mul_mat_t_vec3(&frame_j, &slice3(wrench, 6 * j));
        let torque_j = mul_mat_t_vec3(&frame_j, &slice3(wrench, 6 * j + 3));

        add_to3(&mut force, &force_j);
        add_to3(&mut torque, &torque_j);

        let diff = sub3(&slice3(pos, 3 * j), point);
        let induced_torque = cross(&diff, &force_j);
        add_to3(&mut torque, &induced_torque);
    }

    (force, torque)
}

/// Evaluate a `SensorType::Contact` sensor across all active contacts (`computeContactSensor`).
fn compute_contact_sensor(
    model: &MjModel,
    data: &MjData,
    i: usize,
    sensordata: &mut [Real],
    sc: &mut SensorScratch,
) {
    const REDUCE_MINDIST: i32 = 1;
    const REDUCE_MAXFORCE: i32 = 2;
    const REDUCE_NETFORCE: i32 = 3;

    let objtype = model.sensor_objtype[i];
    let objid = model.sensor_objid[i];
    let dataspec = model.sensor_intprm[i * MJ_NSENS];
    let size = condata_size(dataspec);
    let dim = idx(model.sensor_dim[i]);
    let reftype = model.sensor_reftype[i];
    let refid = model.sensor_refid[i];
    let reduce = model.sensor_intprm[i * MJ_NSENS + 1];

    zero(&mut sensordata[..dim]);
    if size == 0 {
        return;
    }
    let num = dim / size;

    let mut offsets: [Option<usize>; MJ_NCONDATA] = [None; MJ_NCONDATA];
    let mut cur_off = 0_usize;
    for j in 0..MJ_NCONDATA {
        if (dataspec & (1 << j)) != 0 {
            offsets[j] = Some(cur_off);
            cur_off += MJ_CONDATA_SIZE[j];
        }
    }

    let ncon = idx(data.ncon);
    reuse_cap(&mut sc.matches, ncon);
    for j in 0..ncon {
        let match_j = match_contact(model, data, j, objtype, objid, reftype, refid);
        if match_j == 0 {
            continue;
        }
        let criterion = if reduce == REDUCE_MINDIST {
            data.contact[j].dist
        } else if reduce == REDUCE_MAXFORCE {
            let forcetorque = contact_force(model, data, j);
            let f3 = [forcetorque[0], forcetorque[1], forcetorque[2]];
            -dot3(&f3, &f3)
        } else {
            0.0
        };
        sc.matches.push(ContactInfo {
            criterion,
            id: j,
            flip: match_j < 0,
        });
    }

    let nmatch = sc.matches.len();
    let nslot = num.min(nmatch);

    if reduce == REDUCE_MINDIST || reduce == REDUCE_MAXFORCE {
        reuse_fill(&mut sc.heap, nslot, ContactInfo::default());
        mj_partial_sort(&mut sc.matches, &mut sc.heap, nslot, contact_info_cmp);
    } else if reduce == REDUCE_NETFORCE {
        if nmatch == 0 {
            return;
        }

        reuse_zero(&mut sc.wrench, nmatch * 6);
        reuse_zero(&mut sc.pos, nmatch * 3);
        reuse_zero(&mut sc.frame, nmatch * 9);

        for (j, info) in sc.matches.iter().enumerate() {
            let conid = info.id;
            let mut ft = contact_force(model, data, conid);
            if info.flip {
                scl_in_place(&mut ft, -1.0);
            }
            sc.wrench[6 * j..6 * j + 6].copy_from_slice(&ft);
            sc.pos[3 * j..3 * j + 3].copy_from_slice(&data.contact[conid].pos);
            sc.frame[9 * j..9 * j + 9].copy_from_slice(&data.contact[conid].frame);
        }

        let mut point = [0.0 as Real; 3];
        let mut total_force: Real = 0.0;
        for j in 0..nmatch {
            let weight = norm3(&slice3(&sc.wrench, 6 * j));
            add_to_scl3(&mut point, &slice3(&sc.pos, 3 * j), weight);
            total_force += weight;
        }
        point = scl3(&point, 1.0 / mju_max(total_force, MJ_MINVAL));

        let (force, torque) = total_wrench(&point, nmatch, &sc.wrench, &sc.pos, &sc.frame);

        let slot0 = &mut sensordata[..size];
        if let Some(off) = offsets[ConDataField::Found as usize] {
            slot0[off] = usize_to_real(nmatch);
        }
        if let Some(off) = offsets[ConDataField::Force as usize] {
            slot0[off..off + 3].copy_from_slice(&force);
        }
        if let Some(off) = offsets[ConDataField::Torque as usize] {
            slot0[off..off + 3].copy_from_slice(&torque);
        }
        if let Some(off) = offsets[ConDataField::Dist as usize] {
            slot0[off] = 0.0;
        }
        if let Some(off) = offsets[ConDataField::Pos as usize] {
            slot0[off..off + 3].copy_from_slice(&point);
        }
        if let Some(off) = offsets[ConDataField::Normal as usize] {
            slot0[off] = 1.0;
        }
        if let Some(off) = offsets[ConDataField::Tangent as usize] {
            slot0[off + 1] = 1.0;
        }
        return;
    }

    for j in 0..nslot {
        let info = sc.matches[j];
        let slot = &mut sensordata[j * size..(j + 1) * size];
        copy_sensor_data(
            model,
            data,
            slot,
            &offsets,
            info.id,
            info.flip,
            nmatch,
            &mut sc.con_jac,
        );
    }
}

/// Write one ray's enabled `mjNRAYDATA` fields into `out` and return the number of `Real`s written
/// (`fillRaydata`).
fn fill_raydata(
    out: &mut [Real],
    dataspec: i32,
    dist: Real,
    origin: &[Real; 3],
    direction: &[Real; 3],
    normal: &[Real; 3],
    cam_pose: Option<(&[Real; 3], &[Real; 3])>,
) -> usize {
    let hit = dist >= 0.0;
    let mut off = 0_usize;

    if (dataspec & (1 << (RayDataField::Dist as i32))) != 0 {
        out[off] = dist;
        off += 1;
    }
    if (dataspec & (1 << (RayDataField::Dir as i32))) != 0 {
        if hit {
            out[off..off + 3].copy_from_slice(direction);
        } else {
            zero3((&mut out[off..off + 3]).try_into().expect("3-slice"));
        }
        off += 3;
    }
    if (dataspec & (1 << (RayDataField::Origin as i32))) != 0 {
        out[off..off + 3].copy_from_slice(origin);
        off += 3;
    }

    let want_point = (dataspec & (1 << (RayDataField::Point as i32))) != 0;
    let want_depth = (dataspec & (1 << (RayDataField::Depth as i32))) != 0;
    let point = if (want_point || want_depth) && hit {
        add_scl3(origin, direction, dist)
    } else {
        [0.0; 3]
    };

    if want_point {
        out[off..off + 3].copy_from_slice(&point);
        off += 3;
    }
    if (dataspec & (1 << (RayDataField::Normal as i32))) != 0 {
        if hit {
            out[off..off + 3].copy_from_slice(normal);
        } else {
            zero3((&mut out[off..off + 3]).try_into().expect("3-slice"));
        }
        off += 3;
    }
    if want_depth {
        out[off] = if hit {
            if let Some((cam_xpos, cam_z)) = cam_pose {
                let delta = sub3(&point, cam_xpos);
                -dot3(&delta, cam_z)
            } else {
                dist
            }
        } else {
            -1.0
        };
        off += 1;
    }

    off
}

// ------------------------------ Stage-specific sensor evaluation ------------------------------

fn compute_sensor_pos(
    model: &MjModel,
    data: &mut MjData,
    i: usize,
    sensordata: &mut [Real],
    sc: &mut SensorScratch,
) {
    let Ok(stype) = SensorType::try_from(model.sensor_type[i]) else {
        panic!(
            "invalid sensor type {} in POS stage, sensor {i}",
            model.sensor_type[i]
        );
    };
    let objtype = model.sensor_objtype[i];
    let objid_raw = model.sensor_objid[i];
    let refid_raw = model.sensor_refid[i];
    let reftype = model.sensor_reftype[i];

    match stype {
        SensorType::Magnetometer => {
            let objid = idx(objid_raw);
            let xmat = slice9(&data.site_xmat, 9 * objid);
            mul_mat_t_vec(&mut sensordata[..3], &xmat, &model.opt.magnetic, 3, 3);
        }

        SensorType::CamProjection => {
            let objid = idx(objid_raw);
            let refid = idx(refid_raw);
            let target_xpos = slice3(&data.site_xpos, 3 * objid);
            let cam_xpos = slice3(&data.cam_xpos, 3 * refid);
            let cam_xmat = slice9(&data.cam_xmat, 9 * refid);
            let cam_res = [
                model.cam_resolution[2 * refid],
                model.cam_resolution[2 * refid + 1],
            ];
            cam_project(
                sensordata,
                &target_xpos,
                &cam_xpos,
                &cam_xmat,
                &cam_res,
                model.cam_fovy[refid],
                &model.cam_intrinsic[4 * refid..4 * refid + 4],
                &model.cam_sensorsize[2 * refid..2 * refid + 2],
            );
        }

        SensorType::Rangefinder => {
            let objid = idx(objid_raw);
            let dataspec = model.sensor_intprm[i * MJ_NSENS];
            let want_normal = (dataspec & (1 << (RayDataField::Normal as i32))) != 0;

            if objtype == (ObjType::Site as i32) {
                let rvec = [
                    data.site_xmat[9 * objid + 2],
                    data.site_xmat[9 * objid + 5],
                    data.site_xmat[9 * objid + 8],
                ];
                let origin = slice3(&data.site_xpos, 3 * objid);
                let mut geomid = -1_i32;
                let mut normal = [0.0 as Real; 3];
                let dist = ray(
                    model,
                    data,
                    &origin,
                    &rvec,
                    None,
                    true,
                    model.site_bodyid[objid],
                    &mut geomid,
                    if want_normal { Some(&mut normal) } else { None },
                );
                let _ = fill_raydata(sensordata, dataspec, dist, &origin, &rvec, &normal, None);
            } else {
                let width_i32 = model.cam_resolution[2 * objid];
                let height_i32 = model.cam_resolution[2 * objid + 1];
                let width = idx(width_i32);
                let height = idx(height_i32);
                let bodyexclude = model.cam_bodyid[objid];
                let cam_xpos = slice3(&data.cam_xpos, 3 * objid);
                let cam_xmat = slice9(&data.cam_xmat, 9 * objid);
                let projection = model.cam_projection[objid];
                let cam_z = [cam_xmat[2], cam_xmat[5], cam_xmat[8]];

                let intr = cam_intrinsics(model, objid).expect("valid camera id in rangefinder");

                if projection == (ProjectionType::Perspective as i32) {
                    let npixel = width * height;
                    reuse_zero(&mut sc.ray_vec, 3 * npixel);
                    reuse_fill(&mut sc.ray_geomid, npixel, -1_i32);
                    reuse_zero(&mut sc.ray_dist, npixel);
                    if want_normal {
                        reuse_zero(&mut sc.ray_normals, 3 * npixel);
                    } else {
                        sc.ray_normals.clear();
                    }

                    for row in 0..height_i32 {
                        for col in 0..width_i32 {
                            let pidx = idx(row) * width + idx(col);
                            let (_, dir) = cam_pixel_ray(
                                &cam_xpos,
                                &cam_xmat,
                                col,
                                row,
                                intr.fx,
                                intr.fy,
                                intr.cx,
                                intr.cy,
                                projection,
                                intr.extent,
                            );
                            sc.ray_vec[3 * pidx..3 * pidx + 3].copy_from_slice(&dir);
                        }
                    }

                    multi_ray(
                        model,
                        data,
                        &cam_xpos,
                        &sc.ray_vec,
                        None,
                        true,
                        bodyexclude,
                        &mut sc.ray_geomid,
                        &mut sc.ray_dist,
                        if want_normal {
                            Some(&mut sc.ray_normals)
                        } else {
                            None
                        },
                        npixel,
                        MJ_MAXVAL,
                    );

                    let mut out_off = 0_usize;
                    for row in 0..height {
                        for col in 0..width {
                            let pidx = row * width + col;
                            let normal_p = if want_normal {
                                slice3(&sc.ray_normals, 3 * pidx)
                            } else {
                                [0.0; 3]
                            };
                            let dir_p = slice3(&sc.ray_vec, 3 * pidx);
                            out_off += fill_raydata(
                                &mut sensordata[out_off..],
                                dataspec,
                                sc.ray_dist[pidx],
                                &cam_xpos,
                                &dir_p,
                                &normal_p,
                                Some((&cam_xpos, &cam_z)),
                            );
                        }
                    }
                } else {
                    let mut out_off = 0_usize;
                    for row in 0..height_i32 {
                        for col in 0..width_i32 {
                            let (origin, direction) = cam_pixel_ray(
                                &cam_xpos,
                                &cam_xmat,
                                col,
                                row,
                                intr.fx,
                                intr.fy,
                                intr.cx,
                                intr.cy,
                                projection,
                                intr.extent,
                            );
                            let mut geomid = -1_i32;
                            let mut normal = [0.0 as Real; 3];
                            let dist = ray(
                                model,
                                data,
                                &origin,
                                &direction,
                                None,
                                true,
                                bodyexclude,
                                &mut geomid,
                                if want_normal { Some(&mut normal) } else { None },
                            );
                            out_off += fill_raydata(
                                &mut sensordata[out_off..],
                                dataspec,
                                dist,
                                &origin,
                                &direction,
                                &normal,
                                Some((&cam_xpos, &cam_z)),
                            );
                        }
                    }
                }
            }
        }

        SensorType::JointPos => {
            let objid = idx(objid_raw);
            sensordata[0] = data.qpos[idx(model.jnt_qposadr[objid])];
        }

        SensorType::TendonPos => {
            let objid = idx(objid_raw);
            sensordata[0] = data.ten_length[objid];
        }

        SensorType::ActuatorPos => {
            let objid = idx(objid_raw);
            let outadr = idx(model.actuator_outadr[objid]);
            let dim = idx(model.sensor_dim[i]);
            sensordata[..dim].copy_from_slice(&data.actuator_length[outadr..outadr + dim]);
        }

        SensorType::BallQuat => {
            let objid = idx(objid_raw);
            let mut quat = slice4(&data.qpos, idx(model.jnt_qposadr[objid]));
            let _ = normalize4(&mut quat);
            sensordata[..4].copy_from_slice(&quat);
        }

        SensorType::JointLimitPos | SensorType::TendonLimitPos => {
            let ctype = if stype == SensorType::JointLimitPos {
                ConstraintType::LimitJoint
            } else {
                ConstraintType::LimitTendon
            };
            sensordata[0] = find_limit_constraint(data, ctype, objid_raw)
                .map_or(0.0, |j| data.efc_pos[j] - data.efc_margin[j]);
        }

        SensorType::FramePos
        | SensorType::FrameXAxis
        | SensorType::FrameYAxis
        | SensorType::FrameZAxis => {
            let objid = idx(objid_raw);
            let (xpos, xmat) = get_xpos_xmat(data, objtype, objid, i);
            let axis_offset = match stype {
                SensorType::FrameXAxis => Some(0_usize),
                SensorType::FrameYAxis => Some(1_usize),
                SensorType::FrameZAxis => Some(2_usize),
                _ => None,
            };

            if refid_raw == -1 {
                if let Some(offset) = axis_offset {
                    sensordata[0] = xmat[offset];
                    sensordata[1] = xmat[offset + 3];
                    sensordata[2] = xmat[offset + 6];
                } else {
                    sensordata[..3].copy_from_slice(&xpos);
                }
            } else {
                let refid = idx(refid_raw);
                let (xpos_ref, xmat_ref) = get_xpos_xmat(data, reftype, refid, i);
                if let Some(offset) = axis_offset {
                    let axis = [xmat[offset], xmat[offset + 3], xmat[offset + 6]];
                    let rel_axis = mul_mat_t_vec3(&xmat_ref, &axis);
                    sensordata[..3].copy_from_slice(&rel_axis);
                } else {
                    let rvec = sub3(&xpos, &xpos_ref);
                    let rel_pos = mul_mat_t_vec3(&xmat_ref, &rvec);
                    sensordata[..3].copy_from_slice(&rel_pos);
                }
            }
        }

        SensorType::FrameQuat => {
            let objid = idx(objid_raw);
            let objquat = get_xquat(model, data, objtype, objid, i);
            if refid_raw == -1 {
                sensordata[..4].copy_from_slice(&objquat);
            } else {
                let refid = idx(refid_raw);
                let refquat = get_xquat(model, data, reftype, refid, i);
                let negref = neg_quat(&refquat);
                let rel = mul_quat(&negref, &objquat);
                sensordata[..4].copy_from_slice(&rel);
            }
        }

        SensorType::SubtreeCom => {
            let objid = idx(objid_raw);
            sensordata[..3].copy_from_slice(&slice3(&data.subtree_com, 3 * objid));
        }

        SensorType::InsideSite => {
            let objid = idx(objid_raw);
            let refid = idx(refid_raw);

            if model.sensor_intprm[i * MJ_NSENS] != 0 {
                let mut obj2 = init_ccd_obj_site(model, Some(data), refid, 0.0);
                let niter = usize::try_from(model.opt.ccd_iterations.max(0)).unwrap_or(0);
                let tol = model.opt.ccd_tolerance;
                let step = f64_to_real(0.5);

                match ObjType::try_from(objtype) {
                    Ok(ObjType::Geom) => {
                        let mut obj1 = init_ccd_obj(model, Some(data), objid_raw, 0.0);
                        sensordata[0] = hausdorff(&mut obj1, &mut obj2, niter, step, tol);
                    }
                    Ok(ObjType::Site) => {
                        let mut obj1 = init_ccd_obj_site(model, Some(data), objid, 0.0);
                        sensordata[0] = hausdorff(&mut obj1, &mut obj2, niter, step, tol);
                    }
                    Ok(ObjType::Body) => {
                        let n1 = idx(model.body_geomnum[objid]);
                        let id1 = idx(model.body_geomadr[objid]);
                        let mut max_dist = -MJ_MAXVAL;
                        for g in id1..(id1 + n1) {
                            let mut obj1 = init_ccd_obj(model, Some(data), to_i32(g), 0.0);
                            max_dist = mju_max(
                                max_dist,
                                hausdorff(&mut obj1, &mut obj2, niter, step, tol),
                            );
                        }
                        sensordata[0] = max_dist;
                    }
                    Ok(ObjType::XBody) => {
                        let ngeom = mjsize_usize(model.ngeom);
                        let mut max_dist = -MJ_MAXVAL;
                        for g in 0..ngeom {
                            if is_body_in_subtree(model, idx(model.geom_bodyid[g]), objid) {
                                let mut obj1 = init_ccd_obj(model, Some(data), to_i32(g), 0.0);
                                max_dist = mju_max(
                                    max_dist,
                                    hausdorff(&mut obj1, &mut obj2, niter, step, tol),
                                );
                            }
                        }
                        sensordata[0] = max_dist;
                    }
                    _ => {}
                }
            } else {
                let (mut xpos, _) = get_xpos_xmat(data, objtype, objid, i);
                if objtype == (ObjType::Body as i32)
                    && objid > 0
                    && model.body_mass[objid] < MJ_MINVAL
                    && model.body_subtreemass[objid] >= MJ_MINVAL
                {
                    xpos = slice3(&data.subtree_com, 3 * objid);
                }
                sensordata[0] = if inside_site(model, data, refid, &xpos) {
                    1.0
                } else {
                    0.0
                };
            }
        }

        SensorType::GeomDist | SensorType::GeomNormal | SensorType::GeomFromTo => {
            let objid = idx(objid_raw);
            let refid = idx(refid_raw);
            let cutoff = model.sensor_cutoff[i];

            let mut dist = cutoff;
            let mut fromto = [0.0 as Real; 6];

            let (t1, id1, n1) = resolve_dist_target(model, objtype, objid);
            let (t2, id2, n2) = resolve_dist_target(model, reftype, refid);

            for idx1 in id1..(id1 + n1) {
                for idx2 in id2..(id2 + n2) {
                    let mut fromto_new = [0.0 as Real; 6];
                    let dist_new =
                        object_distance(model, data, t1, idx1, t2, idx2, cutoff, &mut fromto_new);
                    if dist_new < dist {
                        dist = dist_new;
                        fromto = fromto_new;
                    }
                }
            }

            if stype == SensorType::GeomDist {
                sensordata[0] = dist;
            } else if stype == SensorType::GeomNormal {
                let mut normal = [
                    fromto[3] - fromto[0],
                    fromto[4] - fromto[1],
                    fromto[5] - fromto[2],
                ];
                if normal[0] != 0.0 || normal[1] != 0.0 || normal[2] != 0.0 {
                    let _ = normalize3(&mut normal);
                }
                sensordata[..3].copy_from_slice(&normal);
            } else {
                sensordata[..6].copy_from_slice(&fromto);
            }
        }

        SensorType::EPotential => {
            if !data.flg_energypos {
                energy_pos(model, data);
            }
            sensordata[0] = data.energy[0];
        }

        SensorType::EKinetic => {
            if !data.flg_energyvel {
                energy_vel(model, data);
            }
            sensordata[0] = data.energy[1];
        }

        SensorType::Clock => {
            sensordata[0] = data.time;
        }

        SensorType::Contact => {
            compute_contact_sensor(model, data, i, sensordata, sc);
        }

        _ => panic!("invalid sensor type {stype:?} in POS stage, sensor {i}"),
    }
}

fn compute_sensor_vel(
    model: &MjModel,
    data: &mut MjData,
    i: usize,
    sensordata: &mut [Real],
    sc: &mut SensorScratch,
) {
    let Ok(stype) = SensorType::try_from(model.sensor_type[i]) else {
        panic!(
            "invalid type {} in VEL stage, sensor {i}",
            model.sensor_type[i]
        );
    };
    let objtype = model.sensor_objtype[i];
    let objid_raw = model.sensor_objid[i];
    let refid_raw = model.sensor_refid[i];
    let reftype = model.sensor_reftype[i];

    if !data.flg_subtreevel
        && matches!(stype, SensorType::SubtreeLinVel | SensorType::SubtreeAngMom)
    {
        subtree_vel(model, data);
    }

    match stype {
        SensorType::Velocimeter | SensorType::Gyro => {
            let objid = idx(objid_raw);
            let xvel = object_velocity(model, data, ObjType::Site, objid, true).unwrap_or([0.0; 6]);
            if stype == SensorType::Velocimeter {
                sensordata[..3].copy_from_slice(&xvel[3..6]);
            } else {
                sensordata[..3].copy_from_slice(&xvel[0..3]);
            }
        }

        SensorType::JointVel => {
            let objid = idx(objid_raw);
            sensordata[0] = data.qvel[idx(model.jnt_dofadr[objid])];
        }

        SensorType::TendonVel => {
            let objid = idx(objid_raw);
            sensordata[0] = data.ten_velocity[objid];
        }

        SensorType::ActuatorVel => {
            let objid = idx(objid_raw);
            let outadr = idx(model.actuator_outadr[objid]);
            let dim = idx(model.sensor_dim[i]);
            sensordata[..dim].copy_from_slice(&data.actuator_velocity[outadr..outadr + dim]);
        }

        SensorType::BallAngVel => {
            let objid = idx(objid_raw);
            let dadr = idx(model.jnt_dofadr[objid]);
            sensordata[..3].copy_from_slice(&data.qvel[dadr..dadr + 3]);
        }

        SensorType::JointLimitVel | SensorType::TendonLimitVel => {
            let ctype = if stype == SensorType::JointLimitVel {
                ConstraintType::LimitJoint
            } else {
                ConstraintType::LimitTendon
            };
            sensordata[0] =
                find_limit_constraint(data, ctype, objid_raw).map_or(0.0, |j| data.efc_vel[j]);
        }

        SensorType::FrameLinVel | SensorType::FrameAngVel => {
            let objid = idx(objid_raw);
            let Ok(obj_t) = ObjType::try_from(objtype) else {
                panic!("invalid object type {objtype} in sensor {i}");
            };
            let mut xvel = object_velocity(model, data, obj_t, objid, false).unwrap_or([0.0; 6]);

            if refid_raw > -1 {
                let refid = idx(refid_raw);
                let Ok(ref_t) = ObjType::try_from(reftype) else {
                    panic!("invalid reference type {reftype} in sensor {i}");
                };
                let (xpos, _) = get_xpos_xmat(data, objtype, objid, i);
                let (xpos_ref, xmat_ref) = get_xpos_xmat(data, reftype, refid, i);
                let xvel_ref =
                    object_velocity(model, data, ref_t, refid, false).unwrap_or([0.0; 6]);

                let mut rel_vel = [0.0 as Real; 6];
                sub(&mut rel_vel, &xvel, &xvel_ref);

                let rvec = sub3(&xpos, &xpos_ref);
                let rot_corr = cross(&rvec, &[xvel_ref[0], xvel_ref[1], xvel_ref[2]]);
                rel_vel[3] += rot_corr[0];
                rel_vel[4] += rot_corr[1];
                rel_vel[5] += rot_corr[2];

                let ang_local = mul_mat_t_vec3(&xmat_ref, &[rel_vel[0], rel_vel[1], rel_vel[2]]);
                let lin_local = mul_mat_t_vec3(&xmat_ref, &[rel_vel[3], rel_vel[4], rel_vel[5]]);
                xvel[0..3].copy_from_slice(&ang_local);
                xvel[3..6].copy_from_slice(&lin_local);
            }

            if stype == SensorType::FrameLinVel {
                sensordata[..3].copy_from_slice(&xvel[3..6]);
            } else {
                sensordata[..3].copy_from_slice(&xvel[0..3]);
            }
        }

        SensorType::SubtreeLinVel => {
            let objid = idx(objid_raw);
            sensordata[..3].copy_from_slice(&slice3(&data.subtree_linvel, 3 * objid));
        }

        SensorType::SubtreeAngMom => {
            let objid = idx(objid_raw);
            sensordata[..3].copy_from_slice(&slice3(&data.subtree_angmom, 3 * objid));
        }

        SensorType::Contact => {
            compute_contact_sensor(model, data, i, sensordata, sc);
        }

        SensorType::Tactile => {
            let mesh_id = idx(objid_raw);
            let geom_id = idx(refid_raw);
            let parent_body = idx(model.geom_bodyid[geom_id]);
            let parent_weld = idx(model.body_weldid[parent_body]);
            let dim = idx(model.sensor_dim[i]);

            zero(&mut sensordata[..dim]);

            let ngeom = mjsize_usize(model.ngeom);
            let ncon_data = idx(data.ncon);
            reuse_fill(&mut sc.seen_geom, ngeom, false);
            reuse_cap(&mut sc.contact_geom_ids, (2 * ncon_data).min(ngeom));

            for k in 0..ncon_data {
                let con = &data.contact[k];
                let g1 = con.geom[0];
                let g2 = con.geom[1];
                let body1 = idx(model.body_weldid[idx(contact_body_id(model, con, 0))]);
                let body2 = idx(model.body_weldid[idx(contact_body_id(model, con, 1))]);

                if body1 == parent_weld
                    && let Ok(g2u) = usize::try_from(g2)
                    && g2u < ngeom
                    && g2u != geom_id
                    && !sc.seen_geom[g2u]
                {
                    sc.seen_geom[g2u] = true;
                    sc.contact_geom_ids.push(g2u);
                }
                if body2 == parent_weld
                    && let Ok(g1u) = usize::try_from(g1)
                    && g1u < ngeom
                    && g1u != geom_id
                    && !sc.seen_geom[g1u]
                {
                    sc.seen_geom[g1u] = true;
                    sc.contact_geom_ids.push(g1u);
                }
            }

            if !sc.contact_geom_ids.is_empty() {
                tactile_taxel_batch(
                    model,
                    data,
                    mesh_id,
                    geom_id,
                    parent_weld,
                    &sc.contact_geom_ids,
                    &mut sensordata[..dim],
                );
            }
        }

        _ => panic!("invalid type {stype:?} in VEL stage, sensor {i}"),
    }
}

fn compute_sensor_acc(
    model: &MjModel,
    data: &mut MjData,
    i: usize,
    sensordata: &mut [Real],
    sc: &mut SensorScratch,
) {
    let nactuator = mjsize_usize(model.nactuator);
    let Ok(stype) = SensorType::try_from(model.sensor_type[i]) else {
        panic!(
            "invalid type {} in ACC stage, sensor {i}",
            model.sensor_type[i]
        );
    };
    let objtype = model.sensor_objtype[i];
    let objid_raw = model.sensor_objid[i];

    if !data.flg_rnepost
        && matches!(
            stype,
            SensorType::Accelerometer
                | SensorType::Force
                | SensorType::Torque
                | SensorType::FrameLinAcc
                | SensorType::FrameAngAcc
        )
    {
        rne_post_constraint(model, data);
    }

    match stype {
        SensorType::Touch => {
            let objid = idx(objid_raw);
            let bodyid = model.site_bodyid[objid];
            sensordata[0] = 0.0;

            let ncon = idx(data.ncon);
            for j in 0..ncon {
                let con = &data.contact[j];
                let conbody0 = contact_body_id(model, con, 0);
                let conbody1 = contact_body_id(model, con, 1);

                if con.efc_address >= 0 && (bodyid == conbody0 || bodyid == conbody1) {
                    let conforce = contact_force(model, data, j);
                    if conforce[0] <= 0.0 {
                        continue;
                    }

                    let mut conray = scl3(&slice3(&con.frame, 0), conforce[0]);
                    let _ = normalize3(&mut conray);
                    if bodyid == conbody1 {
                        conray = scl3(&conray, -1.0);
                    }

                    let hit = if model.site_type[objid] == (GeomType::Mesh as i32) {
                        ray_site_mesh(model, data, objid, &con.pos, &conray, None)
                    } else {
                        ray_geom(
                            &slice3(&data.site_xpos, 3 * objid),
                            &slice9(&data.site_xmat, 9 * objid),
                            &slice3(&model.site_size, 3 * objid),
                            &con.pos,
                            &conray,
                            model.site_type[objid],
                            None,
                        )
                    };
                    if hit >= 0.0 {
                        sensordata[0] += conforce[0];
                    }
                }
            }
        }

        SensorType::Contact => {
            compute_contact_sensor(model, data, i, sensordata, sc);
        }

        SensorType::Accelerometer => {
            let objid = idx(objid_raw);
            let tmp =
                object_acceleration(model, data, ObjType::Site, objid, true).unwrap_or([0.0; 6]);
            sensordata[..3].copy_from_slice(&tmp[3..6]);
        }

        SensorType::Force | SensorType::Torque => {
            let objid = idx(objid_raw);
            let bodyid = idx(model.site_bodyid[objid]);
            let rootid = idx(model.body_rootid[bodyid]);
            let site_xmat = slice9(&data.site_xmat, 9 * objid);
            let tmp = transform_spatial(
                &slice6(&data.cfrc_int, 6 * bodyid),
                true,
                &slice3(&data.site_xpos, 3 * objid),
                &slice3(&data.subtree_com, 3 * rootid),
                Some(&site_xmat),
            );
            if stype == SensorType::Force {
                sensordata[..3].copy_from_slice(&tmp[3..6]);
            } else {
                sensordata[..3].copy_from_slice(&tmp[0..3]);
            }
        }

        SensorType::ActuatorFrc => {
            let objid = idx(objid_raw);
            let outadr = idx(model.actuator_outadr[objid]);
            let dim = idx(model.sensor_dim[i]);
            sensordata[..dim].copy_from_slice(&data.actuator_force[outadr..outadr + dim]);
        }

        SensorType::JointActFrc => {
            let objid = idx(objid_raw);
            sensordata[0] = data.qfrc_actuator[idx(model.jnt_dofadr[objid])];
        }

        SensorType::TendonActFrc => {
            let mut frc: Real = 0.0;
            for j in 0..nactuator {
                if model.actuator_trntype[j] == (TrnType::Tendon as i32)
                    && model.actuator_trnid[2 * j] == objid_raw
                {
                    frc += data.actuator_force[idx(model.actuator_outadr[j])];
                }
            }
            sensordata[0] = frc;
        }

        SensorType::JointLimitFrc | SensorType::TendonLimitFrc => {
            let ctype = if stype == SensorType::JointLimitFrc {
                ConstraintType::LimitJoint
            } else {
                ConstraintType::LimitTendon
            };
            sensordata[0] =
                find_limit_constraint(data, ctype, objid_raw).map_or(0.0, |j| data.efc_force[j]);
        }

        SensorType::FrameLinAcc | SensorType::FrameAngAcc => {
            let objid = idx(objid_raw);
            let Ok(obj_t) = ObjType::try_from(objtype) else {
                panic!("invalid object type {objtype} in sensor {i}");
            };
            let tmp = object_acceleration(model, data, obj_t, objid, false).unwrap_or([0.0; 6]);
            if stype == SensorType::FrameLinAcc {
                sensordata[..3].copy_from_slice(&tmp[3..6]);
            } else {
                sensordata[..3].copy_from_slice(&tmp[0..3]);
            }
        }

        _ => panic!("invalid type {stype:?} in ACC stage, sensor {i}"),
    }
}

// ------------------------------ Public sensor API ------------------------------

fn compute_sensor_with_scratch(
    model: &MjModel,
    data: &mut MjData,
    i: usize,
    sensordata: &mut [Real],
    sc: &mut SensorScratch,
) {
    match Stage::try_from(model.sensor_needstage[i]) {
        Ok(Stage::Pos) => compute_sensor_pos(model, data, i, sensordata, sc),
        Ok(Stage::Vel) => compute_sensor_vel(model, data, i, sensordata, sc),
        Ok(Stage::Acc) => compute_sensor_acc(model, data, i, sensordata, sc),
        _ => panic!(
            "invalid sensor stage {} for sensor {i}",
            model.sensor_needstage[i]
        ),
    }

    apply_cutoff(model, i, sensordata);
}

/// Compute the value for single sensor `i`, write it into `sensordata`, and apply cutoff clamping
/// (`mj_computeSensor`).
///
/// # Panics
/// Panics if `model.sensor_needstage[i]` or `model.sensor_type[i]` is invalid for its stage.
pub fn compute_sensor(model: &MjModel, data: &mut MjData, i: usize, sensordata: &mut [Real]) {
    with_slot::<SensorScratch, _>(data, SLOT_MISC, |data, sc| {
        compute_sensor_with_scratch(model, data, i, sensordata, sc);
    });
}

fn compute_or_read_sensor(
    model: &MjModel,
    data: &mut MjData,
    i: usize,
    sensordata: &mut [Real],
    sc: &mut SensorScratch,
) {
    let nsample = model.sensor_history[2 * i];
    if nsample <= 0 {
        compute_sensor_with_scratch(model, data, i, sensordata, sc);
        return;
    }

    let interval = model.sensor_interval[2 * i];
    let hist_adr = idx(model.sensor_historyadr[i]);
    let before_next_sample = interval > 0.0
        && (data.history[hist_adr] + interval > data.time
            || !(data.history[hist_adr] + interval).is_finite()
            || !data.time.is_finite());

    if model.sensor_delay[i] > 0.0 || before_next_sample {
        let interp = model.sensor_history[2 * i + 1];
        let dim = idx(model.sensor_dim[i]);
        reuse_zero(&mut sc.read_buf, dim);
        if let Ok(vals) = read_sensor(model, data, i, data.time, &mut sc.read_buf, interp) {
            sensordata[..dim].copy_from_slice(vals);
        }
        return;
    }

    compute_sensor_with_scratch(model, data, i, sensordata, sc);
}

#[inline]
fn prepare_sensor_stage(model: &MjModel, data: &mut MjData, stage: Stage) {
    if stage == Stage::Vel && !data.flg_subtreevel {
        subtree_vel(model, data);
    } else if stage == Stage::Acc && !data.flg_rnepost {
        rne_post_constraint(model, data);
    }
}

fn compute_user_sensors(model: &MjModel, data: &mut MjData, stage: Stage) {
    if let Some(ref cb) = model.callbacks.sensor {
        let mut sdata_buf = core::mem::take(&mut data.sensordata);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cb(model, data, stage, &mut sdata_buf);
        }));
        data.sensordata = sdata_buf;
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
    }

    let nsensor = mjsize_usize(model.nsensor);
    let stage_raw = stage as i32;
    for i in 0..nsensor {
        if model.sensor_type[i] == (SensorType::User as i32)
            && model.sensor_needstage[i] == stage_raw
        {
            let adr = idx(model.sensor_adr[i]);
            let dim = idx(model.sensor_dim[i]);
            apply_cutoff(model, i, &mut data.sensordata[adr..adr + dim]);
        }
    }
}

fn compute_sensor_stage(model: &MjModel, data: &mut MjData, stage: Stage) {
    if model_disabled(model, DisableFlags::SENSOR) {
        return;
    }

    let nsensor = mjsize_usize(model.nsensor);
    if nsensor == 0 {
        return;
    }

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nbody_awake) < model.nbody;
    let stage_raw = stage as i32;
    let mut nusersensor = 0_usize;

    let mut sdata = core::mem::take(&mut data.sensordata);

    with_slot::<SensorScratch, _>(data, SLOT_MISC, |data, sc| {
        for i in 0..nsensor {
            let type_raw = model.sensor_type[i];
            if type_raw == (SensorType::Plugin as i32) {
                continue;
            }

            if sleep_filter
                && model.sensor_history[2 * i] == 0
                && sleep_state(model, data, ObjType::Sensor, i) == Ok(SleepState::Asleep)
            {
                continue;
            }

            if model.sensor_needstage[i] == stage_raw {
                let adr = idx(model.sensor_adr[i]);
                let dim = idx(model.sensor_dim[i]);
                let out_slice = &mut sdata[adr..adr + dim];

                if type_raw == (SensorType::User as i32) {
                    prepare_sensor_stage(model, data, stage);
                    zero(out_slice);
                    nusersensor += 1;
                } else {
                    compute_or_read_sensor(model, data, i, out_slice, sc);
                }
            }
        }
    });

    data.sensordata = sdata;

    if nusersensor > 0 {
        compute_user_sensors(model, data, stage);
    }
}

/// Evaluate all position-dependent (`Stage::Pos`) builtin and user sensors into `data.sensordata`
/// (`mj_sensorPos`).
pub fn sensor_pos(model: &MjModel, data: &mut MjData) {
    compute_sensor_stage(model, data, Stage::Pos);
}

/// Evaluate all velocity-dependent (`Stage::Vel`) builtin and user sensors into `data.sensordata`
/// (`mj_sensorVel`).
pub fn sensor_vel(model: &MjModel, data: &mut MjData) {
    compute_sensor_stage(model, data, Stage::Vel);
}

/// Evaluate all acceleration- and force-dependent (`Stage::Acc`) builtin and user sensors into
/// `data.sensordata` (`mj_sensorAcc`).
pub fn sensor_acc(model: &MjModel, data: &mut MjData) {
    compute_sensor_stage(model, data, Stage::Acc);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use mujoco_types::{
        DataType, DisableFlags, GeomType, JointType, MjModelSizes, ObjType, RayDataField,
        SensorType, Stage, f64_to_real,
    };

    use super::*;
    use crate::smooth::{com_pos, kinematics};

    #[test]
    fn clock_joint_frame_and_user_sensors_with_cutoff() {
        let sizes = MjModelSizes {
            nq: 1,
            nv: 1,
            nbody: 2,
            njnt: 1,
            ntree: 1,
            nsite: 1,
            nsensor: 5,
            nsensordata: 8,
            narena: 2048,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("sensor model");
        model.body_mocapid.fill(-1);
        model.body_treeid.copy_from_slice(&[-1, 0]);
        model.body_parentid.copy_from_slice(&[0, 0]);
        model.body_rootid.copy_from_slice(&[0, 1]);
        model.body_weldid.copy_from_slice(&[0, 1]);
        model.body_jntadr.copy_from_slice(&[-1, 0]);
        model.body_jntnum.copy_from_slice(&[0, 1]);
        model.body_dofadr.copy_from_slice(&[-1, 0]);
        model.body_dofnum.copy_from_slice(&[0, 1]);
        model
            .body_quat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        model
            .body_iquat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        model.body_mass.copy_from_slice(&[0.0, 2.0]);
        model.body_subtreemass.copy_from_slice(&[2.0, 2.0]);

        model.jnt_type[0] = JointType::Slide as i32;
        model.jnt_bodyid[0] = 1;
        model.jnt_axis[0..3].copy_from_slice(&[1.0, 0.0, 0.0]);
        model.dof_bodyid[0] = 1;
        model.dof_jntid[0] = 0;
        model.dof_parentid[0] = -1;

        model.site_bodyid[0] = 1;
        model.site_type[0] = GeomType::Sphere as i32;
        model.site_size[0..3].copy_from_slice(&[0.1, 0.1, 0.1]);
        model.site_pos[0..3].copy_from_slice(&[0.0, 0.5, 0.0]);
        model.site_quat[0..4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);

        // Sensor 0: Clock (dim=1, adr=0)
        model.sensor_type[0] = SensorType::Clock as i32;
        model.sensor_needstage[0] = Stage::Pos as i32;
        model.sensor_adr[0] = 0;
        model.sensor_dim[0] = 1;

        // Sensor 1: JointPos with cutoff=0.25 (dim=1, adr=1)
        model.sensor_type[1] = SensorType::JointPos as i32;
        model.sensor_datatype[1] = DataType::Real as i32;
        model.sensor_needstage[1] = Stage::Pos as i32;
        model.sensor_objtype[1] = ObjType::Joint as i32;
        model.sensor_objid[1] = 0;
        model.sensor_cutoff[1] = f64_to_real(0.25);
        model.sensor_adr[1] = 1;
        model.sensor_dim[1] = 1;

        // Sensor 2: FramePos on site 0 (dim=3, adr=2)
        model.sensor_type[2] = SensorType::FramePos as i32;
        model.sensor_needstage[2] = Stage::Pos as i32;
        model.sensor_objtype[2] = ObjType::Site as i32;
        model.sensor_objid[2] = 0;
        model.sensor_refid[2] = -1;
        model.sensor_adr[2] = 2;
        model.sensor_dim[2] = 3;

        // Sensor 3: JointVel (dim=1, adr=5)
        model.sensor_type[3] = SensorType::JointVel as i32;
        model.sensor_needstage[3] = Stage::Vel as i32;
        model.sensor_objtype[3] = ObjType::Joint as i32;
        model.sensor_objid[3] = 0;
        model.sensor_adr[3] = 5;
        model.sensor_dim[3] = 1;

        // Sensor 4: User sensor in Vel stage with cutoff=5.0 (dim=2, adr=6)
        model.sensor_type[4] = SensorType::User as i32;
        model.sensor_datatype[4] = DataType::Real as i32;
        model.sensor_needstage[4] = Stage::Vel as i32;
        model.sensor_cutoff[4] = 5.0;
        model.sensor_adr[4] = 6;
        model.sensor_dim[4] = 2;

        model.callbacks.sensor = Some(Arc::new(|_model, data, stage, sdata| {
            if stage == Stage::Vel {
                sdata[6] = 10.0 * data.qvel[0];
                sdata[7] = -10.0 * data.qvel[0];
            }
        }));

        let mut data = MjData::new(&model);
        data.time = f64_to_real(1.25);
        data.qpos[0] = f64_to_real(0.8);
        data.qvel[0] = f64_to_real(1.5);
        kinematics(&model, &mut data);
        com_pos(&model, &mut data);

        sensor_pos(&model, &mut data);
        assert_eq!(data.sensordata[0], f64_to_real(1.25));
        assert_eq!(data.sensordata[1], f64_to_real(0.25));
        assert!((data.sensordata[2] - f64_to_real(0.8)).abs() < f64_to_real(1e-6));
        assert!((data.sensordata[3] - f64_to_real(0.5)).abs() < f64_to_real(1e-6));
        assert!(data.sensordata[4].abs() < f64_to_real(1e-6));

        sensor_vel(&model, &mut data);
        assert_eq!(data.sensordata[5], f64_to_real(1.5));
        assert_eq!(data.sensordata[6], 5.0);
        assert_eq!(data.sensordata[7], -5.0);

        // Disabling SENSOR leaves sensordata untouched.
        model.opt.disableflags |= i32::try_from(DisableFlags::SENSOR.bits()).unwrap_or(0);
        data.time = 9.0;
        sensor_pos(&model, &mut data);
        assert_eq!(data.sensordata[0], f64_to_real(1.25));
    }

    #[test]
    fn rangefinder_inside_site_and_geom_distance_sensors() {
        let sizes = MjModelSizes {
            nbody: 2,
            ngeom: 2,
            nsite: 2,
            nsensor: 3,
            nsensordata: 5,
            narena: 4096,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("geom/site sensor model");
        model.body_mocapid.fill(-1);
        model.body_treeid.copy_from_slice(&[-1, -1]);
        model.body_bvhadr.fill(-1);
        model.body_geomadr.copy_from_slice(&[1, 0]);
        model.body_geomnum.copy_from_slice(&[1, 1]);
        model
            .body_quat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        model
            .body_iquat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);

        // Geom 0: sphere of radius 0.5 at z=0 on body 1; Geom 1: sphere of radius 0.5 at z=2.5 on body 0.
        model
            .geom_type
            .copy_from_slice(&[GeomType::Sphere as i32, GeomType::Sphere as i32]);
        model.geom_bodyid.copy_from_slice(&[1, 0]);
        model.geom_dataid.fill(-1);
        model
            .geom_size
            .copy_from_slice(&[0.5, 0.0, 0.0, 0.5, 0.0, 0.0]);
        model.geom_rbound.copy_from_slice(&[0.5, 0.5]);
        model.geom_aabb.copy_from_slice(&[
            0.0, 0.0, 0.0, 0.5, 0.5, 0.5, // geom 0
            0.0, 0.0, 0.0, 0.5, 0.5, 0.5, // geom 1
        ]);
        model
            .geom_pos
            .copy_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 2.5]);
        model
            .geom_quat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        model
            .geom_rgba
            .copy_from_slice(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        model.geom_matid.fill(-1);

        // Site 0: rangefinder on body 1 at z=0 pointing along +Z; Site 1: box zone enclosing z=0.
        model.site_bodyid.copy_from_slice(&[1, 0]);
        model
            .site_type
            .copy_from_slice(&[GeomType::Sphere as i32, GeomType::Box as i32]);
        model.site_dataid.fill(-1);
        model
            .site_size
            .copy_from_slice(&[0.05, 0.05, 0.05, 1.0, 1.0, 1.0]);
        model
            .site_pos
            .copy_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        model
            .site_quat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);

        // Sensor 0: Rangefinder (dist + depth, dim=2)
        model.sensor_type[0] = SensorType::Rangefinder as i32;
        model.sensor_needstage[0] = Stage::Pos as i32;
        model.sensor_objtype[0] = ObjType::Site as i32;
        model.sensor_objid[0] = 0;
        model.sensor_intprm[0] =
            (1 << (RayDataField::Dist as i32)) | (1 << (RayDataField::Depth as i32));
        model.sensor_adr[0] = 0;
        model.sensor_dim[0] = 2;

        // Sensor 1: GeomDist between geom 0 and geom 1 (cutoff=10.0, expected dist=1.5)
        model.sensor_type[1] = SensorType::GeomDist as i32;
        model.sensor_needstage[1] = Stage::Pos as i32;
        model.sensor_objtype[1] = ObjType::Geom as i32;
        model.sensor_objid[1] = 0;
        model.sensor_reftype[1] = ObjType::Geom as i32;
        model.sensor_refid[1] = 1;
        model.sensor_cutoff[1] = 10.0;
        model.sensor_adr[1] = 2;
        model.sensor_dim[1] = 1;

        // Sensor 2: InsideSite (geom 0 inside box site 1 -> 1.0)
        model.sensor_type[2] = SensorType::InsideSite as i32;
        model.sensor_needstage[2] = Stage::Pos as i32;
        model.sensor_objtype[2] = ObjType::Geom as i32;
        model.sensor_objid[2] = 0;
        model.sensor_reftype[2] = ObjType::Site as i32;
        model.sensor_refid[2] = 1;
        model.sensor_adr[2] = 3;
        model.sensor_dim[2] = 1;

        let mut data = MjData::new(&model);
        kinematics(&model, &mut data);
        sensor_pos(&model, &mut data);

        // Ray from z=0 along +Z hits sphere at z=2.5 (radius 0.5) at distance 2.0.
        assert!((data.sensordata[0] - 2.0).abs() < f64_to_real(1e-5));
        assert!((data.sensordata[1] - 2.0).abs() < f64_to_real(1e-5));
        assert!((data.sensordata[2] - f64_to_real(1.5)).abs() < f64_to_real(1e-5));
        assert_eq!(data.sensordata[3], 1.0);
    }
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Top-level collision detection driver: covariance-aligned Sweep-and-Prune (`SAP`) broadphase,
//! dual-tree oriented bounding-box (`OBB`) / axis-aligned bounding-box (`AABB`) BVH midphase,
//! heightfield prism and flex cell expansion, candidate-pair arena accounting, narrowphase
//! dispatch, greedy furthest-point contact group reduction, and contact registration
//! (`src/engine/engine_collision_driver.h` and `src/engine/engine_collision_driver.c` port).

#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use core::cmp::Ordering;
use core::mem::{align_of, size_of};

use mujoco_types::{
    Arena, ConeType, ContactPairCandidate, DisableFlags, EnableFlags, FlexSelf, GeomType,
    MJ_MAXCONPAIR, MJ_MAXVAL, MJ_MINVAL, MJ_NIMP, MJ_NREF, MjContact, MjData, MjModel,
    MjPreContact, MjSize, ObjType, Real, SameFrame, SleepState, WarningType, usize_to_real,
};

use crate::collision::{box_box, continuous, convex, flex, primitive, sdf};
use crate::contact_param::{assign_friction, assign_imp, assign_margin, assign_ref, contact_param};
use crate::core_util::{
    eff_flex_contact_possible, geom_surface_velocity, model_disabled, model_enabled, rod_box_size,
    warning,
};
use crate::math::{
    add_scl3, add_to_scl3, add_to3, dot3, mju_clip, mju_max, mju_min, mul_mat_t_vec3, mul_mat_vec3,
    norm, norm3, normalize3, scl_in_place, sub3,
};
use crate::scratch::{SLOT_COLLISION, reuse_cap, reuse_fill, reuse_zero, with_slot};
use crate::sleep::sleep_state_or_awake;
use crate::sort::mj_sort;
use crate::spatial::{cross, try_make_frame};

// ------------------------------ Index, slice, stack & 4-lane vector helpers ------------------------------

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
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
#[allow(clippy::cast_possible_truncation, clippy::unnecessary_cast)]
const fn real_to_f32(x: Real) -> f32 {
    x as f32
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

/// Account for a scratch-stack allocation of `count * elem_size` bytes on `arena` (`mjSTACKALLOC`).
///
/// Zero-sized requests are no-ops, matching `engine_memory.c:stackalloc`.
#[inline]
fn stack_alloc_typed<T>(arena: &mut Arena, count: usize) {
    let bytes = count.saturating_mul(size_of::<T>());
    if bytes > 0 {
        let _ = arena.alloc_stack(bytes, align_of::<T>());
    }
}

/// Four-lane `Real` vector mirroring `mjtNum4` lane operations (`engine_simd.h`) without FMA.
type Vec4 = [Real; 4];

#[inline]
const fn v4_set(a: Real, b: Real, c: Real, d: Real) -> Vec4 {
    [a, b, c, d]
}

#[inline]
const fn v4_splat(a: Real) -> Vec4 {
    [a, a, a, a]
}

#[inline]
const fn v4_load3(p: &[Real; 3]) -> Vec4 {
    [p[0], p[1], p[2], 0.0]
}

#[inline]
fn v4_store3(dst: &mut [Real], offset: usize, a: Vec4) {
    dst[offset] = a[0];
    dst[offset + 1] = a[1];
    dst[offset + 2] = a[2];
}

#[inline]
fn v4_add(a: Vec4, b: Vec4) -> Vec4 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline]
fn v4_sub(a: Vec4, b: Vec4) -> Vec4 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

#[inline]
fn v4_mul(a: Vec4, b: Vec4) -> Vec4 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}

#[inline]
fn v4_abs(a: Vec4) -> Vec4 {
    [a[0].abs(), a[1].abs(), a[2].abs(), a[3].abs()]
}

#[inline]
fn v4_min(a: Vec4, b: Vec4) -> Vec4 {
    [
        if a[0] < b[0] { a[0] } else { b[0] },
        if a[1] < b[1] { a[1] } else { b[1] },
        if a[2] < b[2] { a[2] } else { b[2] },
        if a[3] < b[3] { a[3] } else { b[3] },
    ]
}

#[inline]
fn v4_max(a: Vec4, b: Vec4) -> Vec4 {
    [
        if a[0] > b[0] { a[0] } else { b[0] },
        if a[1] > b[1] { a[1] } else { b[1] },
        if a[2] > b[2] { a[2] } else { b[2] },
        if a[3] > b[3] { a[3] } else { b[3] },
    ]
}

#[inline]
fn v4_lincomb3(c0: Vec4, c1: Vec4, c2: Vec4, x0: Real, x1: Real, x2: Real) -> Vec4 {
    v4_add(
        v4_add(v4_mul(c0, v4_splat(x0)), v4_mul(c1, v4_splat(x1))),
        v4_mul(c2, v4_splat(x2)),
    )
}

#[inline]
fn hmin4(a: Vec4) -> Real {
    let lo01 = if a[0] < a[1] { a[0] } else { a[1] };
    let lo23 = if a[2] < a[3] { a[2] } else { a[3] };
    if lo01 < lo23 { lo01 } else { lo23 }
}

#[inline]
fn hmax4(a: Vec4) -> Real {
    let hi01 = if a[0] > a[1] { a[0] } else { a[1] };
    let hi23 = if a[2] > a[3] { a[2] } else { a[3] };
    if hi01 > hi23 { hi01 } else { hi23 }
}

// ------------------------------ Pairwise collision table & max_contact ------------------------------

/// Default pairwise geom-geom narrowphase kernel identifier (`mjCOLLISION_TABLE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColliderKind {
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

/// Look up the pairwise narrowphase kernel for ordered geom types `(type1, type2)` (`type1 <= type2`).
#[inline]
const fn collider_kind(type1: i32, type2: i32) -> Option<ColliderKind> {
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
        (PLANE, SPHERE) => Some(ColliderKind::PlaneSphere),
        (PLANE, CAPSULE) => Some(ColliderKind::PlaneCapsule),
        (PLANE, CYLINDER) => Some(ColliderKind::PlaneCylinder),
        (PLANE, BOX) => Some(ColliderKind::PlaneBox),
        (PLANE, ELLIPSOID | MESH | SDF) => Some(ColliderKind::PlaneConvex),

        (HFIELD, SPHERE | CAPSULE | ELLIPSOID | CYLINDER | BOX | MESH) => {
            Some(ColliderKind::ConvexHfield)
        }
        (HFIELD, SDF) => Some(ColliderKind::HfieldSdf),

        (SPHERE, SPHERE) => Some(ColliderKind::SphereSphere),
        (SPHERE, CAPSULE) => Some(ColliderKind::SphereCapsule),
        (SPHERE, CYLINDER) => Some(ColliderKind::SphereCylinder),
        (SPHERE, BOX) => Some(ColliderKind::SphereBox),
        (CAPSULE, CAPSULE) => Some(ColliderKind::CapsuleCapsule),
        (CAPSULE, BOX) => Some(ColliderKind::CapsuleBox),
        (SPHERE | CAPSULE | ELLIPSOID | CYLINDER | BOX | SDF, SDF) => Some(ColliderKind::Sdf),

        (SPHERE, ELLIPSOID | MESH)
        | (CAPSULE, ELLIPSOID | CYLINDER | MESH)
        | (ELLIPSOID, ELLIPSOID | CYLINDER | BOX | MESH)
        | (CYLINDER, CYLINDER | BOX | MESH)
        | (BOX | MESH, MESH) => Some(ColliderKind::Convex),

        (BOX, BOX) => Some(ColliderKind::BoxBox),
        (MESH, SDF) => Some(ColliderKind::MeshSdf),

        _ => None,
    }
}

#[inline]
const fn has_collision_func(type1: i32, type2: i32) -> bool {
    collider_kind(type1, type2).is_some()
}

#[inline]
fn is_convex_hfield(type1: i32, type2: i32) -> bool {
    collider_kind(type1, type2) == Some(ColliderKind::ConvexHfield)
}

#[inline]
fn dispatch_geom_geom(
    kind: ColliderKind,
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    match kind {
        ColliderKind::PlaneSphere => primitive::plane_sphere(model, data, con, g1, g2, margin),
        ColliderKind::PlaneCapsule => primitive::plane_capsule(model, data, con, g1, g2, margin),
        ColliderKind::PlaneCylinder => primitive::plane_cylinder(model, data, con, g1, g2, margin),
        ColliderKind::PlaneBox => primitive::plane_box(model, data, con, g1, g2, margin),
        ColliderKind::PlaneConvex => {
            if model.geom_type[g2] == (GeomType::Sdf as i32)
                && model.geom_dataid[g2] < 0
                && model.geom_sdf_plugin(g2).is_some()
            {
                sdf::sdf(model, data, con, g1, g2, margin)
            } else {
                convex::plane_convex(model, data, con, g1, g2, margin)
            }
        }
        ColliderKind::ConvexHfield => convex::convex_hfield(model, data, con, g1, g2, margin),
        ColliderKind::HfieldSdf => sdf::hfield_sdf(model, data, con, g1, g2, margin),
        ColliderKind::SphereSphere => primitive::sphere_sphere(model, data, con, g1, g2, margin),
        ColliderKind::SphereCapsule => primitive::sphere_capsule(model, data, con, g1, g2, margin),
        ColliderKind::SphereCylinder => {
            primitive::sphere_cylinder(model, data, con, g1, g2, margin)
        }
        ColliderKind::SphereBox => box_box::sphere_box(model, data, con, g1, g2, margin),
        ColliderKind::CapsuleCapsule => {
            primitive::capsule_capsule(model, data, con, g1, g2, margin)
        }
        ColliderKind::CapsuleBox => box_box::capsule_box(model, data, con, g1, g2, margin),
        ColliderKind::BoxBox => box_box::box_box(model, data, con, g1, g2, margin),
        ColliderKind::Convex => convex::convex(model, data, con, g1, g2, margin),
        ColliderKind::MeshSdf => sdf::mesh_sdf(model, data, con, g1, g2, margin),
        ColliderKind::Sdf => sdf::sdf(model, data, con, g1, g2, margin),
    }
}

/// Run narrowphase collision detection between a single geom pair `(g1, g2)` at `margin`, writing
/// pre-contacts into `con_out` and returning the number of emitted contacts.
///
/// Automatically orders `(g1, g2)` to match MuJoCo's upper-triangular collider table and flips
/// emitted contact normals so they always point from `g1` toward `g2`.
///
/// Prerequisites: `data.geom_xpos` and `data.geom_xmat` must already be populated (e.g., via
/// [`crate::smooth::kinematics`]).
pub fn collide_geoms(
    model: &MjModel,
    data: &mut MjData,
    g1: usize,
    g2: usize,
    margin: Real,
    con_out: &mut [MjPreContact],
) -> usize {
    let ngeom = mjsize_usize(model.ngeom);
    if g1 >= ngeom || g2 >= ngeom || con_out.is_empty() {
        return 0;
    }
    let gt1 = model.geom_type[g1];
    let gt2 = model.geom_type[g2];
    let (a, b, ta, tb, swapped) = if gt1 > gt2 {
        (g2, g1, gt2, gt1, true)
    } else {
        (g1, g2, gt1, gt2, false)
    };
    let Some(kind) = collider_kind(ta, tb) else {
        return 0;
    };
    let n = dispatch_geom_geom(kind, model, data, con_out, a, b, margin);
    if swapped {
        for c in &mut con_out[..n] {
            c.normal = [-c.normal[0], -c.normal[1], -c.normal[2]];
        }
    }
    n
}

/// Maximum number of contacts produced by a single narrowphase convex/sub-piece pass (`mjc_maxContacts`).
#[inline]
fn max_contacts_single_pass(model: &MjModel, type1: i32, type2: i32) -> usize {
    if model_disabled(model, DisableFlags::NATIVECCD) {
        return 1;
    }
    if type1 == (GeomType::Box as i32) && type2 == (GeomType::Box as i32) {
        return 8;
    }
    if model_disabled(model, DisableFlags::MULTICCD) {
        return 1;
    }

    let hasface1 = type1 == (GeomType::Box as i32)
        || type1 == (GeomType::Mesh as i32)
        || type1 == (GeomType::Cylinder as i32)
        || type1 == (GeomType::Hfield as i32);
    let hasface2 = type2 == (GeomType::Box as i32)
        || type2 == (GeomType::Mesh as i32)
        || type2 == (GeomType::Cylinder as i32)
        || type2 == (GeomType::Hfield as i32);
    let hasedge1 = type1 == (GeomType::Capsule as i32);
    let hasedge2 = type2 == (GeomType::Capsule as i32);

    if hasface1 && hasface2 {
        return 4;
    }
    if (hasedge1 && hasface2) || (hasface1 && hasedge2) || (hasedge1 && hasedge2) {
        return 2;
    }
    1
}

/// Return the maximum number of contacts that can be generated between geoms `g1` and `g2`
/// (`mj_maxContact`; `has_margin` is retained for signature parity and ignored).
#[must_use]
pub fn max_contact(model: &MjModel, g1: usize, g2: usize, _has_margin: bool) -> usize {
    const PLANE: i32 = GeomType::Plane as i32;
    const HFIELD: i32 = GeomType::Hfield as i32;
    const SPHERE: i32 = GeomType::Sphere as i32;
    const CAPSULE: i32 = GeomType::Capsule as i32;
    const ELLIPSOID: i32 = GeomType::Ellipsoid as i32;
    const CYLINDER: i32 = GeomType::Cylinder as i32;
    const BOX: i32 = GeomType::Box as i32;
    const MESH: i32 = GeomType::Mesh as i32;
    const SDF: i32 = GeomType::Sdf as i32;

    let type1 = model.geom_type[g1];
    let type2 = model.geom_type[g2];

    if type1 == SDF || type2 == SDF {
        if type1 == PLANE || type2 == PLANE {
            return 4;
        }
        if type1 == HFIELD || type2 == HFIELD {
            return 0;
        }
        return MJ_MAXCONPAIR;
    }

    if type1 == HFIELD || type2 == HFIELD {
        let other = if type1 == HFIELD { type2 } else { type1 };
        return if other == PLANE || other == HFIELD {
            0
        } else {
            MJ_MAXCONPAIR
        };
    }

    if type1 == SPHERE || type1 == ELLIPSOID || type2 == SPHERE || type2 == ELLIPSOID {
        return 1;
    }

    if type1 == BOX && type2 == BOX {
        return 8;
    }

    if type1 == CAPSULE && type2 == CAPSULE {
        return 2;
    }

    if (type1 == CAPSULE && type2 == BOX) || (type1 == BOX && type2 == CAPSULE) {
        return 4;
    }

    let hasface1 = type1 == BOX || type1 == MESH || type1 == CYLINDER;
    let hasface2 = type2 == BOX || type2 == MESH || type2 == CYLINDER;
    let hasedge1 = type1 == CAPSULE;
    let hasedge2 = type2 == CAPSULE;

    if type1 == PLANE || type2 == PLANE {
        if hasface1 || hasface2 {
            return 4;
        }
        if hasedge1 || hasedge2 {
            return 2;
        }
        return 0;
    }

    if model_disabled(model, DisableFlags::MULTICCD) {
        return 1;
    }

    if model_disabled(model, DisableFlags::NATIVECCD) {
        return 5;
    }

    if hasface1 && hasface2 {
        return 4;
    }

    if (hasedge1 && hasface2) || (hasface1 && hasedge2) || (hasedge1 && hasedge2) {
        return 2;
    }

    1
}

// ------------------------------ Margin, bitmask, bounding-sphere & body-pair filters ------------------------------

#[inline]
fn get_margin(model: &MjModel, g1: usize, g2: usize, ipair: i32) -> Real {
    if ipair >= 0 {
        return assign_margin(model, model.pair_margin[idx(ipair)]);
    }
    assign_margin(model, model.geom_margin[g1] + model.geom_margin[g2])
}

#[inline]
fn get_gap(model: &MjModel, g1: usize, g2: usize, ipair: i32) -> Real {
    if ipair >= 0 {
        return model.pair_gap[idx(ipair)];
    }
    model.geom_gap[g1] + model.geom_gap[g2]
}

#[inline]
fn plane_geom_dist(data: &MjData, g_plane: usize, g_other: usize) -> Real {
    let mat1 = &data.geom_xmat[9 * g_plane..9 * g_plane + 9];
    let norm_v = [mat1[2], mat1[5], mat1[8]];
    let pos1 = slice3(&data.geom_xpos, 3 * g_plane);
    let pos2 = slice3(&data.geom_xpos, 3 * g_other);
    let dif = sub3(&pos2, &pos1);
    dot3(&dif, &norm_v)
}

/// Return `true` when `(contype1, conaffinity1)` and `(contype2, conaffinity2)` cannot collide (`filterBitmask`).
#[inline]
const fn filter_bitmask(
    contype1: i32,
    conaffinity1: i32,
    contype2: i32,
    conaffinity2: i32,
) -> bool {
    (contype1 & conaffinity2) == 0 && (contype2 & conaffinity1) == 0
}

#[inline]
fn filter_geom_pair(model: &MjModel, g1: usize, g2: usize) -> bool {
    filter_bitmask(
        model.geom_contype[g1],
        model.geom_conaffinity[g1],
        model.geom_contype[g2],
        model.geom_conaffinity[g2],
    )
}

#[inline]
fn filter_geom_body(model: &MjModel, g: usize, b: usize) -> bool {
    filter_bitmask(
        model.geom_contype[g],
        model.geom_conaffinity[g],
        model.body_contype[b],
        model.body_conaffinity[b],
    )
}

#[inline]
fn filter_geom_flex(model: &MjModel, g: usize, f: usize) -> bool {
    filter_bitmask(
        model.geom_contype[g],
        model.geom_conaffinity[g],
        model.flex_contype[f],
        model.flex_conaffinity[f],
    )
}

#[inline]
fn geom_collidable(model: &MjModel, g: usize) -> bool {
    model.geom_contype[g] != 0 || model.geom_conaffinity[g] != 0
}

#[inline]
fn flex_collidable(model: &MjModel, f: usize) -> bool {
    model.flex_contype[f] != 0 || model.flex_conaffinity[f] != 0
}

#[inline]
fn body_collidable(model: &MjModel, b: usize) -> bool {
    model.body_contype[b] != 0 || model.body_conaffinity[b] != 0
}

#[inline]
fn collidable(model: &MjModel, bf: usize, nbody: usize) -> bool {
    if bf < nbody {
        body_collidable(model, bf)
    } else {
        flex_collidable(model, bf - nbody)
    }
}

#[inline]
fn pair_collidable(model: &MjModel, bf1: usize, bf2: usize, nbody: usize) -> bool {
    let (contype1, conaffinity1) = if bf1 < nbody {
        (model.body_contype[bf1], model.body_conaffinity[bf1])
    } else {
        let f1 = bf1 - nbody;
        (model.flex_contype[f1], model.flex_conaffinity[f1])
    };
    let (contype2, conaffinity2) = if bf2 < nbody {
        (model.body_contype[bf2], model.body_conaffinity[bf2])
    } else {
        let f2 = bf2 - nbody;
        (model.flex_contype[f2], model.flex_conaffinity[f2])
    };
    !filter_bitmask(contype1, conaffinity1, contype2, conaffinity2)
}

/// Invoke `model.callbacks.contact_filter` if installed.
///
/// Returns `true` to **keep** the candidate pair and `false` to **reject** it (inverted boolean
/// sense relative to C's `mj_callContactFilter`, where non-zero rejects).
#[inline]
fn keep_by_contact_filter(model: &MjModel, data: &MjData, g1: usize, g2: usize) -> bool {
    match model.callbacks.contact_filter {
        Some(ref cb) => cb(
            model,
            data,
            ContactPairCandidate {
                geom1: g1,
                geom2: g2,
                body1: idx(model.geom_bodyid[g1]),
                body2: idx(model.geom_bodyid[g2]),
            },
        ),
        None => true,
    }
}

fn has_plane(model: &MjModel, body: usize) -> bool {
    let geomnum = idx(model.body_geomnum[body]);
    if geomnum == 0 {
        return false;
    }
    let start = idx(model.body_geomadr[body]);
    let end = start + geomnum;
    let has_filter = model.callbacks.contact_filter.is_some();
    for g in start..end {
        if model.geom_type[g] == (GeomType::Plane as i32)
            && (has_filter || geom_collidable(model, g))
        {
            return true;
        }
    }
    false
}

/// Return `true` when two `[center(3), half_size(3)]` `AABB`s are separated by strictly more than `margin`
/// (`filterBox` / `filterBoxScalar`).
#[inline]
fn filter_box(aabb1: &[Real; 6], aabb2: &[Real; 6], margin: Real) -> bool {
    (aabb1[0] + aabb1[3]) + margin < aabb2[0] - aabb2[3]
        || (aabb1[1] + aabb1[4]) + margin < aabb2[1] - aabb2[4]
        || (aabb1[2] + aabb1[5]) + margin < aabb2[2] - aabb2[5]
        || (aabb2[0] + aabb2[3]) + margin < aabb1[0] - aabb1[3]
        || (aabb2[1] + aabb2[4]) + margin < aabb1[1] - aabb1[4]
        || (aabb2[2] + aabb2[5]) + margin < aabb1[2] - aabb1[5]
}

/// Return `true` when sphere `(s, bound)` (treated as a cube) does not overlap `aabb` (`filterSphereBox`).
#[inline]
fn filter_sphere_box(s: &[Real; 3], bound: Real, aabb: &[Real; 6]) -> bool {
    s[0] + bound < aabb[0] - aabb[3]
        || s[1] + bound < aabb[1] - aabb[4]
        || s[2] + bound < aabb[2] - aabb[5]
        || s[0] - bound > aabb[0] + aabb[3]
        || s[1] - bound > aabb[1] + aabb[4]
        || s[2] - bound > aabb[2] + aabb[5]
}

#[inline]
const fn speculative_enabled(model: &MjModel) -> bool {
    model_enabled(model, EnableFlags::SPECULATIVE)
        && !model_disabled(model, DisableFlags::NATIVECCD)
}

#[inline]
fn geom_min_size(model: &MjModel, g: usize) -> Real {
    let base = 6 * g + 3;
    mju_min(
        model.geom_aabb[base],
        mju_min(model.geom_aabb[base + 1], model.geom_aabb[base + 2]),
    )
}

#[inline]
fn pair_min_size(model: &MjModel, g1: usize, g2: usize) -> Real {
    if model.geom_type[g1] == (GeomType::Plane as i32) {
        return geom_min_size(model, g2);
    }
    if model.geom_type[g2] == (GeomType::Plane as i32) {
        return geom_min_size(model, g1);
    }
    mju_min(geom_min_size(model, g1), geom_min_size(model, g2))
}

fn geom_step_sweep(
    model: &MjModel,
    data: &MjData,
    g: usize,
    min_size: Real,
    mut dx_out: Option<&mut [Real; 3]>,
    mut dw_out: Option<&mut [Real; 3]>,
) -> Real {
    if let Some(ref mut dx) = dx_out {
        **dx = [0.0; 3];
    }
    if let Some(ref mut dw) = dw_out {
        **dw = [0.0; 3];
    }
    let gtype = model.geom_type[g];
    if gtype == (GeomType::Plane as i32) || !continuous::geom_supported(gtype) {
        return 0.0;
    }
    let mut dx_copy = [0.0 as Real; 3];
    let mut dw_copy = [0.0 as Real; 3];
    let s = continuous::geom_step_motion(
        model,
        data,
        g,
        model.opt.timestep,
        &mut dx_copy,
        &mut dw_copy,
    );
    if s < min_size {
        return 0.0;
    }
    if let Some(dx) = dx_out {
        *dx = dx_copy;
    }
    if let Some(dw) = dw_out {
        *dw = dw_copy;
    }
    s
}

fn body_min_geom_size(model: &MjModel, b: usize, other: usize, mut min_size: Real) -> Real {
    let num = idx(model.body_geomnum[b]);
    if num == 0 {
        return min_size;
    }
    let adr = idx(model.body_geomadr[b]);
    let has_filter = model.callbacks.contact_filter.is_some();
    for i in 0..num {
        let g = adr + i;
        let gtype = model.geom_type[g];
        if (!has_filter && filter_geom_body(model, g, other))
            || gtype == (GeomType::Plane as i32)
            || !continuous::geom_supported(gtype)
        {
            continue;
        }
        min_size = mju_min(min_size, geom_min_size(model, g));
    }
    min_size
}

fn body_has_fast_geom(
    model: &MjModel,
    data: &MjData,
    b: usize,
    other: usize,
    min_size: Real,
) -> bool {
    let num = idx(model.body_geomnum[b]);
    if num == 0 {
        return false;
    }
    let adr = idx(model.body_geomadr[b]);
    let has_filter = model.callbacks.contact_filter.is_some();
    for i in 0..num {
        let g = adr + i;
        if (has_filter || !filter_geom_body(model, g, other))
            && geom_step_sweep(model, data, g, min_size, None, None) > 0.0
        {
            return true;
        }
    }
    false
}

fn body_pair_has_fast_geom(model: &MjModel, data: &MjData, b1: usize, b2: usize) -> bool {
    let mut min_size = body_min_geom_size(model, b1, b2, MJ_MAXVAL);
    min_size = body_min_geom_size(model, b2, b1, min_size);
    if min_size >= MJ_MAXVAL {
        return false;
    }
    body_has_fast_geom(model, data, b1, b2, min_size)
        || body_has_fast_geom(model, data, b2, b1, min_size)
}

#[inline]
fn filter_plane_swept(
    model: &MjModel,
    data: &MjData,
    g_plane: usize,
    g: usize,
    dx: &[Real; 3],
    sweep: Real,
    margin: Real,
) -> bool {
    if model.geom_type[g_plane] != (GeomType::Plane as i32) || model.geom_rbound[g] <= 0.0 {
        return false;
    }
    let mut dist = plane_geom_dist(data, g_plane, g);
    if sweep > 0.0 {
        let mat = &data.geom_xmat[9 * g_plane..9 * g_plane + 9];
        let n = [mat[2], mat[5], mat[8]];
        dist = mju_min(dist, dist + dot3(&n, dx));
    }
    dist > margin + model.geom_rbound[g]
}

#[inline]
fn filter_sphere_static(
    model: &MjModel,
    data: &MjData,
    g1: usize,
    g2: usize,
    margin: Real,
) -> bool {
    let r1 = model.geom_rbound[g1];
    let r2 = model.geom_rbound[g2];

    if r1 > 0.0 && r2 > 0.0 {
        let bound = (r1 + r2) + margin;
        let pos1 = slice3(&data.geom_xpos, 3 * g1);
        let pos2 = slice3(&data.geom_xpos, 3 * g2);
        let dif = sub3(&pos2, &pos1);
        return dot3(&dif, &dif) > bound * bound;
    }

    if model.geom_type[g1] == (GeomType::Plane as i32) && r2 > 0.0 {
        return plane_geom_dist(data, g1, g2) > margin + r2;
    }
    if model.geom_type[g2] == (GeomType::Plane as i32) && r1 > 0.0 {
        return plane_geom_dist(data, g2, g1) > margin + r1;
    }
    false
}

#[allow(clippy::float_cmp)]
fn filter_sphere(model: &MjModel, data: &MjData, g1: usize, g2: usize, margin: Real) -> bool {
    if !speculative_enabled(model) {
        return filter_sphere_static(model, data, g1, g2, margin);
    }

    let mut dx1 = [0.0 as Real; 3];
    let mut dx2 = [0.0 as Real; 3];
    let min_size = pair_min_size(model, g1, g2);
    let s1 = geom_step_sweep(model, data, g1, min_size, Some(&mut dx1), None);
    let s2 = geom_step_sweep(model, data, g2, min_size, Some(&mut dx2), None);

    if s1 == 0.0 && s2 == 0.0 {
        return filter_sphere_static(model, data, g1, g2, margin);
    }

    if model.geom_rbound[g1] > 0.0 && model.geom_rbound[g2] > 0.0 {
        let bound = (model.geom_rbound[g1] + model.geom_rbound[g2]) + margin;
        let pos1 = slice3(&data.geom_xpos, 3 * g1);
        let pos2 = slice3(&data.geom_xpos, 3 * g2);
        let diff = sub3(&pos2, &pos1);
        let v = sub3(&dx2, &dx1);
        let vv = dot3(&v, &v);
        let tau = if vv > MJ_MINVAL {
            mju_clip(-dot3(&diff, &v) / vv, 0.0, 1.0)
        } else {
            0.0
        };
        let closest = add_scl3(&diff, &v, tau);
        return dot3(&closest, &closest) > bound * bound;
    }

    filter_plane_swept(model, data, g1, g2, &dx2, s2, margin)
        || filter_plane_swept(model, data, g2, g1, &dx1, s1, margin)
}

/// Return `true` when body pair `(b1, b2)` should be discarded (`filterBodyPair`).
fn filter_body_pair(
    model: &MjModel,
    data: &MjData,
    b1: usize,
    b2: usize,
    dsbl_filterparent: bool,
    sleep_filter: bool,
) -> bool {
    let weldbody1 = idx(model.body_weldid[b1]);
    let weldbody2 = idx(model.body_weldid[b2]);

    if weldbody1 == weldbody2 {
        return true;
    }

    if model.body_dofnum[weldbody1] == 0 && model.body_dofnum[weldbody2] == 0 {
        return true;
    }

    if sleep_filter {
        let asleep1 = data.body_awake[b1] == (SleepState::Asleep as i32);
        let asleep2 = data.body_awake[b2] == (SleepState::Asleep as i32);
        if asleep1 && asleep2 {
            return true;
        }
        if (asleep1 && weldbody2 == 0) || (asleep2 && weldbody1 == 0) {
            return true;
        }
    }

    if !dsbl_filterparent && weldbody1 != 0 && weldbody2 != 0 {
        let weldparent1 = idx(model.body_weldid[idx(model.body_parentid[weldbody1])]);
        let weldparent2 = idx(model.body_weldid[idx(model.body_parentid[weldbody2])]);
        if weldbody1 == weldparent2 || weldbody2 == weldparent1 {
            return true;
        }
    }

    false
}

fn has_awake_dofs(
    model: &MjModel,
    data: &MjData,
    bf: usize,
    nbody: usize,
    sleep_filter: bool,
) -> bool {
    if bf < nbody {
        return model.body_treeid[bf] >= 0
            && (!sleep_filter || data.body_awake[bf] == (SleepState::Awake as i32));
    }
    let state = sleep_state_or_awake(model, data, ObjType::Flex, bf - nbody);
    state != SleepState::Static && (!sleep_filter || state == SleepState::Awake)
}

#[inline]
fn is_elem_active(model: &MjModel, f: usize, e: usize) -> bool {
    if model.flex_dim[f] < 3 {
        true
    } else {
        model.flex_elemlayer[idx(model.flex_elemadr[f]) + e] < model.flex_activelayers[f]
    }
}

// ------------------------------ Candidate pair arena & piece-pair expansion ------------------------------

/// Variant payload of a candidate narrowphase pair, sized identically to C's `mjcPair` union.
#[repr(C, i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairKind {
    GeomGeom {
        g1: i32,
        g2: i32,
        ipair: i32,
        spec: i32,
        sub_g1: i32,
        sub_g2: i32,
    } = 0,
    GeomFlex {
        g: i32,
        f: i32,
    } = 1,
    GeomElem {
        g: i32,
        f: i32,
        e: i32,
        sub_g: i32,
    } = 2,
    ElemElem {
        f1: i32,
        e1: i32,
        f2: i32,
        e2: i32,
    } = 3,
}

impl PairKind {
    #[inline]
    const fn disc(self) -> i32 {
        match self {
            Self::GeomGeom { .. } => 0,
            Self::GeomFlex { .. } => 1,
            Self::GeomElem { .. } => 2,
            Self::ElemElem { .. } => 3,
        }
    }
}

/// Candidate narrowphase collision pair (`mjcPair`; 36 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MjcPair {
    conpos: i32,
    group: i32,
    kind: PairKind,
}

const _: () = {
    assert!(size_of::<MjcPair>() == 36);
    assert!(align_of::<MjcPair>() == 4);
};

/// Safe Rust candidate-pair accumulator mirroring C's `mjcPairArena` byte accounting on `data.arena`.
struct PairArena<'a> {
    parena_start: usize,
    pairs: &'a mut Vec<MjcPair>,
    npair_attempted: usize,
    ngroup: i32,
}

impl PairArena<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.pairs.len()
    }
}

#[inline]
const fn pair_objects(p: &MjcPair) -> (i32, i32) {
    match p.kind {
        PairKind::GeomGeom { g1, g2, .. } => (g1, g2),
        PairKind::GeomFlex { g, f } => (g, f),
        PairKind::GeomElem { g, e, .. } => (g, e),
        PairKind::ElemElem { e1, e2, .. } => (e1, e2),
    }
}

#[inline]
fn pair_compare(p1: &MjcPair, p2: &MjcPair) -> Ordering {
    if p1.group != p2.group {
        return p1.group.cmp(&p2.group);
    }
    let t1 = p1.kind.disc();
    let t2 = p2.kind.disc();
    if t1 != t2 {
        return t1.cmp(&t2);
    }
    let (obj1_1, obj1_2) = pair_objects(p1);
    let (obj2_1, obj2_2) = pair_objects(p2);
    if obj1_1 != obj2_1 {
        return obj1_1.cmp(&obj2_1);
    }
    if obj1_2 != obj2_2 {
        return obj1_2.cmp(&obj2_2);
    }
    match (p1.kind, p2.kind) {
        (
            PairKind::GeomGeom {
                sub_g1: s1_1,
                sub_g2: s1_2,
                ..
            },
            PairKind::GeomGeom {
                sub_g1: s2_1,
                sub_g2: s2_2,
                ..
            },
        ) => s1_1.cmp(&s2_1).then_with(|| s1_2.cmp(&s2_2)),
        (PairKind::GeomElem { sub_g: s1, .. }, PairKind::GeomElem { sub_g: s2, .. }) => s1.cmp(&s2),
        _ => Ordering::Equal,
    }
}

#[inline]
fn push_pair_arena(data: &mut MjData, arena: &mut PairArena<'_>, pair: MjcPair) {
    if data
        .arena
        .alloc_arena(size_of::<MjcPair>(), align_of::<MjcPair>())
        .is_ok()
    {
        arena.pairs.push(pair);
    }
    arena.npair_attempted += 1;
}

#[inline]
fn assign_group(arena: &mut PairArena<'_>, start: usize) {
    let end = arena.len();
    if end.saturating_sub(start) >= 2 {
        let grp = arena.ngroup;
        arena.ngroup += 1;
        for pair in &mut arena.pairs[start..end] {
            pair.group = grp;
        }
    }
}

#[inline]
fn can_alloc_pairs(data: &MjData, arena: &PairArena<'_>, n: usize, maxcon: usize) -> bool {
    if n == 0 {
        return true;
    }
    let free_bytes = data.arena.bytes_available();
    let per_existing = size_of::<MjcPair>() + size_of::<i32>() + 4 * size_of::<MjPreContact>();
    let existing_stack = arena.npair_attempted.saturating_mul(per_existing);
    if existing_stack >= free_bytes {
        return false;
    }
    let budget = (free_bytes - existing_stack) / 4;
    let per_pair = 2 * size_of::<MjcPair>()
        + size_of::<i32>()
        + maxcon.saturating_mul(size_of::<MjPreContact>());
    n <= budget / per_pair
}

/// Expand a heightfield subgrid into virtual triangular prism candidate pairs, or fall back to an
/// unexpanded pair when expansion would exceed 25% of remaining free arena + narrowphase stack (`pushHFieldPrisms`).
fn push_hfield_prisms<F: Fn(i32) -> MjcPair>(
    model: &MjModel,
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    unexpanded_pair: MjcPair,
    make_prism_pair: F,
    ghfield: usize,
    maxcon: usize,
    rmin: i32,
    rmax: i32,
    cmin: i32,
    cmax: i32,
    zmin: Real,
    should_assign_group: bool,
) {
    let nr = usize::try_from((rmax - rmin).max(0)).unwrap_or(0);
    let nc_cells = usize::try_from((cmax - cmin).max(0)).unwrap_or(0);
    let max_prism = 2_usize.saturating_mul(nr).saturating_mul(nc_cells);
    if !can_alloc_pairs(data, arena, max_prism, maxcon) {
        push_pair_arena(data, arena, unexpanded_pair);
        return;
    }

    let start = arena.len();
    let hid = idx(model.geom_dataid[ghfield]);
    let ncol_i32 = model.hfield_ncol[hid];
    let ncol = idx(ncol_i32);
    let size2 = model.hfield_size[4 * hid + 2];
    let hadr = idx(model.hfield_adr[hid]);
    let hdata = &model.hfield_data[hadr..];

    for r in rmin..rmax {
        let ru = idx(r);
        for c in cmin..cmax {
            let mask = convex::hfield_cell_mask(hdata, ncol, size2, ru, idx(c), zmin);
            if (mask & 1) != 0 {
                let pid = convex::hfield_prism_id(r, c, 0, ncol_i32 - 1);
                push_pair_arena(data, arena, make_prism_pair(pid));
            }
            if (mask & 2) != 0 {
                let pid = convex::hfield_prism_id(r, c, 1, ncol_i32 - 1);
                push_pair_arena(data, arena, make_prism_pair(pid));
            }
        }
    }
    if should_assign_group {
        assign_group(arena, start);
    }
}

fn push_geom_geom(
    model: &MjModel,
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    mut g1: usize,
    mut g2: usize,
    ipair: i32,
) {
    if model.geom_type[g1] > model.geom_type[g2] {
        core::mem::swap(&mut g1, &mut g2);
    }
    let type1 = model.geom_type[g1];
    let type2 = model.geom_type[g2];
    let g1_i32 = to_i32(g1);
    let g2_i32 = to_i32(g2);

    let base_pair = MjcPair {
        conpos: -1,
        group: -1,
        kind: PairKind::GeomGeom {
            g1: g1_i32,
            g2: g2_i32,
            ipair,
            spec: 0,
            sub_g1: -1,
            sub_g2: -1,
        },
    };

    if is_convex_hfield(type1, type2) {
        let margin = get_margin(model, g1, g2, ipair) + get_gap(model, g1, g2, ipair);
        let Some((rmin, rmax, cmin, cmax, zmin)) =
            convex::hfield_subgrid_geom(model, data, g1, g2, margin)
        else {
            return;
        };
        push_hfield_prisms(
            model,
            data,
            arena,
            base_pair,
            |sub_g1| MjcPair {
                conpos: -1,
                group: -1,
                kind: PairKind::GeomGeom {
                    g1: g1_i32,
                    g2: g2_i32,
                    ipair,
                    spec: 0,
                    sub_g1,
                    sub_g2: -1,
                },
            },
            g1,
            max_contacts_single_pass(model, type1, type2),
            rmin,
            rmax,
            cmin,
            cmax,
            zmin,
            true,
        );
        return;
    }

    push_pair_arena(data, arena, base_pair);
}

#[inline]
fn flex_reducible(model: &MjModel, f: usize) -> bool {
    model.flex_rigid[f] || (model.flex_interp[f] != 0 && !eff_flex_contact_possible(model, f))
}

#[inline]
const fn geom_group(group: i32, g: i32, geomadr: i32) -> i32 {
    if group < 0 { -1 } else { group + g - geomadr }
}

#[inline]
fn push_geom_flex(data: &mut MjData, arena: &mut PairArena<'_>, g: usize, f: usize, group: i32) {
    push_pair_arena(
        data,
        arena,
        MjcPair {
            conpos: -1,
            group,
            kind: PairKind::GeomFlex {
                g: to_i32(g),
                f: to_i32(f),
            },
        },
    );
}

fn push_geom_elem(
    model: &MjModel,
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    g: usize,
    f: usize,
    e: usize,
    group: i32,
) {
    let g_i32 = to_i32(g);
    let f_i32 = to_i32(f);
    let e_i32 = to_i32(e);
    let base_pair = MjcPair {
        conpos: -1,
        group,
        kind: PairKind::GeomElem {
            g: g_i32,
            f: f_i32,
            e: e_i32,
            sub_g: -1,
        },
    };

    if model.geom_type[g] == (GeomType::Hfield as i32) {
        let b = model.geom_bodyid[g];
        let dim = idx(model.flex_dim[f]);
        let ebase = idx(model.flex_elemdataadr[f]) + e * (dim + 1);
        let edata = &model.flex_elem[ebase..=ebase + dim];
        let vadr = idx(model.flex_vertadr[f]);
        for &ev in edata {
            if b >= 0 && b == model.flex_vertbodyid[vadr + idx(ev)] {
                return;
            }
        }

        let dist_bound = assign_margin(model, model.geom_margin[g] + model.flex_margin[f])
            + model.geom_gap[g]
            + model.flex_gap[f];
        let Some((rmin, rmax, cmin, cmax, zmin)) =
            convex::hfield_subgrid_elem(model, data, g, f, e, dist_bound)
        else {
            return;
        };
        push_hfield_prisms(
            model,
            data,
            arena,
            base_pair,
            |sub_g| MjcPair {
                conpos: -1,
                group,
                kind: PairKind::GeomElem {
                    g: g_i32,
                    f: f_i32,
                    e: e_i32,
                    sub_g,
                },
            },
            g,
            1,
            rmin,
            rmax,
            cmin,
            cmax,
            zmin,
            group < 0,
        );
        return;
    }

    push_pair_arena(data, arena, base_pair);
}

#[inline]
fn push_elem_elem(
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    f1: usize,
    e1: usize,
    f2: usize,
    e2: usize,
    group: i32,
) {
    push_pair_arena(
        data,
        arena,
        MjcPair {
            conpos: -1,
            group,
            kind: PairKind::ElemElem {
                f1: to_i32(f1),
                e1: to_i32(e1),
                f2: to_i32(f2),
                e2: to_i32(e2),
            },
        },
    );
}

#[inline]
fn push_self_elem_elem(
    model: &MjModel,
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    f: usize,
    e1: usize,
    e2: usize,
    group: i32,
) {
    if flex::elem_shared_node(model, f, e1, e2) {
        return;
    }
    push_elem_elem(data, arena, f, e1, f, e2, group);
}

#[inline]
fn is_pair_merged(model: &MjModel, g1: usize, g2: usize, startadr: usize, pairadr: usize) -> bool {
    let g1_i32 = to_i32(g1);
    let g2_i32 = to_i32(g2);
    for k in startadr..pairadr {
        if (model.pair_geom1[k] == g1_i32 && model.pair_geom2[k] == g2_i32)
            || (model.pair_geom1[k] == g2_i32 && model.pair_geom2[k] == g1_i32)
        {
            return true;
        }
    }
    false
}

/// Filter candidate geom-geom pair; returns `true` when the pair should proceed (`filterCollisionPair`).
fn filter_collision_pair(
    model: &MjModel,
    data: &MjData,
    g1: usize,
    g2: usize,
    ipair: i32,
    merged: bool,
    startadr: usize,
    pairadr: usize,
) -> bool {
    if merged && is_pair_merged(model, g1, g2, startadr, pairadr) {
        return false;
    }

    if ipair >= 0 {
        if model_enabled(model, EnableFlags::SLEEP) {
            let b1 = idx(model.geom_bodyid[g1]);
            let b2 = idx(model.geom_bodyid[g2]);
            if data.body_awake[b1] != (SleepState::Awake as i32)
                && data.body_awake[b2] != (SleepState::Awake as i32)
            {
                return false;
            }
        }
    } else if model.callbacks.contact_filter.is_some() {
        if !keep_by_contact_filter(model, data, g1, g2) {
            return false;
        }
    } else if filter_geom_pair(model, g1, g2) {
        return false;
    }

    let gt1 = model.geom_type[g1];
    let gt2 = model.geom_type[g2];
    let type1 = gt1.min(gt2);
    let type2 = gt1.max(gt2);
    if !has_collision_func(type1, type2) {
        return false;
    }

    let margin = get_margin(model, g1, g2, ipair);
    let gap = get_gap(model, g1, g2, ipair);
    !filter_sphere(model, data, g1, g2, margin + gap)
}

#[inline]
fn single_body_geom(model: &MjModel, b: usize) -> Option<usize> {
    if model.body_geomnum[b] == 1 {
        return usize::try_from(model.body_geomadr[b]).ok();
    }
    if !model_disabled(model, DisableFlags::MIDPHASE)
        && model.vis.global.bvactive == 0
        && model.callbacks.contact_filter.is_none()
        && model.body_bvhnum[b] == 1
    {
        let bvh_adr = usize::try_from(model.body_bvhadr[b]).ok()?;
        return usize::try_from(model.bvh_nodeid[bvh_adr]).ok();
    }
    None
}

fn sort_tree_pairs(
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    start_pair: usize,
    n: usize,
    buf: &mut Vec<MjcPair>,
) {
    let pairs = &mut arena.pairs[start_pair..start_pair + n];
    if n <= 8 {
        for i in 1..n {
            let tmp = pairs[i];
            let mut j = i;
            while j > 0 && pair_compare(&pairs[j - 1], &tmp) == Ordering::Greater {
                pairs[j] = pairs[j - 1];
                j -= 1;
            }
            pairs[j] = tmp;
        }
        return;
    }

    let mark = data.arena.mark_stack();
    stack_alloc_typed::<MjcPair>(&mut data.arena, n);
    reuse_fill(buf, n, pairs[0]);
    mj_sort(pairs, buf, pair_compare);
    let _ = data.arena.free_stack(mark);
}

// ------------------------------ Oriented bounding-box SAT & collide_obb ------------------------------

#[inline]
fn inf_mask_aabb(aabb: &[Real; 6]) -> u8 {
    u8::from(aabb[3] >= MJ_MAXVAL)
        | (u8::from(aabb[4] >= MJ_MAXVAL) << 1)
        | (u8::from(aabb[5] >= MJ_MAXVAL) << 2)
}

#[inline]
fn is_infinite_aabb(aabb: &[Real; 6]) -> bool {
    aabb[3] >= MJ_MAXVAL && aabb[4] >= MJ_MAXVAL && aabb[5] >= MJ_MAXVAL
}

/// Precomputed relative transform between two OBB frames (`mjOBBFrame`).
#[derive(Clone, Copy, Debug, Default)]
struct ObbFrame {
    r: [[Real; 3]; 3],
    ar: [[Real; 3]; 3],
    t1: [Real; 3],
    t2: [Real; 3],
}

#[inline]
fn init_obb_frame(
    xpos1: Option<&[Real; 3]>,
    xmat1: Option<&[Real; 9]>,
    xpos2: Option<&[Real; 3]>,
    xmat2: Option<&[Real; 9]>,
) -> ObbFrame {
    let mut f = ObbFrame::default();

    match (xmat1, xmat2) {
        (Some(m1), Some(m2)) => {
            for i in 0..3 {
                for j in 0..3 {
                    f.r[i][j] = (m1[i] * m2[j] + m1[3 + i] * m2[3 + j]) + m1[6 + i] * m2[6 + j];
                }
            }
        }
        (Some(m1), None) => {
            for i in 0..3 {
                for j in 0..3 {
                    f.r[i][j] = m1[3 * j + i];
                }
            }
        }
        (None, Some(m2)) => {
            for i in 0..3 {
                for j in 0..3 {
                    f.r[i][j] = m2[3 * i + j];
                }
            }
        }
        (None, None) => {
            f.r[0][0] = 1.0;
            f.r[1][1] = 1.0;
            f.r[2][2] = 1.0;
        }
    }

    for i in 0..3 {
        for j in 0..3 {
            f.ar[i][j] = f.r[i][j].abs();
        }
    }

    let p1 = xpos1.copied().unwrap_or([0.0; 3]);
    let p2 = xpos2.copied().unwrap_or([0.0; 3]);
    let dp = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    f.t1 = match xmat1 {
        Some(m1) => mul_mat_t_vec3(m1, &dp),
        None => dp,
    };
    f.t2 = match xmat2 {
        Some(m2) => mul_mat_t_vec3(m2, &dp),
        None => dp,
    };
    f
}

/// Endpoint-interval separation test along a finite axis of a plane-containing box (`sepPlaneAxis`,
/// active under `single-precision` where `ulp(0.5 * MJ_MAXVAL)` is coarse).
#[cfg(feature = "single-precision")]
#[inline]
fn sep_plane_axis(p: Real, c: Real, s: Real, bound: Real) -> bool {
    if s >= 0.5 * c.abs() {
        let dhi = p - (c + s);
        let dlo = (c - s) - p;
        let dmax = if dhi > dlo { dhi } else { dlo };
        return dmax > bound;
    }
    s + bound < (p - c).abs()
}

#[cfg(feature = "single-precision")]
#[inline]
fn sep_obb_axes1(
    r: &[[Real; 3]; 3],
    ar: &[[Real; 3]; 3],
    t1: &[Real; 3],
    aabb1: &[Real; 6],
    aabb2: &[Real; 6],
    margin: Real,
    mask1: u8,
) -> bool {
    if mask1 != 0 {
        for i in 0..3 {
            if (mask1 & (1 << i)) != 0 {
                continue;
            }
            let rc2 = (r[i][0] * aabb2[0] + r[i][1] * aabb2[1]) + r[i][2] * aabb2[2];
            let rs2 = (ar[i][0] * aabb2[3] + ar[i][1] * aabb2[4]) + ar[i][2] * aabb2[5];
            if sep_plane_axis(t1[i] + rc2, aabb1[i], aabb1[3 + i], rs2 + margin) {
                return true;
            }
        }
        return false;
    }
    for i in 0..3 {
        let rc2 = (r[i][0] * aabb2[0] + r[i][1] * aabb2[1]) + r[i][2] * aabb2[2];
        let dist = (t1[i] + rc2) - aabb1[i];
        let rs2 = (ar[i][0] * aabb2[3] + ar[i][1] * aabb2[4]) + ar[i][2] * aabb2[5];
        if (aabb1[3 + i] + rs2) + margin < dist.abs() {
            return true;
        }
    }
    false
}

#[cfg(not(feature = "single-precision"))]
#[inline]
fn sep_obb_axes1(
    r: &[[Real; 3]; 3],
    ar: &[[Real; 3]; 3],
    t1: &[Real; 3],
    aabb1: &[Real; 6],
    aabb2: &[Real; 6],
    margin: Real,
    _mask1: u8,
) -> bool {
    for i in 0..3 {
        let rc2 = (r[i][0] * aabb2[0] + r[i][1] * aabb2[1]) + r[i][2] * aabb2[2];
        let dist = (t1[i] + rc2) - aabb1[i];
        let rs2 = (ar[i][0] * aabb2[3] + ar[i][1] * aabb2[4]) + ar[i][2] * aabb2[5];
        if (aabb1[3 + i] + rs2) + margin < dist.abs() {
            return true;
        }
    }
    false
}

#[cfg(feature = "single-precision")]
#[inline]
fn sep_obb_axes2(
    r: &[[Real; 3]; 3],
    ar: &[[Real; 3]; 3],
    t2: &[Real; 3],
    aabb1: &[Real; 6],
    aabb2: &[Real; 6],
    margin: Real,
    mask2: u8,
) -> bool {
    if mask2 != 0 {
        for i in 0..3 {
            if (mask2 & (1 << i)) != 0 {
                continue;
            }
            let rtc1 = (r[0][i] * aabb1[0] + r[1][i] * aabb1[1]) + r[2][i] * aabb1[2];
            let rs1 = (ar[0][i] * aabb1[3] + ar[1][i] * aabb1[4]) + ar[2][i] * aabb1[5];
            if sep_plane_axis(rtc1 - t2[i], aabb2[i], aabb2[3 + i], rs1 + margin) {
                return true;
            }
        }
        return false;
    }
    for i in 0..3 {
        let rtc1 = (r[0][i] * aabb1[0] + r[1][i] * aabb1[1]) + r[2][i] * aabb1[2];
        let dist = (t2[i] - rtc1) + aabb2[i];
        let rs1 = (ar[0][i] * aabb1[3] + ar[1][i] * aabb1[4]) + ar[2][i] * aabb1[5];
        if (aabb2[3 + i] + rs1) + margin < dist.abs() {
            return true;
        }
    }
    false
}

#[cfg(not(feature = "single-precision"))]
#[inline]
fn sep_obb_axes2(
    r: &[[Real; 3]; 3],
    ar: &[[Real; 3]; 3],
    t2: &[Real; 3],
    aabb1: &[Real; 6],
    aabb2: &[Real; 6],
    margin: Real,
    _mask2: u8,
) -> bool {
    for i in 0..3 {
        let rtc1 = (r[0][i] * aabb1[0] + r[1][i] * aabb1[1]) + r[2][i] * aabb1[2];
        let dist = (t2[i] - rtc1) + aabb2[i];
        let rs1 = (ar[0][i] * aabb1[3] + ar[1][i] * aabb1[4]) + ar[2][i] * aabb1[5];
        if (aabb2[3 + i] + rs1) + margin < dist.abs() {
            return true;
        }
    }
    false
}

#[inline]
fn collide_obb_frame(aabb1: &[Real; 6], aabb2: &[Real; 6], margin: Real, f: &ObbFrame) -> bool {
    let mask1 = inf_mask_aabb(aabb1);
    let mask2 = inf_mask_aabb(aabb2);
    if mask1 == 7 || mask2 == 7 {
        return true;
    }
    if mask2 == 0 && sep_obb_axes1(&f.r, &f.ar, &f.t1, aabb1, aabb2, margin, mask1) {
        return false;
    }
    !(mask1 == 0 && sep_obb_axes2(&f.r, &f.ar, &f.t2, aabb1, aabb2, margin, mask2))
}

#[inline]
fn collide_obb_leaf(
    aabb1: &[Real; 6],
    aabb2: &[Real; 6],
    xpos1: &[Real; 3],
    xmat1: &[Real; 9],
    xpos2: &[Real; 3],
    xmat2: &[Real; 9],
    margin: Real,
    cached_frame: Option<&ObbFrame>,
) -> bool {
    let mask1 = inf_mask_aabb(aabb1);
    let mask2 = inf_mask_aabb(aabb2);
    if mask1 == 7 || mask2 == 7 || (mask1 != 0 && mask2 != 0) {
        return true;
    }

    let local;
    let f = if let Some(cf) = cached_frame {
        cf
    } else {
        let mut tmp = ObbFrame::default();
        for i in 0..3 {
            for j in 0..3 {
                tmp.r[i][j] = (xmat1[i] * xmat2[j] + xmat1[3 + i] * xmat2[3 + j])
                    + xmat1[6 + i] * xmat2[6 + j];
                tmp.ar[i][j] = tmp.r[i][j].abs();
            }
        }
        local = tmp;
        &local
    };

    let dp = [
        xpos2[0] - xpos1[0],
        xpos2[1] - xpos1[1],
        xpos2[2] - xpos1[2],
    ];

    if mask2 == 0 {
        let t1 = mul_mat_t_vec3(xmat1, &dp);
        if sep_obb_axes1(&f.r, &f.ar, &t1, aabb1, aabb2, margin, mask1) {
            return false;
        }
    }
    if mask1 == 0 {
        let t2 = mul_mat_t_vec3(xmat2, &dp);
        if sep_obb_axes2(&f.r, &f.ar, &t2, aabb1, aabb2, margin, mask2) {
            return false;
        }
    }
    true
}

#[inline]
fn collide_obb_aabb(
    aabb1: &[Real; 6],
    xpos1: &[Real; 3],
    xmat1: &[Real; 9],
    aabb2: &[Real; 6],
    margin: Real,
) -> bool {
    let mask1 = inf_mask_aabb(aabb1);
    let mask2 = inf_mask_aabb(aabb2);
    if mask1 == 7 || mask2 == 7 || (mask1 != 0 && mask2 != 0) {
        return true;
    }

    if mask2 == 0 {
        let dp = [
            aabb2[0] - xpos1[0],
            aabb2[1] - xpos1[1],
            aabb2[2] - xpos1[2],
        ];
        #[cfg(feature = "single-precision")]
        if mask1 != 0 {
            for i in 0..3 {
                if (mask1 & (1 << i)) != 0 {
                    continue;
                }
                let (m0, m1, m2) = (xmat1[i], xmat1[3 + i], xmat1[6 + i]);
                let p2 = (m0 * dp[0] + m1 * dp[1]) + m2 * dp[2];
                let rs2 = (m0.abs() * aabb2[3] + m1.abs() * aabb2[4]) + m2.abs() * aabb2[5];
                if sep_plane_axis(p2, aabb1[i], aabb1[3 + i], rs2 + margin) {
                    return false;
                }
            }
        } else {
            for i in 0..3 {
                let (m0, m1, m2) = (xmat1[i], xmat1[3 + i], xmat1[6 + i]);
                let dist = ((m0 * dp[0] + m1 * dp[1]) + m2 * dp[2]) - aabb1[i];
                let rs2 = (m0.abs() * aabb2[3] + m1.abs() * aabb2[4]) + m2.abs() * aabb2[5];
                if (aabb1[3 + i] + rs2) + margin < dist.abs() {
                    return false;
                }
            }
        }

        #[cfg(not(feature = "single-precision"))]
        for i in 0..3 {
            let (m0, m1, m2) = (xmat1[i], xmat1[3 + i], xmat1[6 + i]);
            let dist = ((m0 * dp[0] + m1 * dp[1]) + m2 * dp[2]) - aabb1[i];
            let rs2 = (m0.abs() * aabb2[3] + m1.abs() * aabb2[4]) + m2.abs() * aabb2[5];
            if (aabb1[3 + i] + rs2) + margin < dist.abs() {
                return false;
            }
        }
    }

    if mask1 == 0 {
        #[cfg(feature = "single-precision")]
        if mask2 != 0 {
            for i in 0..3 {
                if (mask2 & (1 << i)) != 0 {
                    continue;
                }
                let row = &xmat1[3 * i..3 * i + 3];
                let wc1 = ((xpos1[i] + row[0] * aabb1[0]) + row[1] * aabb1[1]) + row[2] * aabb1[2];
                let rs1 =
                    (row[0].abs() * aabb1[3] + row[1].abs() * aabb1[4]) + row[2].abs() * aabb1[5];
                if sep_plane_axis(wc1, aabb2[i], aabb2[3 + i], rs1 + margin) {
                    return false;
                }
            }
        } else {
            for i in 0..3 {
                let row = &xmat1[3 * i..3 * i + 3];
                let wc1 = ((xpos1[i] + row[0] * aabb1[0]) + row[1] * aabb1[1]) + row[2] * aabb1[2];
                let rs1 =
                    (row[0].abs() * aabb1[3] + row[1].abs() * aabb1[4]) + row[2].abs() * aabb1[5];
                if (aabb2[3 + i] + rs1) + margin < (aabb2[i] - wc1).abs() {
                    return false;
                }
            }
        }

        #[cfg(not(feature = "single-precision"))]
        for i in 0..3 {
            let row = &xmat1[3 * i..3 * i + 3];
            let wc1 = ((xpos1[i] + row[0] * aabb1[0]) + row[1] * aabb1[1]) + row[2] * aabb1[2];
            let rs1 = (row[0].abs() * aabb1[3] + row[1].abs() * aabb1[4]) + row[2].abs() * aabb1[5];
            if (aabb2[3 + i] + rs1) + margin < (aabb2[i] - wc1).abs() {
                return false;
            }
        }
    }

    true
}

/// Test two oriented bounding boxes (`[center(3), half_size(3)]` in frames `(xpos1, xmat1)` and
/// `(xpos2, xmat2)`) for overlap along their six face-normal axes (`mj_collideOBB`).
///
/// Caches the relative rotation `R = R1^T * R2` (`product[0..9]`), `|R|` (`product[9..18]`), and
/// relative frame translations `t1`, `t2` (`offset[0..6]`) on the first call when `*initialize` is
/// `true`, clearing `*initialize = false` for subsequent reuse across a BVH pair.
pub fn collide_obb(
    aabb1: &[Real; 6],
    aabb2: &[Real; 6],
    xpos1: &[Real; 3],
    xmat1: &[Real; 9],
    xpos2: &[Real; 3],
    xmat2: &[Real; 9],
    margin: Real,
    product: &mut [Real; 36],
    offset: &mut [Real; 12],
    initialize: &mut bool,
) -> bool {
    let f = if *initialize {
        let frame = init_obb_frame(Some(xpos1), Some(xmat1), Some(xpos2), Some(xmat2));
        for i in 0..3 {
            product[3 * i..3 * i + 3].copy_from_slice(&frame.r[i]);
            product[9 + 3 * i..12 + 3 * i].copy_from_slice(&frame.ar[i]);
        }
        offset[0..3].copy_from_slice(&frame.t1);
        offset[3..6].copy_from_slice(&frame.t2);
        *initialize = false;
        frame
    } else {
        let mut frame = ObbFrame::default();
        for i in 0..3 {
            frame.r[i].copy_from_slice(&product[3 * i..3 * i + 3]);
            frame.ar[i].copy_from_slice(&product[9 + 3 * i..12 + 3 * i]);
        }
        frame.t1.copy_from_slice(&offset[0..3]);
        frame.t2.copy_from_slice(&offset[3..6]);
        frame
    };

    collide_obb_frame(aabb1, aabb2, margin, &f)
}

// ------------------------------ Dual-tree BVH midphase traversal ------------------------------

/// Dual-tree traversal stack entry (`mjCollisionTree`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CollisionTreeNode {
    node1: usize,
    node2: usize,
}

#[inline]
fn body_matches_inertia_rot(model: &MjModel, b: usize) -> bool {
    b == 0
        || model.body_sameframe[b] == (SameFrame::Body as u8)
        || model.body_sameframe[b] == (SameFrame::BodyRot as u8)
}

#[inline]
fn geom_matches_inertia_rot(model: &MjModel, g: usize, body_same_rot: bool) -> bool {
    let gsf = model.geom_sameframe[g];
    gsf == (SameFrame::Inertia as u8)
        || gsf == (SameFrame::InertiaRot as u8)
        || (body_same_rot && (gsf == (SameFrame::Body as u8) || gsf == (SameFrame::BodyRot as u8)))
}

#[inline]
fn body_max_gap(model: &MjModel, b: usize) -> Real {
    let num = idx(model.body_geomnum[b]);
    if num == 0 {
        return 0.0;
    }
    let start = idx(model.body_geomadr[b]);
    let mut gap: Real = 0.0;
    for g in start..start + num {
        gap = mju_max(gap, model.geom_gap[g]);
    }
    gap
}

#[inline]
fn read_bvh_aabb(
    model: &MjModel,
    data: &MjData,
    is_body: bool,
    bvhadr: usize,
    nbvhstatic: usize,
    node: usize,
) -> [Real; 6] {
    if is_body {
        slice6(&model.bvh_aabb, 6 * (bvhadr + node))
    } else {
        slice6(&data.bvh_aabb_dyn, 6 * ((bvhadr - nbvhstatic) + node))
    }
}

/// Dual-tree BVH traversal between two `bodyflex` trees (`mj_collideTree`).
fn collide_tree(
    model: &MjModel,
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    bf1: usize,
    bf2: usize,
    merged: bool,
    startadr: usize,
    pairadr: usize,
    group: i32,
    shared_stack: Option<(&mut [CollisionTreeNode], usize)>,
    local_stack_buf: &mut Vec<CollisionTreeNode>,
    pair_sort_buf: &mut Vec<MjcPair>,
) {
    let nbody = mjsize_usize(model.nbody);
    let nbvhstatic = mjsize_usize(model.nbvhstatic);
    let isbody1 = bf1 < nbody;
    let isbody2 = bf2 < nbody;

    assert!(
        isbody1 || !isbody2,
        "BVH flex:body pair, expected body:flex ordering"
    );

    let f1 = if isbody1 { 0 } else { bf1 - nbody };
    let f2 = if isbody2 { 0 } else { bf2 - nbody };
    let geomadr1_i32 = if isbody1 { model.body_geomadr[bf1] } else { -1 };
    let mark_active = model.vis.global.bvactive != 0;
    let has_filter = model.callbacks.contact_filter.is_some();
    let bvhadr1 = if isbody1 {
        idx(model.body_bvhadr[bf1])
    } else {
        idx(model.flex_bvhadr[f1])
    };
    let bvhadr2 = if isbody2 {
        idx(model.body_bvhadr[bf2])
    } else {
        idx(model.flex_bvhadr[f2])
    };
    let body1_same_rot = isbody1 && body_matches_inertia_rot(model, bf1);
    let body2_same_rot = isbody2 && body_matches_inertia_rot(model, bf2);

    let mid_margin = if isbody1 && isbody2 {
        if model_enabled(model, EnableFlags::OVERRIDE) {
            (model.opt.o_margin + body_max_gap(model, bf1)) + body_max_gap(model, bf2)
        } else {
            model.body_margin[bf1] + model.body_margin[bf2]
        }
    } else if isbody1 {
        if model_enabled(model, EnableFlags::OVERRIDE) {
            (model.opt.o_margin + body_max_gap(model, bf1)) + model.flex_gap[f2]
        } else {
            (model.body_margin[bf1] + model.flex_margin[f2]) + model.flex_gap[f2]
        }
    } else if bf1 != bf2 {
        (assign_margin(model, model.flex_margin[f1] + model.flex_margin[f2]) + model.flex_gap[f1])
            + model.flex_gap[f2]
    } else {
        0.0
    };

    let mut frame = ObbFrame::default();
    let mut frame_init = false;

    let (local_mark, stack, max_stack): (Option<_>, &mut [CollisionTreeNode], usize) =
        if let Some((stk, cap)) = shared_stack {
            (None, stk, cap)
        } else {
            let mark = data.arena.mark_stack();
            let cap1 = if isbody1 {
                idx(model.body_bvhnum[bf1])
            } else {
                idx(model.flex_bvhnum[f1])
            };
            let cap2 = if isbody2 {
                idx(model.body_bvhnum[bf2])
            } else {
                idx(model.flex_bvhnum[f2])
            };
            let cap = cap1 + cap2;
            // Match C `sizeof(mjCollisionTree) == 8, _Alignof == 4`.
            stack_alloc_typed::<[i32; 2]>(&mut data.arena, cap);
            reuse_zero(local_stack_buf, cap.max(1));
            (Some(mark), local_stack_buf.as_mut_slice(), cap)
        };

    let mut nstack = 1_usize;
    stack[0] = CollisionTreeNode { node1: 0, node2: 0 };
    let start_pair = arena.len();

    // For body:flex, emit plane and SDF pairs once up front outside the BVH loop.
    if isbody1 && !isbody2 {
        let gnum = idx(model.body_geomnum[bf1]);
        if gnum > 0 {
            let gstart = idx(geomadr1_i32);
            if model.body_dofnum[idx(model.body_weldid[bf1])] == 0 {
                for g in gstart..gstart + gnum {
                    if model.geom_type[g] == (GeomType::Plane as i32)
                        && !filter_geom_flex(model, g, f2)
                        && !continuous::ipc_owns_flex_geom(model, f2, g)
                    {
                        push_geom_flex(
                            data,
                            arena,
                            g,
                            f2,
                            geom_group(group, to_i32(g), geomadr1_i32),
                        );
                    }
                }
            }
            for g in gstart..gstart + gnum {
                if model.geom_type[g] == (GeomType::Sdf as i32)
                    && (model.flex_dim[f2] == 2 || model.flex_dim[f2] == 3)
                    && !filter_geom_flex(model, g, f2)
                {
                    push_geom_flex(
                        data,
                        arena,
                        g,
                        f2,
                        geom_group(group, to_i32(g), geomadr1_i32),
                    );
                }
            }
        }
    }

    while nstack > 0 {
        nstack -= 1;
        let node1 = stack[nstack].node1;
        let node2 = stack[nstack].node2;
        let c1_0 = model.bvh_child[2 * (bvhadr1 + node1)];
        let c1_1 = model.bvh_child[2 * (bvhadr1 + node1) + 1];
        let c2_0 = model.bvh_child[2 * (bvhadr2 + node2)];
        let c2_1 = model.bvh_child[2 * (bvhadr2 + node2) + 1];
        let isleaf1 = c1_0 < 0 && c1_1 < 0;
        let isleaf2 = c2_0 < 0 && c2_1 < 0;

        let nodeid1 = if isleaf1 {
            let nid = model.bvh_nodeid[bvhadr1 + node1];
            assert!(nid >= 0, "BVH leaf has invalid node id");
            idx(nid)
        } else {
            0
        };
        let nodeid2 = if isleaf2 {
            let nid = model.bvh_nodeid[bvhadr2 + node2];
            assert!(nid >= 0, "BVH leaf has invalid node id");
            idx(nid)
        } else {
            0
        };

        if isbody1 && isbody2 {
            if isleaf1 && isleaf2 {
                if merged && is_pair_merged(model, nodeid1, nodeid2, startadr, pairadr) {
                    continue;
                }
                if !has_filter && filter_geom_pair(model, nodeid1, nodeid2) {
                    continue;
                }
                let gt1 = model.geom_type[nodeid1];
                let gt2 = model.geom_type[nodeid2];
                let type1 = gt1.min(gt2);
                let type2 = gt1.max(gt2);
                if !has_collision_func(type1, type2) {
                    continue;
                }

                let margin = assign_margin(
                    model,
                    model.geom_margin[nodeid1] + model.geom_margin[nodeid2],
                );
                let gap = model.geom_gap[nodeid1] + model.geom_gap[nodeid2];
                let bound = margin + gap;
                if !filter_sphere_static(model, data, nodeid1, nodeid2, bound) {
                    let skip_obb = bound >= 0.0
                        && ((gt1 == (GeomType::Sphere as i32)
                            && gt2 == (GeomType::Sphere as i32)
                            && model.geom_rbound[nodeid1] > 0.0
                            && model.geom_rbound[nodeid2] > 0.0)
                            || (gt1 == (GeomType::Plane as i32)
                                && gt2 == (GeomType::Sphere as i32)
                                && model.geom_rbound[nodeid2] > 0.0)
                            || (gt2 == (GeomType::Plane as i32)
                                && gt1 == (GeomType::Sphere as i32)
                                && model.geom_rbound[nodeid1] > 0.0));
                    let hit = skip_obb || {
                        let leaf_frame = (frame_init
                            && geom_matches_inertia_rot(model, nodeid1, body1_same_rot)
                            && geom_matches_inertia_rot(model, nodeid2, body2_same_rot))
                        .then_some(&frame);
                        let gaabb1 = slice6(&model.geom_aabb, 6 * nodeid1);
                        let gaabb2 = slice6(&model.geom_aabb, 6 * nodeid2);
                        let gxpos1 = slice3(&data.geom_xpos, 3 * nodeid1);
                        let gxmat1 = slice9(&data.geom_xmat, 9 * nodeid1);
                        let gxpos2 = slice3(&data.geom_xpos, 3 * nodeid2);
                        let gxmat2 = slice9(&data.geom_xmat, 9 * nodeid2);
                        collide_obb_leaf(
                            &gaabb1, &gaabb2, &gxpos1, &gxmat1, &gxpos2, &gxmat2, bound, leaf_frame,
                        )
                    };

                    if hit {
                        if !has_filter || keep_by_contact_filter(model, data, nodeid1, nodeid2) {
                            push_geom_geom(model, data, arena, nodeid1, nodeid2, -1);
                        }
                        if mark_active {
                            data.bvh_active[bvhadr1 + node1] = true;
                            data.bvh_active[bvhadr2 + node2] = true;
                        }
                    }
                }
                continue;
            }

            if !has_filter
                && ((isleaf1 && filter_geom_body(model, nodeid1, bf2))
                    || (isleaf2 && filter_geom_body(model, nodeid2, bf1)))
            {
                continue;
            }
        } else if isbody1 {
            if isleaf1
                && (filter_geom_flex(model, nodeid1, f2)
                    || (!mark_active
                        && (model.geom_type[nodeid1] == (GeomType::Plane as i32)
                            || model.geom_type[nodeid1] == (GeomType::Sdf as i32))))
            {
                continue;
            }

            if isleaf1 && isleaf2 {
                let margin =
                    assign_margin(model, model.geom_margin[nodeid1] + model.flex_margin[f2]);
                let gap = model.geom_gap[nodeid1] + model.flex_gap[f2];
                let bound = margin + gap;
                let gxpos1 = slice3(&data.geom_xpos, 3 * nodeid1);
                let bvh2_node = read_bvh_aabb(model, data, false, bvhadr2, nbvhstatic, node2);

                if !filter_sphere_box(&gxpos1, model.geom_rbound[nodeid1] + bound, &bvh2_node) {
                    let gaabb1 = slice6(&model.geom_aabb, 6 * nodeid1);
                    let gxmat1 = slice9(&data.geom_xmat, 9 * nodeid1);
                    if collide_obb_aabb(&gaabb1, &gxpos1, &gxmat1, &bvh2_node, bound) {
                        let gtype = model.geom_type[nodeid1];
                        if gtype != (GeomType::Plane as i32)
                            && gtype != (GeomType::Sdf as i32)
                            && !continuous::ipc_owns_flex_geom(model, f2, nodeid1)
                        {
                            push_geom_elem(
                                model,
                                data,
                                arena,
                                nodeid1,
                                f2,
                                nodeid2,
                                geom_group(group, to_i32(nodeid1), geomadr1_i32),
                            );
                        }
                        if mark_active {
                            data.bvh_active[bvhadr1 + node1] = true;
                            data.bvh_active[bvhadr2 + node2] = true;
                        }
                    }
                }
                continue;
            }
        } else {
            if bf1 == bf2 && node1 > node2 {
                continue;
            }

            if isleaf1 && isleaf2 {
                let margin = if bf1 == bf2 {
                    0.0
                } else {
                    (assign_margin(model, model.flex_margin[f1] + model.flex_margin[f2])
                        + model.flex_gap[f1])
                        + model.flex_gap[f2]
                };
                let eaabb1 = slice6(
                    &data.flexelem_aabb,
                    6 * (idx(model.flex_elemadr[f1]) + nodeid1),
                );
                let eaabb2 = slice6(
                    &data.flexelem_aabb,
                    6 * (idx(model.flex_elemadr[f2]) + nodeid2),
                );
                if !filter_box(&eaabb1, &eaabb2, margin) {
                    let parena_old = data.arena.parena();
                    if bf1 != bf2 {
                        push_elem_elem(data, arena, f1, nodeid1, f2, nodeid2, group);
                    } else if nodeid1 != nodeid2 {
                        push_self_elem_elem(model, data, arena, f1, nodeid1, nodeid2, group);
                    }
                    if mark_active && data.arena.parena() > parena_old {
                        data.bvh_active[bvhadr1 + node1] = true;
                        data.bvh_active[bvhadr2 + node2] = true;
                    }
                }
                continue;
            }
        }

        // Intermediate-node bounding volume test.
        let aabb1 = read_bvh_aabb(model, data, isbody1, bvhadr1, nbvhstatic, node1);
        let aabb2 = read_bvh_aabb(model, data, isbody2, bvhadr2, nbvhstatic, node2);
        if isbody1 {
            if !is_infinite_aabb(&aabb1) && !is_infinite_aabb(&aabb2) {
                if !frame_init {
                    let xipos1 = slice3(&data.xipos, 3 * bf1);
                    let ximat1 = slice9(&data.ximat, 9 * bf1);
                    let xipos2 = isbody2.then(|| slice3(&data.xipos, 3 * bf2));
                    let ximat2 = isbody2.then(|| slice9(&data.ximat, 9 * bf2));
                    frame = init_obb_frame(
                        Some(&xipos1),
                        Some(&ximat1),
                        xipos2.as_ref(),
                        ximat2.as_ref(),
                    );
                    frame_init = true;
                }
                if !collide_obb_frame(&aabb1, &aabb2, mid_margin, &frame) {
                    continue;
                }
            }
        } else if filter_box(&aabb1, &aabb2, mid_margin) {
            continue;
        }

        if mark_active {
            data.bvh_active[bvhadr1 + node1] = true;
            data.bvh_active[bvhadr2 + node2] = true;
        }

        let expand1 = if !isleaf1 && isleaf2 {
            true
        } else if isleaf1 && !isleaf2 {
            false
        } else {
            let (x1, y1, z1) = (aabb1[3], aabb1[4], aabb1[5]);
            let (x2, y2, z2) = (aabb2[3], aabb2[4], aabb2[5]);
            let surface1 = (x1 * y1 + y1 * z1) + z1 * x1;
            let surface2 = (x2 * y2 + y2 * z2) + z2 * x2;
            surface1 > surface2
        };

        let (c0, c1) = if expand1 { (c1_0, c1_1) } else { (c2_0, c2_1) };
        assert!(
            nstack + usize::from(c0 != -1) + usize::from(c1 != -1) <= max_stack,
            "BVH stack depth exceeded."
        );

        if expand1 {
            if c1_0 != -1 {
                stack[nstack] = CollisionTreeNode {
                    node1: idx(c1_0),
                    node2,
                };
                nstack += 1;
            }
            if c1_1 != -1 {
                stack[nstack] = CollisionTreeNode {
                    node1: idx(c1_1),
                    node2,
                };
                nstack += 1;
            }
        } else {
            if c2_0 != -1 {
                stack[nstack] = CollisionTreeNode {
                    node1,
                    node2: idx(c2_0),
                };
                nstack += 1;
            }
            if c2_1 != -1 {
                stack[nstack] = CollisionTreeNode {
                    node1,
                    node2: idx(c2_1),
                };
                nstack += 1;
            }
        }
    }

    let end_pair = arena.len();
    let n = end_pair - start_pair;
    if n > 1 {
        sort_tree_pairs(data, arena, start_pair, n, pair_sort_buf);
    }

    if let Some(mark) = local_mark {
        let _ = data.arena.free_stack(mark);
    }
}

// ------------------------------ Broadphase & Sweep-and-Prune (SAP) ------------------------------

#[cfg(feature = "single-precision")]
const MJ_AAMM_EPS: Real = 1e-5;

#[cfg(not(feature = "single-precision"))]
const MJ_AAMM_EPS: Real = 1e-12;

const MJ_RADIX_BUCKETS: usize = 256;
const MJ_SAP_RADIX_MIN: usize = 96;
const MJ_BF_COUNT_MIN: usize = 64;
const MJ_BF_COUNT_MAXBOUND: usize = 4096;
const MJ_BF_RADIX_MIN: usize = 128;

/// Preloaded SAP projection frame (`mjSAPFrame`).
struct SapFrame {
    frame: [Real; 9],
    c0: Vec4,
    c1: Vec4,
    c2: Vec4,
    axis_aligned: bool,
}

#[inline]
fn init_identity_sap_frame() -> SapFrame {
    SapFrame {
        frame: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        c0: v4_set(1.0, 0.0, 0.0, 0.0),
        c1: v4_set(0.0, 1.0, 0.0, 0.0),
        c2: v4_set(0.0, 0.0, 1.0, 0.0),
        axis_aligned: true,
    }
}

#[inline]
fn project_sap(sap_frame: &SapFrame, v: &[Real; 3]) -> Vec4 {
    if sap_frame.axis_aligned {
        v4_load3(v)
    } else {
        v4_lincomb3(sap_frame.c0, sap_frame.c1, sap_frame.c2, v[0], v[1], v[2])
    }
}

#[inline]
fn project_flex4(p: &[Real], f: &[Vec4; 9]) -> (Vec4, Vec4, Vec4) {
    let vx = [p[0], p[3], p[6], p[9]];
    let vy = [p[1], p[4], p[7], p[10]];
    let vz = [p[2], p[5], p[8], p[11]];
    let tx = v4_add(v4_add(v4_mul(f[0], vx), v4_mul(f[1], vy)), v4_mul(f[2], vz));
    let ty = v4_add(v4_add(v4_mul(f[3], vx), v4_mul(f[4], vy)), v4_mul(f[5], vz));
    let tz = v4_add(v4_add(v4_mul(f[6], vx), v4_mul(f[7], vy)), v4_mul(f[8], vz));
    (tx, ty, tz)
}

fn flex_aamm(aamm: &mut [Real; 6], vbase: &[Real], flex_vertnum: usize, sap_frame: &SapFrame) {
    let (mut vmin, mut vmax, mut i);
    if flex_vertnum >= 4 {
        let mut f = [v4_splat(0.0); 9];
        for k in 0..9 {
            f[k] = v4_splat(sap_frame.frame[k]);
        }
        let (mut minx, mut miny, mut minz) = project_flex4(&vbase[0..12], &f);
        let (mut maxx, mut maxy, mut maxz) = (minx, miny, minz);
        i = 4;
        while i + 4 <= flex_vertnum {
            let (tx, ty, tz) = project_flex4(&vbase[3 * i..3 * (i + 4)], &f);
            minx = v4_min(minx, tx);
            maxx = v4_max(maxx, tx);
            miny = v4_min(miny, ty);
            maxy = v4_max(maxy, ty);
            minz = v4_min(minz, tz);
            maxz = v4_max(maxz, tz);
            i += 4;
        }
        vmin = v4_set(hmin4(minx), hmin4(miny), hmin4(minz), 0.0);
        vmax = v4_set(hmax4(maxx), hmax4(maxy), hmax4(maxz), 0.0);
    } else {
        let v0 = slice3(vbase, 0);
        vmin = project_sap(sap_frame, &v0);
        vmax = vmin;
        i = 1;
    }

    while i < flex_vertnum {
        let vi = slice3(vbase, 3 * i);
        let v = project_sap(sap_frame, &vi);
        vmin = v4_min(vmin, v);
        vmax = v4_max(vmax, v);
        i += 1;
    }
    v4_store3(aamm, 0, vmin);
    v4_store3(aamm, 3, vmax);
}

#[allow(clippy::float_cmp)]
fn make_aamm(
    model: &MjModel,
    data: &MjData,
    bf: usize,
    sap_frame: &SapFrame,
) -> (Real, Real, Real, Real, Real, Real) {
    let mut aamm = [0.0 as Real; 6];
    let nbody = mjsize_usize(model.nbody);
    let is_override = model_enabled(model, EnableFlags::OVERRIDE);
    let override_margin = if is_override {
        model.opt.o_margin / 2.0
    } else {
        0.0
    };

    if bf < nbody {
        let body = bf;
        let body_geomnum = idx(model.body_geomnum[body]);
        let has_filter = model.callbacks.contact_filter.is_some();
        let speculative = speculative_enabled(model);
        let vzero = v4_splat(0.0);
        let mut vmin = vzero;
        let mut vmax = vzero;
        let mut first = true;

        if body_geomnum > 0 {
            let gstart = idx(model.body_geomadr[body]);
            for i in 0..body_geomnum {
                let geom = gstart + i;
                if !has_filter && !geom_collidable(model, geom) {
                    continue;
                }
                let mut margin = if is_override {
                    override_margin
                } else {
                    model.geom_margin[geom]
                };
                margin = mju_max(0.0, margin + model.geom_gap[geom]);

                let aabb_center = slice3(&model.geom_aabb, 6 * geom);
                let size = slice3(&model.geom_aabb, 6 * geom + 3);
                let xpos = slice3(&data.geom_xpos, 3 * geom);
                let xmat = slice9(&data.geom_xmat, 9 * geom);

                let r_half = model.geom_rbound[geom];
                let mut dx = [0.0 as Real; 3];
                let mut dw = [0.0 as Real; 3];
                let s = if speculative {
                    geom_step_sweep(model, data, geom, 0.0, Some(&mut dx), Some(&mut dw))
                } else {
                    0.0
                };
                let s_rot = if s > 0.0 { norm3(&dw) * r_half } else { 0.0 };

                let vr_cen = project_sap(sap_frame, &xpos);
                let vr_half = v4_splat(r_half);
                let centered =
                    aabb_center[0] == 0.0 && aabb_center[1] == 0.0 && aabb_center[2] == 0.0;

                let (mut vlo, mut vhi) =
                    if centered && size[0] >= r_half && size[1] >= r_half && size[2] >= r_half {
                        (v4_sub(vr_cen, vr_half), v4_add(vr_cen, vr_half))
                    } else {
                        let vaabb_cen = if centered {
                            vr_cen
                        } else {
                            let mut pos = mul_mat_vec3(&xmat, &aabb_center);
                            add_to3(&mut pos, &xpos);
                            project_sap(sap_frame, &pos)
                        };

                        let (m0, m1, m2) = if sap_frame.axis_aligned {
                            (
                                v4_set(xmat[0], xmat[3], xmat[6], 0.0),
                                v4_set(xmat[1], xmat[4], xmat[7], 0.0),
                                v4_set(xmat[2], xmat[5], xmat[8], 0.0),
                            )
                        } else {
                            let (c0, c1, c2) = (sap_frame.c0, sap_frame.c1, sap_frame.c2);
                            (
                                v4_lincomb3(c0, c1, c2, xmat[0], xmat[3], xmat[6]),
                                v4_lincomb3(c0, c1, c2, xmat[1], xmat[4], xmat[7]),
                                v4_lincomb3(c0, c1, c2, xmat[2], xmat[5], xmat[8]),
                            )
                        };

                        let mut vaabb_half = v4_lincomb3(
                            v4_abs(m0),
                            v4_abs(m1),
                            v4_abs(m2),
                            size[0],
                            size[1],
                            size[2],
                        );
                        if s > 0.0 {
                            vaabb_half = v4_add(vaabb_half, v4_splat(s_rot));
                        }

                        (
                            v4_max(v4_sub(vr_cen, vr_half), v4_sub(vaabb_cen, vaabb_half)),
                            v4_min(v4_add(vr_cen, vr_half), v4_add(vaabb_cen, vaabb_half)),
                        )
                    };

                if s > 0.0 {
                    let vd_proj = project_sap(sap_frame, &dx);
                    vlo = v4_add(vlo, v4_min(vzero, vd_proj));
                    vhi = v4_add(vhi, v4_max(vzero, vd_proj));
                }

                let vmargin = v4_splat(margin);
                vlo = v4_sub(vlo, vmargin);
                vhi = v4_add(vhi, vmargin);

                if first {
                    vmin = vlo;
                    vmax = vhi;
                    first = false;
                } else {
                    vmin = v4_min(vmin, vlo);
                    vmax = v4_max(vmax, vhi);
                }
            }
        }

        if !first {
            v4_store3(&mut aamm, 0, vmin);
            v4_store3(&mut aamm, 3, vmax);
        }
    } else {
        let f = bf - nbody;
        let flex_vertnum = idx(model.flex_vertnum[f]);
        if flex_vertnum > 0 {
            let vadr = idx(model.flex_vertadr[f]);
            flex_aamm(
                &mut aamm,
                &data.flexvert_xpos[3 * vadr..3 * (vadr + flex_vertnum)],
                flex_vertnum,
                sap_frame,
            );
        }

        let mut margin = if is_override {
            override_margin
        } else {
            model.flex_margin[f]
        };
        margin = mju_max(0.0, margin + model.flex_gap[f]);
        let pad = if let Some(box_sz) = rod_box_size(model, f) {
            mju_max(model.flex_radius[f], norm(&box_sz))
        } else {
            model.flex_radius[f]
        };
        let bound = pad + margin;
        aamm[0] -= bound;
        aamm[1] -= bound;
        aamm[2] -= bound;
        aamm[3] += bound;
        aamm[4] += bound;
        aamm[5] += bound;
    }

    for j in 0..3 {
        let alo = aamm[j].abs();
        let ahi = aamm[j + 3].abs();
        let amax = if alo > ahi { alo } else { ahi };
        let tol = MJ_AAMM_EPS * (1.0 + amax);
        aamm[j] -= tol;
        aamm[j + 3] += tol;
    }

    (aamm[0], aamm[1], aamm[2], aamm[3], aamm[4], aamm[5])
}

/// Packed pair of 16-bit unsigned `bodyflex` or element indices (`mjPacked32`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MjPacked32 {
    hi: u16,
    lo: u16,
}

#[inline]
fn add_pair(
    model: Option<&MjModel>,
    bf1: usize,
    bf2: usize,
    nbody: usize,
    npair: &mut usize,
    pair: &mut [MjPacked32],
    maxpair: usize,
) {
    if let Some(m) = model
        && !pair_collidable(m, bf1, bf2, nbody)
    {
        return;
    }
    assert!(*npair < maxpair, "broadphase buffer full");
    let (hi_u, lo_u) = if bf1 < bf2 { (bf1, bf2) } else { (bf2, bf1) };
    let hi = u16::try_from(hi_u).expect("bodyflex index fits in u16");
    let lo = u16::try_from(lo_u).expect("bodyflex index fits in u16");
    pair[*npair] = MjPacked32 { hi, lo };
    *npair += 1;
}

/// Decoded SAP endpoint (`mjtSAP` float view; 8 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SapEndpoint {
    value: f32,
    id: u32,
}

/// Encoded SAP radix-sort key (`mjtSAP` key view; 8 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SapKey {
    key: u32,
    id: u32,
}

#[inline]
fn sap_cmp(obj1: &SapEndpoint, obj2: &SapEndpoint) -> Ordering {
    if obj1.value < obj2.value {
        Ordering::Less
    } else if obj1.value > obj2.value {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

#[inline]
fn exclusive_prefix_sum(c: &mut [usize]) {
    let mut sum = 0_usize;
    for slot in c {
        let k = *slot;
        *slot = sum;
        sum += k;
    }
}

/// Map IEEE-754 `f32` to an order-preserving `u32` key (`-0.0` canonicalized to `+0.0`, `floatToRadixKey`).
#[inline]
const fn float_to_radix_key(f: f32) -> u32 {
    let mut bits = f.to_bits();
    if bits == 0x8000_0000_u32 {
        bits = 0;
    }
    let mask = 0_u32.wrapping_sub(bits >> 31) | 0x8000_0000_u32;
    bits ^ mask
}

/// Inverse of [`float_to_radix_key`] (`radixKeyToFloat`).
#[inline]
const fn radix_key_to_float(key: u32) -> f32 {
    let mask = (key >> 31).wrapping_sub(1_u32) | 0x8000_0000_u32;
    f32::from_bits(key ^ mask)
}

/// Reusable per-`MjData` scratch buffers for Sweep-and-Prune (`mj_SAP`).
#[derive(Default)]
struct SapScratch {
    sortbuf: Vec<SapEndpoint>,
    sort_tmp: Vec<SapEndpoint>,
    keys: Vec<SapKey>,
    key_buf: Vec<SapKey>,
    act_xmax: Vec<f32>,
    act_ymin: Vec<Real>,
    act_ymax: Vec<Real>,
    act_zmin: Vec<Real>,
    act_zmax: Vec<Real>,
    act_id: Vec<u32>,
}

/// Reusable per-`MjData` scratch buffers for broadphase and flex-SAP midphase.
#[derive(Default)]
struct BroadphaseScratch {
    skip_sap: Vec<bool>,
    bfid: Vec<usize>,
    active: Vec<u8>,
    aamm: Vec<Real>,
    sappair: Vec<MjPacked32>,
    packed_buf: Vec<MjPacked32>,
    cnt_lo: Vec<usize>,
    cnt_hi: Vec<usize>,
    sap: SapScratch,
}

/// Reusable per-`MjData` scratch buffers for interpolated flex cell self-collision.
#[derive(Default)]
struct FlexCellScratch {
    vert_lo: Vec<[i32; 3]>,
    vert_hi: Vec<[i32; 3]>,
    elem_cell: Vec<i32>,
    elem_lo: Vec<[i32; 3]>,
    elem_hi: Vec<[i32; 3]>,
    cell_count: Vec<usize>,
    cell_slot: Vec<i32>,
    cell_offset: Vec<usize>,
    cell_cursor: Vec<usize>,
    cell_coord: Vec<[i32; 3]>,
    cell_lo: Vec<[i32; 3]>,
    cell_hi: Vec<[i32; 3]>,
    cell_min: Vec<[Real; 3]>,
    cell_max: Vec<[Real; 3]>,
    cell_aabb: Vec<[Real; 6]>,
    cell_elems: Vec<usize>,
}

/// Reusable per-`MjData` scratch buffers for narrowphase contact buffers and group pruning.
#[derive(Default)]
struct NarrowphaseScratch {
    nconbuffer: Vec<usize>,
    conbuffer: Vec<MjPreContact>,
    flexbuffer: Vec<i32>,
    selected: Vec<bool>,
    min_dist: Vec<Real>,
}

/// Top-level per-`MjData` collision driver scratch stored in `SLOT_COLLISION`.
#[derive(Default)]
struct DriverScratch {
    broadphasepair: Vec<MjPacked32>,
    bp: BroadphaseScratch,
    pairs: Vec<MjcPair>,
    body_stack: Vec<CollisionTreeNode>,
    local_tree_stack: Vec<CollisionTreeNode>,
    pair_sort_buf: Vec<MjcPair>,
    elid: Vec<usize>,
    flex_cell: FlexCellScratch,
    np: NarrowphaseScratch,
}

/// Stable 4-pass 8-bit LSD radix sort for SAP endpoints (`sapRadixSort`).
fn sap_radix_sort(
    sortbuf: &mut [SapEndpoint],
    x_min: &[Real],
    n: usize,
    keys: &mut Vec<SapKey>,
    buf: &mut Vec<SapKey>,
) {
    let mut cnt = [[0_usize; MJ_RADIX_BUCKETS]; 4];
    reuse_zero(keys, n);
    reuse_zero(buf, n);

    for i in 0..n {
        let key = float_to_radix_key(real_to_f32(x_min[i]));
        #[allow(clippy::cast_possible_truncation)]
        {
            keys[i] = SapKey { key, id: i as u32 };
        }
        cnt[0][(key & 0xFF) as usize] += 1;
        cnt[1][((key >> 8) & 0xFF) as usize] += 1;
        cnt[2][((key >> 16) & 0xFF) as usize] += 1;
        cnt[3][(key >> 24) as usize] += 1;
    }

    let mut last_pass: Option<usize> = None;
    let k0 = keys[0].key;
    for pass in 0..4 {
        if cnt[pass][((k0 >> (8 * pass)) & 0xFF) as usize] < n {
            last_pass = Some(pass);
        }
    }

    let Some(final_pass) = last_pass else {
        let val = radix_key_to_float(k0);
        for i in 0..n {
            sortbuf[i] = SapEndpoint {
                value: val,
                id: keys[i].id,
            };
        }
        return;
    };

    let mut src_is_keys = true;
    for pass in 0..4 {
        let shift = 8 * pass;
        if cnt[pass][((k0 >> shift) & 0xFF) as usize] == n {
            continue;
        }
        exclusive_prefix_sum(&mut cnt[pass]);
        let c = &mut cnt[pass];

        if pass == final_pass {
            let src = if src_is_keys {
                keys.as_slice()
            } else {
                buf.as_slice()
            };
            for item in src.iter().take(n) {
                let bucket = ((item.key >> shift) & 0xFF) as usize;
                let dst_idx = c[bucket];
                c[bucket] += 1;
                sortbuf[dst_idx] = SapEndpoint {
                    value: radix_key_to_float(item.key),
                    id: item.id,
                };
            }
            return;
        }

        if src_is_keys {
            for item in keys.iter().take(n) {
                let bucket = ((item.key >> shift) & 0xFF) as usize;
                let dst_idx = c[bucket];
                c[bucket] += 1;
                buf[dst_idx] = *item;
            }
        } else {
            for item in buf.iter().take(n) {
                let bucket = ((item.key >> shift) & 0xFF) as usize;
                let dst_idx = c[bucket];
                c[bucket] += 1;
                keys[dst_idx] = *item;
            }
        }
        src_is_keys = !src_is_keys;
    }
}

#[inline]
fn sap_finish_ordered(pair: &mut [MjPacked32], start: usize, end: usize, id2: u16) {
    for k in (start + 1)..end {
        let tmp = pair[k];
        let mut p = k;
        while p > start && pair[p - 1].hi > tmp.hi {
            pair[p] = pair[p - 1];
            p -= 1;
        }
        pair[p] = tmp;
    }
    for item in &mut pair[start..end] {
        item.hi = item.lo;
        item.lo = id2;
    }
}

#[inline]
fn sap_swap_remove(
    act_xmax: &mut [f32],
    act_ymin: &mut [Real],
    act_ymax: &mut [Real],
    act_zmin: &mut [Real],
    act_zmax: &mut [Real],
    act_id: &mut [u32],
    idx_slot: usize,
    last: usize,
) {
    if idx_slot < last {
        act_xmax[idx_slot] = act_xmax[last];
        act_ymin[idx_slot] = act_ymin[last];
        act_ymax[idx_slot] = act_ymax[last];
        act_zmin[idx_slot] = act_zmin[last];
        act_zmax[idx_slot] = act_zmax[last];
        act_id[idx_slot] = act_id[last];
    }
}

/// Column-major Sweep-and-Prune (`mj_SAP`).
///
/// Returns `None` on invalid inputs, or `Some(count)` (`count == maxpair + 1` on pair buffer overflow).
fn mj_sap(
    data: &mut MjData,
    aamm: &[Real],
    active: Option<&[u8]>,
    n: usize,
    axis_x: usize,
    ordered: bool,
    pair: &mut [MjPacked32],
    maxpair: usize,
    sap_sc: &mut SapScratch,
) -> Option<usize> {
    if n >= 0x1_0000 || axis_x > 2 || maxpair < 1 {
        return None;
    }
    if n < 2 {
        return Some(0);
    }

    let stack_mark = data.arena.mark_stack();
    let x_min = &aamm[n * axis_x..n * (axis_x + 1)];
    let x_max = &aamm[n * (axis_x + 3)..n * (axis_x + 4)];

    stack_alloc_typed::<SapEndpoint>(&mut data.arena, n);
    reuse_zero(&mut sap_sc.sortbuf, n);
    {
        let inner_mark = data.arena.mark_stack();
        stack_alloc_typed::<SapEndpoint>(&mut data.arena, n);
        if n >= MJ_SAP_RADIX_MIN {
            sap_radix_sort(
                &mut sap_sc.sortbuf,
                x_min,
                n,
                &mut sap_sc.keys,
                &mut sap_sc.key_buf,
            );
        } else {
            for i in 0..n {
                #[allow(clippy::cast_possible_truncation)]
                {
                    sap_sc.sortbuf[i] = SapEndpoint {
                        value: real_to_f32(x_min[i]),
                        id: i as u32,
                    };
                }
            }
            reuse_zero(&mut sap_sc.sort_tmp, n);
            mj_sort(&mut sap_sc.sortbuf, &mut sap_sc.sort_tmp, sap_cmp);
        }
        let _ = data.arena.free_stack(inner_mark);
    }

    let (axis_y, axis_z) = match axis_x {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let y_min = &aamm[n * axis_y..n * (axis_y + 1)];
    let y_max = &aamm[n * (axis_y + 3)..n * (axis_y + 4)];
    let z_min = &aamm[n * axis_z..n * (axis_z + 1)];
    let z_max = &aamm[n * (axis_z + 3)..n * (axis_z + 4)];

    stack_alloc_typed::<f32>(&mut data.arena, n);
    stack_alloc_typed::<Real>(&mut data.arena, n);
    stack_alloc_typed::<Real>(&mut data.arena, n);
    stack_alloc_typed::<Real>(&mut data.arena, n);
    stack_alloc_typed::<Real>(&mut data.arena, n);
    stack_alloc_typed::<u32>(&mut data.arena, n);

    reuse_zero(&mut sap_sc.act_xmax, n);
    reuse_zero(&mut sap_sc.act_ymin, n);
    reuse_zero(&mut sap_sc.act_ymax, n);
    reuse_zero(&mut sap_sc.act_zmin, n);
    reuse_zero(&mut sap_sc.act_zmax, n);
    reuse_zero(&mut sap_sc.act_id, n);
    let sortbuf = &sap_sc.sortbuf;
    let act_xmax = sap_sc.act_xmax.as_mut_slice();
    let act_ymin = sap_sc.act_ymin.as_mut_slice();
    let act_ymax = sap_sc.act_ymax.as_mut_slice();
    let act_zmin = sap_sc.act_zmin.as_mut_slice();
    let act_zmax = sap_sc.act_zmax.as_mut_slice();
    let act_id = sap_sc.act_id.as_mut_slice();
    let keep_order = ordered && active.is_none();

    let mut cnt = 0_usize;
    let mut npair = 0_usize;

    for i in 0..n {
        let x2_min = sortbuf[i].value;
        let id2 = sortbuf[i].id as usize;
        #[allow(clippy::cast_possible_truncation)]
        let id2_u16 = id2 as u16;
        let x2_max = real_to_f32(x_max[id2]);
        if x2_max < x2_min {
            continue;
        }

        let passive2 = if active.is_some_and(|act| act[id2] == 0) {
            0x1_0000_u32
        } else {
            0_u32
        };
        let npair0 = npair;
        let y2_min = y_min[id2];
        let y2_max = y_max[id2];
        let z2_min = z_min[id2];
        let z2_max = z_max[id2];

        let mut j = 0_usize;
        while j + 4 <= cnt {
            let mut exp_mask = 0_u32;
            for lane in 0..4 {
                if act_xmax[j + lane] < x2_min {
                    exp_mask |= 1_u32 << lane;
                }
            }
            if exp_mask != 0 {
                let k = j + (exp_mask.trailing_zeros() as usize);
                cnt -= 1;
                sap_swap_remove(
                    act_xmax, act_ymin, act_ymax, act_zmin, act_zmax, act_id, k, cnt,
                );
                continue;
            }

            for lane in 0..4 {
                let slot = j + lane;
                let sep_y = act_ymin[slot] > y2_max || y2_min > act_ymax[slot];
                let sep_z = act_zmin[slot] > z2_max || z2_min > act_zmax[slot];
                if !(sep_y || sep_z) {
                    let raw = act_id[slot];
                    if passive2 != 0 && (raw & 0x1_0000_u32) != 0 {
                        continue;
                    }
                    if npair >= maxpair {
                        if keep_order {
                            sap_finish_ordered(pair, npair0, npair, id2_u16);
                        }
                        let _ = data.arena.free_stack(stack_mark);
                        return Some(maxpair + 1);
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        pair[npair] = if keep_order {
                            MjPacked32 {
                                hi: (raw >> 16) as u16,
                                lo: (raw & 0xFFFF_u32) as u16,
                            }
                        } else {
                            MjPacked32 {
                                hi: (raw & 0xFFFF_u32) as u16,
                                lo: id2_u16,
                            }
                        };
                    }
                    npair += 1;
                }
            }
            j += 4;
        }

        while j < cnt {
            if act_xmax[j] < x2_min {
                cnt -= 1;
                sap_swap_remove(
                    act_xmax, act_ymin, act_ymax, act_zmin, act_zmax, act_id, j, cnt,
                );
                continue;
            }

            let raw = act_id[j];
            let both_passive = passive2 != 0 && (raw & 0x1_0000_u32) != 0;
            let yz_disjoint = act_ymin[j] > y2_max
                || y2_min > act_ymax[j]
                || act_zmin[j] > z2_max
                || z2_min > act_zmax[j];
            if !both_passive && !yz_disjoint {
                if npair >= maxpair {
                    if keep_order {
                        sap_finish_ordered(pair, npair0, npair, id2_u16);
                    }
                    let _ = data.arena.free_stack(stack_mark);
                    return Some(maxpair + 1);
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    pair[npair] = if keep_order {
                        MjPacked32 {
                            hi: (raw >> 16) as u16,
                            lo: (raw & 0xFFFF_u32) as u16,
                        }
                    } else {
                        MjPacked32 {
                            hi: (raw & 0xFFFF_u32) as u16,
                            lo: id2_u16,
                        }
                    };
                }
                npair += 1;
            }
            j += 1;
        }

        if keep_order && npair > npair0 {
            sap_finish_ordered(pair, npair0, npair, id2_u16);
        }

        act_xmax[cnt] = x2_max;
        act_ymin[cnt] = y2_min;
        act_ymax[cnt] = y2_max;
        act_zmin[cnt] = z_min[id2];
        act_zmax[cnt] = z_max[id2];
        #[allow(clippy::cast_possible_truncation)]
        let tag = if keep_order {
            (i as u32) << 16
        } else {
            passive2
        };
        act_id[cnt] = u32::from(id2_u16) | tag;
        cnt += 1;
    }

    let _ = data.arena.free_stack(stack_mark);
    Some(npair)
}

fn run_sap(
    data: &mut MjData,
    aamm: &[Real],
    active: Option<&[u8]>,
    n: usize,
    axis: usize,
    ordered: bool,
    pair: &mut [MjPacked32],
    maxpair: usize,
    sap_sc: &mut SapScratch,
) -> usize {
    let mut npair =
        mj_sap(data, aamm, active, n, axis, ordered, pair, maxpair, sap_sc).expect("SAP failed");
    if npair > maxpair {
        warning(data, WarningType::ContactFull, to_i32(maxpair));
        npair = maxpair;
    }
    npair
}

/// Shifted single-pass 3D covariance accumulator (`mjCovAccum`).
#[derive(Clone, Copy, Debug, Default)]
struct CovAccum {
    p0: [Real; 3],
    sum: [Real; 3],
    s: [Real; 6],
    cnt: usize,
}

#[inline]
fn add_shifted_cov(acc: &mut CovAccum, p: &[Real; 3]) {
    if acc.cnt == 0 {
        acc.p0 = *p;
    } else {
        let dx = p[0] - acc.p0[0];
        let dy = p[1] - acc.p0[1];
        let dz = p[2] - acc.p0[2];
        acc.sum[0] += dx;
        acc.sum[1] += dy;
        acc.sum[2] += dz;
        acc.s[0] += dx * dx;
        acc.s[1] += dx * dy;
        acc.s[2] += dx * dz;
        acc.s[3] += dy * dy;
        acc.s[4] += dy * dz;
        acc.s[5] += dz * dz;
    }
    acc.cnt += 1;
}

#[inline]
fn mul_sym3_vec(res: &mut [Real; 3], sym: &[Real; 6], v: &[Real; 3]) {
    let r0 = (sym[0] * v[0] + sym[1] * v[1]) + sym[2] * v[2];
    let r1 = (sym[1] * v[0] + sym[3] * v[1]) + sym[4] * v[2];
    let r2 = (sym[2] * v[0] + sym[4] * v[1]) + sym[5] * v[2];
    *res = [r0, r1, r2];
}

/// Build a covariance-aligned orthonormal SAP frame via shifted single-pass covariance and power
/// iteration (`makeSAPFrame`); returns `(sap_frame, Some(primary_axis))`, or `None` when no points exist.
fn make_sap_frame(model: &MjModel, data: &MjData, has_filter: bool) -> Option<(SapFrame, usize)> {
    let ngeom = mjsize_usize(model.ngeom);
    let nflex = mjsize_usize(model.nflex);
    let mut acc = CovAccum::default();

    for i in 0..ngeom {
        if model.geom_bodyid[i] != 0 && (has_filter || geom_collidable(model, i)) {
            let p = slice3(&data.geom_xpos, 3 * i);
            add_shifted_cov(&mut acc, &p);
        }
    }

    for f in 0..nflex {
        if !flex_collidable(model, f) {
            continue;
        }
        let vstart = idx(model.flex_vertadr[f]);
        let vend = vstart + idx(model.flex_vertnum[f]);
        for v in vstart..vend {
            if model.flex_vertbodyid[v] != 0 {
                let p = slice3(&data.flexvert_xpos, 3 * v);
                add_shifted_cov(&mut acc, &p);
            }
        }
    }

    if acc.cnt == 0 {
        return None;
    }

    let inv_cnt = 1.0 / usize_to_real(acc.cnt);
    let mx = acc.sum[0] * inv_cnt;
    let my = acc.sum[1] * inv_cnt;
    let mz = acc.sum[2] * inv_cnt;
    let mut c_mat: [Real; 6] = [
        mju_max(0.0, acc.s[0] - acc.sum[0] * mx),
        acc.s[1] - acc.sum[0] * my,
        acc.s[2] - acc.sum[0] * mz,
        mju_max(0.0, acc.s[3] - acc.sum[1] * my),
        acc.s[4] - acc.sum[1] * mz,
        mju_max(0.0, acc.s[5] - acc.sum[2] * mz),
    ];

    let dmax = mju_max(c_mat[0], mju_max(c_mat[3], c_mat[5]));
    let off = mju_max(c_mat[1].abs(), mju_max(c_mat[2].abs(), c_mat[4].abs()));
    let best_axis = if c_mat[0] >= c_mat[3] && c_mat[0] >= c_mat[5] {
        0
    } else if c_mat[3] >= c_mat[5] {
        1
    } else {
        2
    };
    if dmax <= MJ_MINVAL || off <= 0.1 * dmax {
        return Some((init_identity_sap_frame(), best_axis));
    }

    let trace = (c_mat[0] + c_mat[3]) + c_mat[5];
    scl_in_place(&mut c_mat, 1.0 / trace);

    let mut e0 = match best_axis {
        0 => [c_mat[0], c_mat[1], c_mat[2]],
        1 => [c_mat[1], c_mat[3], c_mat[4]],
        _ => [c_mat[2], c_mat[4], c_mat[5]],
    };
    for _ in 0..3 {
        let prev = e0;
        mul_sym3_vec(&mut e0, &c_mat, &prev);
    }

    let e0_norm = normalize3(&mut e0);
    if !(e0_norm >= MJ_MINVAL && e0_norm.is_finite()) {
        return Some((init_identity_sap_frame(), best_axis));
    }

    let mut ce0 = [0.0 as Real; 3];
    mul_sym3_vec(&mut ce0, &c_mat, &e0);
    let lam0 = dot3(&e0, &ce0);
    let d_mat: [Real; 6] = [
        c_mat[0] - (lam0 * e0[0]) * e0[0],
        c_mat[1] - (lam0 * e0[0]) * e0[1],
        c_mat[2] - (lam0 * e0[0]) * e0[2],
        c_mat[3] - (lam0 * e0[1]) * e0[1],
        c_mat[4] - (lam0 * e0[1]) * e0[2],
        c_mat[5] - (lam0 * e0[2]) * e0[2],
    ];

    let mut u = [0.0 as Real; 3];
    let (ax, ay, az) = (e0[0].abs(), e0[1].abs(), e0[2].abs());
    let min_axis = if ax <= ay && ax <= az {
        0
    } else if ay <= az {
        1
    } else {
        2
    };
    u[min_axis] = 1.0;
    add_to_scl3(&mut u, &e0, -e0[min_axis]);
    let _ = normalize3(&mut u);

    let mut e1 = u;
    for _ in 0..2 {
        let prev = e1;
        mul_sym3_vec(&mut e1, &d_mat, &prev);
    }

    let proj = dot3(&e1, &e0);
    add_to_scl3(&mut e1, &e0, -proj);
    let e1_norm = normalize3(&mut e1);
    if !(e1_norm >= 1e-6 && e1_norm.is_finite()) {
        e1 = u;
    }

    let e2 = cross(&e0, &e1);
    let sap_frame = SapFrame {
        frame: [
            e0[0], e0[1], e0[2], e1[0], e1[1], e1[2], e2[0], e2[1], e2[2],
        ],
        c0: v4_set(e0[0], e1[0], e2[0], 0.0),
        c1: v4_set(e0[1], e1[1], e2[1], 0.0),
        c2: v4_set(e0[2], e1[2], e2[2], 0.0),
        axis_aligned: false,
    };
    Some((sap_frame, 0))
}

#[inline]
fn packed32_cmp(a: &MjPacked32, b: &MjPacked32) -> Ordering {
    a.hi.cmp(&b.hi).then_with(|| a.lo.cmp(&b.lo))
}

/// Counting / 4-pass 8-bit LSD radix sort for `bodyflex` pairs by `(hi, lo)` (`bfRadixSort`).
fn bf_radix_sort(
    data: &mut MjData,
    pair: &mut [MjPacked32],
    buf: &mut [MjPacked32],
    n: usize,
    maxid: usize,
    cnt_lo: &mut Vec<usize>,
    cnt_hi: &mut Vec<usize>,
) -> bool {
    let bound = maxid.min(0x1_0000);

    if bound > 0 && bound <= MJ_BF_COUNT_MAXBOUND && n >= (bound >> 1) {
        // Mirror `mj_stackFrameBytes() + 2 * mj_stackBytes(bound * sizeof(int), _Alignof(int))`.
        let stack_frame_bytes = 3 * size_of::<usize>() + align_of::<usize>() - 1;
        let per_hist_bytes = bound * size_of::<i32>() + align_of::<i32>() - 1;
        let need = stack_frame_bytes + 2 * per_hist_bytes;
        if data.arena.bytes_available() >= need {
            let mark = data.arena.mark_stack();
            stack_alloc_typed::<i32>(&mut data.arena, bound);
            stack_alloc_typed::<i32>(&mut data.arena, bound);

            reuse_zero(cnt_lo, bound);
            reuse_zero(cnt_hi, bound);
            for item in pair.iter().take(n) {
                cnt_lo[item.lo as usize] += 1;
                cnt_hi[item.hi as usize] += 1;
            }
            exclusive_prefix_sum(cnt_lo);
            exclusive_prefix_sum(cnt_hi);

            for item in pair.iter().take(n) {
                let dst = cnt_lo[item.lo as usize];
                cnt_lo[item.lo as usize] += 1;
                buf[dst] = *item;
            }
            for item in buf.iter().take(n) {
                let dst = cnt_hi[item.hi as usize];
                cnt_hi[item.hi as usize] += 1;
                pair[dst] = *item;
            }

            let _ = data.arena.free_stack(mark);
            return true;
        }
    }

    if n >= MJ_BF_RADIX_MIN {
        let mut cnt = [[0_usize; MJ_RADIX_BUCKETS]; 4];
        for item in pair.iter().take(n) {
            let (lo, hi) = (item.lo as usize, item.hi as usize);
            cnt[0][lo & 0xFF] += 1;
            cnt[1][lo >> 8] += 1;
            cnt[2][hi & 0xFF] += 1;
            cnt[3][hi >> 8] += 1;
        }

        let n_hi = ((if bound > 0 { bound - 1 } else { 0xFFFF }) >> 8) + 1;
        let lim = [MJ_RADIX_BUCKETS, n_hi, MJ_RADIX_BUCKETS, n_hi];
        let (lo0, hi0) = (pair[0].lo as usize, pair[0].hi as usize);
        let b0 = [lo0 & 0xFF, lo0 >> 8, hi0 & 0xFF, hi0 >> 8];

        let mut src_is_pair = true;
        for p in 0..4 {
            if cnt[p][b0[p]] == n {
                continue;
            }
            exclusive_prefix_sum(&mut cnt[p][..lim[p]]);
            let c = &mut cnt[p];
            if src_is_pair {
                for item in pair.iter().take(n) {
                    let bucket = match p {
                        0 => (item.lo as usize) & 0xFF,
                        1 => (item.lo as usize) >> 8,
                        2 => (item.hi as usize) & 0xFF,
                        _ => (item.hi as usize) >> 8,
                    };
                    let dst = c[bucket];
                    c[bucket] += 1;
                    buf[dst] = *item;
                }
            } else {
                for item in buf.iter().take(n) {
                    let bucket = match p {
                        0 => (item.lo as usize) & 0xFF,
                        1 => (item.lo as usize) >> 8,
                        2 => (item.hi as usize) & 0xFF,
                        _ => (item.hi as usize) >> 8,
                    };
                    let dst = c[bucket];
                    c[bucket] += 1;
                    pair[dst] = *item;
                }
            }
            src_is_pair = !src_is_pair;
        }

        if !src_is_pair {
            pair[..n].copy_from_slice(&buf[..n]);
        }
        return true;
    }

    false
}

#[inline]
fn always_colliding(model: &MjModel, b: usize) -> bool {
    (b == 0 && model.body_geomnum[b] > 0)
        || (model.body_dofnum[idx(model.body_weldid[b])] == 0 && has_plane(model, b))
}

/// Broadphase `bodyflex` candidate generator (`mj_broadphase`).
fn broadphase(
    model: &MjModel,
    data: &mut MjData,
    bfpair: &mut [MjPacked32],
    maxpair: usize,
    bp: &mut BroadphaseScratch,
) -> usize {
    let mut npair = 0_usize;
    let nbody = mjsize_usize(model.nbody);
    let nflex = mjsize_usize(model.nflex);
    let nbodyflex = nbody + nflex;
    let dsbl_filterparent = model_disabled(model, DisableFlags::FILTERPARENT);
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && idx(data.nbody_awake.max(0)) < nbody;
    let has_filter = model.callbacks.contact_filter.is_some();

    if sleep_filter && data.ntree_awake == 0 && model.nmocap == 0 {
        return 0;
    }

    let stack_mark = data.arena.mark_stack();
    stack_alloc_typed::<u8>(&mut data.arena, nbody);
    reuse_fill(&mut bp.skip_sap, nbody, false);

    let nb1 = if sleep_filter {
        idx(data.nbody_awake.max(0))
    } else {
        nbody
    };
    for i1 in 0..nb1 {
        let b1 = if sleep_filter {
            idx(data.body_awake_ind[i1])
        } else {
            i1
        };
        if !collidable(model, b1, nbody) || !always_colliding(model, b1) {
            continue;
        }
        bp.skip_sap[b1] = true;

        let filter_b2 = sleep_filter && model.body_weldid[b1] == 0;
        let nb2 = if filter_b2 {
            idx(data.nbody_awake.max(0))
        } else {
            nbody
        };
        for i2 in 0..nb2 {
            let b2 = if filter_b2 {
                idx(data.body_awake_ind[i2])
            } else {
                i2
            };
            if !collidable(model, b2, nbody)
                || filter_body_pair(model, data, b1, b2, dsbl_filterparent, sleep_filter)
            {
                continue;
            }
            add_pair(Some(model), b1, b2, nbody, &mut npair, bfpair, maxpair);
        }

        for f in 0..nflex {
            if !flex_collidable(model, f)
                || !has_awake_dofs(model, data, nbody + f, nbody, sleep_filter)
            {
                continue;
            }
            add_pair(
                Some(model),
                b1,
                nbody + f,
                nbody,
                &mut npair,
                bfpair,
                maxpair,
            );
        }
    }

    stack_alloc_typed::<i32>(&mut data.arena, nbodyflex);
    stack_alloc_typed::<u8>(&mut data.arena, nbodyflex);
    reuse_cap(&mut bp.bfid, nbodyflex);
    reuse_cap(&mut bp.active, nbodyflex);
    let mut nactive = 0_usize;
    let mut nawake = 0_usize;
    let mut has_mocap = false;
    let mut has_asleep = false;

    for i in 1..nbodyflex {
        if !collidable(model, i, nbody) || (i < nbody && bp.skip_sap[i]) {
            continue;
        }
        let is_awake = has_awake_dofs(model, data, i, nbody, sleep_filter);
        let is_mocap = i < nbody && model.body_treeid[i] < 0 && model.body_weldid[i] != 0;
        if sleep_filter && i < nbody && data.body_awake[i] == (SleepState::Asleep as i32) {
            has_asleep = true;
        }
        let act = u8::from(is_awake || (sleep_filter && is_mocap));
        bp.bfid.push(i);
        bp.active.push(act);
        nactive += usize::from(act);
        nawake += usize::from(is_awake);
        has_mocap |= is_mocap;
    }

    let ncollide = bp.bfid.len();
    if ncollide > 1
        && (nawake > 0 || (has_mocap && has_asleep))
        && let Some((sap_frame, sap_axis)) = make_sap_frame(model, data, has_filter)
    {
        stack_alloc_typed::<Real>(&mut data.arena, 6 * ncollide);
        reuse_zero(&mut bp.aamm, 6 * ncollide);
        for i in 0..ncollide {
            let (xmin, ymin, zmin, xmax, ymax, zmax) =
                make_aamm(model, data, bp.bfid[i], &sap_frame);
            bp.aamm[i] = xmin;
            bp.aamm[ncollide + i] = ymin;
            bp.aamm[2 * ncollide + i] = zmin;
            bp.aamm[3 * ncollide + i] = xmax;
            bp.aamm[4 * ncollide + i] = ymax;
            bp.aamm[5 * ncollide + i] = zmax;
        }

        let maxsappair = ncollide.saturating_mul(ncollide.saturating_sub(1)) / 2;
        stack_alloc_typed::<MjPacked32>(&mut data.arena, maxsappair);
        reuse_zero(&mut bp.sappair, maxsappair);
        let sap_active = (nactive < ncollide).then_some(bp.active.as_slice());
        let nsappair = run_sap(
            data,
            &bp.aamm,
            sap_active,
            ncollide,
            sap_axis,
            false,
            &mut bp.sappair,
            maxsappair,
            &mut bp.sap,
        );

        for item in bp.sappair.iter().take(nsappair) {
            let bf1 = bp.bfid[item.hi as usize];
            let bf2 = bp.bfid[item.lo as usize];

            if bf1 < nbody && bf2 < nbody {
                if filter_body_pair(model, data, bf1, bf2, dsbl_filterparent, sleep_filter) {
                    continue;
                }
            } else if !has_awake_dofs(model, data, bf1.min(bf2), nbody, sleep_filter)
                && !has_awake_dofs(model, data, bf1.max(bf2), nbody, sleep_filter)
            {
                continue;
            }

            add_pair(Some(model), bf1, bf2, nbody, &mut npair, bfpair, maxpair);
        }
    }

    if npair > 1 {
        stack_alloc_typed::<MjPacked32>(&mut data.arena, npair);
        reuse_zero(&mut bp.packed_buf, npair);
        let use_radix =
            npair >= MJ_BF_RADIX_MIN || (npair >= MJ_BF_COUNT_MIN && npair >= (nbodyflex >> 1));
        if !use_radix
            || !bf_radix_sort(
                data,
                &mut bfpair[..npair],
                &mut bp.packed_buf,
                npair,
                nbodyflex,
                &mut bp.cnt_lo,
                &mut bp.cnt_hi,
            )
        {
            mj_sort(&mut bfpair[..npair], &mut bp.packed_buf, packed32_cmp);
        }
    }

    let _ = data.arena.free_stack(stack_mark);
    npair
}

// ------------------------------ Flex self-collision midphases ------------------------------

/// Test active flex element self-collisions with SAP (`mj_collideFlexSAPPairs`).
fn collide_flex_sap_pairs(
    model: &MjModel,
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    f: usize,
    group: i32,
    elid: &mut Vec<usize>,
    bp: &mut BroadphaseScratch,
) {
    let stack_mark = data.arena.mark_stack();
    let flex_elemnum = idx(model.flex_elemnum[f]);
    stack_alloc_typed::<i32>(&mut data.arena, flex_elemnum);

    reuse_cap(elid, flex_elemnum);
    for e in 0..flex_elemnum {
        if is_elem_active(model, f, e) {
            elid.push(e);
        }
    }
    let nactive = elid.len();
    if nactive < 2 {
        let _ = data.arena.free_stack(stack_mark);
        return;
    }

    stack_alloc_typed::<Real>(&mut data.arena, 6 * nactive);
    reuse_zero(&mut bp.aamm, 6 * nactive);
    let elemadr = idx(model.flex_elemadr[f]);
    for i in 0..nactive {
        let base = 6 * (elemadr + elid[i]);
        let (c0, c1, c2) = (
            data.flexelem_aabb[base],
            data.flexelem_aabb[base + 1],
            data.flexelem_aabb[base + 2],
        );
        let (r0, r1, r2) = (
            data.flexelem_aabb[base + 3],
            data.flexelem_aabb[base + 4],
            data.flexelem_aabb[base + 5],
        );
        bp.aamm[i] = c0 - r0;
        bp.aamm[nactive + i] = c1 - r1;
        bp.aamm[2 * nactive + i] = c2 - r2;
        bp.aamm[3 * nactive + i] = c0 + r0;
        bp.aamm[4 * nactive + i] = c1 + r1;
        bp.aamm[5 * nactive + i] = c2 + r2;
    }

    let bvh_dyn_base = 6 * (idx(model.flex_bvhadr[f]) - mjsize_usize(model.nbvhstatic));
    let (bx, by, bz) = (
        data.bvh_aabb_dyn[bvh_dyn_base + 3],
        data.bvh_aabb_dyn[bvh_dyn_base + 4],
        data.bvh_aabb_dyn[bvh_dyn_base + 5],
    );
    let axis = if bx > by && bx > bz {
        0
    } else if by > bz {
        1
    } else {
        2
    };

    // Compute pair capacity in 64-bit `usize` before clamping to 1_000_000 so `46_342 <= nactive <= 65_535`
    // cannot overflow 32-bit signed arithmetic.
    let maxsappair = (nactive.saturating_mul(nactive.saturating_sub(1)) / 2).min(1_000_000);
    stack_alloc_typed::<MjPacked32>(&mut data.arena, maxsappair);
    reuse_zero(&mut bp.sappair, maxsappair);
    let nsappair = run_sap(
        data,
        &bp.aamm,
        None,
        nactive,
        axis,
        true,
        &mut bp.sappair,
        maxsappair,
        &mut bp.sap,
    );

    for item in bp.sappair.iter().take(nsappair) {
        let e1 = elid[item.hi as usize];
        let e2 = elid[item.lo as usize];
        push_self_elem_elem(model, data, arena, f, e1, e2, group);
    }

    let _ = data.arena.free_stack(stack_mark);
}

/// Test active element self-collisions of an interpolated flex by grouping elements into cells
/// (`mj_collideFlexCellPairs`).
fn collide_flex_cell_pairs(
    model: &MjModel,
    data: &mut MjData,
    arena: &mut PairArena<'_>,
    f: usize,
    group: i32,
    fc: &mut FlexCellScratch,
    pair_sort_buf: &mut Vec<MjcPair>,
) {
    let nx = idx(model.flex_cellnum[3 * f]);
    let ny = idx(model.flex_cellnum[3 * f + 1]);
    let nz = idx(model.flex_cellnum[3 * f + 2]);
    let ncell = nx.saturating_mul(ny).saturating_mul(nz);
    let nvert = idx(model.flex_vertnum[f]);
    let nelem = idx(model.flex_elemnum[f]);
    let dim = idx(model.flex_dim[f]);
    if nelem < 2 || ncell < 1 {
        return;
    }

    let stack_mark = data.arena.mark_stack();
    let start_pair = arena.len();

    stack_alloc_typed::<i32>(&mut data.arena, 3 * nvert);
    stack_alloc_typed::<i32>(&mut data.arena, 3 * nvert);
    reuse_zero(&mut fc.vert_lo, nvert);
    reuse_zero(&mut fc.vert_hi, nvert);
    for v in 0..nvert {
        let (lo, hi) = flex::vert_cell_range(model, f, v);
        fc.vert_lo[v] = lo;
        fc.vert_hi[v] = hi;
    }

    stack_alloc_typed::<i32>(&mut data.arena, nelem);
    stack_alloc_typed::<i32>(&mut data.arena, 3 * nelem);
    stack_alloc_typed::<i32>(&mut data.arena, 3 * nelem);
    stack_alloc_typed::<i32>(&mut data.arena, ncell);

    reuse_fill(&mut fc.elem_cell, nelem, -1_i32);
    reuse_zero(&mut fc.elem_lo, nelem);
    reuse_zero(&mut fc.elem_hi, nelem);
    reuse_zero(&mut fc.cell_count, ncell);

    let edata_start = idx(model.flex_elemdataadr[f]);
    let mut nactive = 0_usize;
    for e in 0..nelem {
        if !is_elem_active(model, f, e) {
            continue;
        }
        let ebase = edata_start + e * (dim + 1);
        let edata = &model.flex_elem[ebase..=ebase + dim];
        let v0 = idx(edata[0]);
        let mut elo = fc.vert_lo[v0];
        let mut ehi = fc.vert_hi[v0];
        let c = (idx(elo[0]) * ny + idx(elo[1])) * nz + idx(elo[2]);
        for &ev in &edata[1..] {
            let v = idx(ev);
            for k in 0..3 {
                elo[k] = elo[k].min(fc.vert_lo[v][k]);
                ehi[k] = ehi[k].max(fc.vert_hi[v][k]);
            }
        }
        fc.elem_cell[e] = to_i32(c);
        fc.elem_lo[e] = elo;
        fc.elem_hi[e] = ehi;
        fc.cell_count[c] += 1;
        nactive += 1;
    }

    if nactive < 2 {
        let _ = data.arena.free_stack(stack_mark);
        return;
    }

    let nnonempty = fc.cell_count.iter().filter(|&&cnt| cnt > 0).count();
    stack_alloc_typed::<i32>(&mut data.arena, ncell);
    stack_alloc_typed::<i32>(&mut data.arena, nnonempty + 1);
    stack_alloc_typed::<i32>(&mut data.arena, nnonempty);
    stack_alloc_typed::<i32>(&mut data.arena, 3 * nnonempty);
    stack_alloc_typed::<i32>(&mut data.arena, 3 * nnonempty);
    stack_alloc_typed::<i32>(&mut data.arena, 3 * nnonempty);
    stack_alloc_typed::<Real>(&mut data.arena, 3 * nnonempty);
    stack_alloc_typed::<Real>(&mut data.arena, 3 * nnonempty);
    stack_alloc_typed::<Real>(&mut data.arena, 6 * nnonempty);

    reuse_fill(&mut fc.cell_slot, ncell, -1_i32);
    reuse_zero(&mut fc.cell_offset, nnonempty + 1);
    reuse_zero(&mut fc.cell_cursor, nnonempty);
    reuse_zero(&mut fc.cell_coord, nnonempty);
    reuse_zero(&mut fc.cell_lo, nnonempty);
    reuse_zero(&mut fc.cell_hi, nnonempty);
    reuse_fill(&mut fc.cell_min, nnonempty, [MJ_MAXVAL; 3]);
    reuse_fill(&mut fc.cell_max, nnonempty, [-MJ_MAXVAL; 3]);
    reuse_zero(&mut fc.cell_aabb, nnonempty);

    let mut offset = 0_usize;
    let mut slot = 0_usize;
    for c in 0..ncell {
        if fc.cell_count[c] > 0 {
            fc.cell_slot[c] = to_i32(slot);
            fc.cell_offset[slot] = offset;
            fc.cell_cursor[slot] = offset;
            offset += fc.cell_count[c];

            let cx = to_i32(c / (ny * nz));
            let cy = to_i32((c / nz) % ny);
            let cz = to_i32(c % nz);
            let coord = [cx, cy, cz];
            fc.cell_coord[slot] = coord;
            fc.cell_lo[slot] = coord;
            fc.cell_hi[slot] = coord;
            slot += 1;
        }
    }
    fc.cell_offset[nnonempty] = offset;

    stack_alloc_typed::<i32>(&mut data.arena, nactive);
    reuse_zero(&mut fc.cell_elems, nactive);
    let elemadr = idx(model.flex_elemadr[f]);
    for e in 0..nelem {
        let c = fc.elem_cell[e];
        if c < 0 {
            continue;
        }
        let s = idx(c);
        let slot_idx = idx(fc.cell_slot[s]);
        let dst = fc.cell_cursor[slot_idx];
        fc.cell_cursor[slot_idx] += 1;
        fc.cell_elems[dst] = e;
        let ebase = 6 * (elemadr + e);
        for k in 0..3 {
            fc.cell_lo[slot_idx][k] = fc.cell_lo[slot_idx][k].min(fc.elem_lo[e][k]);
            fc.cell_hi[slot_idx][k] = fc.cell_hi[slot_idx][k].max(fc.elem_hi[e][k]);
            let center = data.flexelem_aabb[ebase + k];
            let radius = data.flexelem_aabb[ebase + 3 + k];
            fc.cell_min[slot_idx][k] = mju_min(fc.cell_min[slot_idx][k], center - radius);
            fc.cell_max[slot_idx][k] = mju_max(fc.cell_max[slot_idx][k], center + radius);
        }
    }

    for s in 0..nnonempty {
        for k in 0..3 {
            fc.cell_aabb[s][k] = (fc.cell_max[s][k] + fc.cell_min[s][k]) / 2.0;
            fc.cell_aabb[s][3 + k] = (fc.cell_max[s][k] - fc.cell_min[s][k]) / 2.0;
        }
    }

    for s1 in 0..nnonempty {
        let coord1 = fc.cell_coord[s1];
        let lo1 = fc.cell_lo[s1];
        let hi1 = fc.cell_hi[s1];
        let aabb1 = fc.cell_aabb[s1];
        let (start1, end1) = (fc.cell_offset[s1], fc.cell_offset[s1 + 1]);

        for s2 in (s1 + 1)..nnonempty {
            let coord2 = fc.cell_coord[s2];
            if flex::cell_range_shared(&coord1, &coord1, &coord2, &coord2) {
                continue;
            }
            if filter_box(&aabb1, &fc.cell_aabb[s2], 0.0) {
                continue;
            }

            let disjoint = !flex::cell_range_shared(&lo1, &hi1, &fc.cell_lo[s2], &fc.cell_hi[s2]);
            let (start2, end2) = (fc.cell_offset[s2], fc.cell_offset[s2 + 1]);
            for &e1 in &fc.cell_elems[start1..end1] {
                let eaabb1 = slice6(&data.flexelem_aabb, 6 * (elemadr + e1));
                for &e2 in &fc.cell_elems[start2..end2] {
                    let eaabb2 = slice6(&data.flexelem_aabb, 6 * (elemadr + e2));
                    if !filter_box(&eaabb1, &eaabb2, 0.0) {
                        let emin = e1.min(e2);
                        let emax = e1.max(e2);
                        if !disjoint {
                            let eb1 = edata_start + e1 * (dim + 1);
                            let eb2 = edata_start + e2 * (dim + 1);
                            let ed1 = &model.flex_elem[eb1..=eb1 + dim];
                            let ed2 = &model.flex_elem[eb2..=eb2 + dim];
                            let mut shared = false;
                            'outer: for &ev1 in ed1 {
                                let v1 = idx(ev1);
                                for &ev2 in ed2 {
                                    let v2 = idx(ev2);
                                    if flex::cell_range_shared(
                                        &fc.vert_lo[v1],
                                        &fc.vert_hi[v1],
                                        &fc.vert_lo[v2],
                                        &fc.vert_hi[v2],
                                    ) {
                                        shared = true;
                                        break 'outer;
                                    }
                                }
                            }
                            if shared {
                                continue;
                            }
                        }
                        push_elem_elem(data, arena, f, emin, f, emax, group);
                    }
                }
            }
        }
    }

    let end_pair = arena.len();
    let n = end_pair - start_pair;
    if n > 1 {
        sort_tree_pairs(data, arena, start_pair, n, pair_sort_buf);
    }

    let _ = data.arena.free_stack(stack_mark);
}

// ------------------------------ Narrowphase, group reduction & collision ------------------------------

#[inline]
fn normalize_condim(model: &MjModel, condim: i32) -> i32 {
    match condim {
        d if d <= 1 => 1,
        2 if model.opt.cone != (ConeType::Elliptic as i32) => 2,
        4 => 4,
        5 | 6.. => 6,
        _ => 3,
    }
}

#[allow(clippy::float_cmp)]
fn set_contact(
    model: &MjModel,
    data: &MjData,
    con: &mut MjContact,
    condim: i32,
    includemargin: Real,
    solref: &[Real; MJ_NREF],
    solreffriction: &[Real; MJ_NREF],
    solimp: &[Real; MJ_NIMP],
    friction: &[Real; 5],
    adhesion: Real,
    speculative: bool,
) {
    con.dim = condim;
    con.includemargin = includemargin;
    con.adhesion = adhesion;
    assign_ref(model, &mut con.solref, solref);
    assign_ref(model, &mut con.solreffriction, solreffriction);
    assign_imp(model, &mut con.solimp, solimp);
    assign_friction(model, &mut con.friction, friction);

    let has_adhesion = adhesion != 0.0;
    con.exclude = i32::from(con.dist >= includemargin && !has_adhesion && !speculative);
    if has_adhesion && !speculative && con.dist >= includemargin {
        con.dim = 1;
    }

    let _ = try_make_frame(&mut con.frame);

    con.surfacevel = [0.0; 3];
    if model.flg_surfacevel {
        let mut svel = [0.0 as Real; 3];
        let mut sang = [0.0 as Real; 3];
        let mut active = false;
        for side in 0..2 {
            let g = con.geom[side];
            if g < 0 {
                continue;
            }
            let gu = idx(g);
            let sv = &model.geom_surfacevel[6 * gu..6 * gu + 6];
            if sv[0] == 0.0
                && sv[1] == 0.0
                && sv[2] == 0.0
                && sv[3] == 0.0
                && sv[4] == 0.0
                && sv[5] == 0.0
            {
                continue;
            }
            active = true;
            let sgn: Real = if side == 0 { -1.0 } else { 1.0 };
            let (vw, ww) = geom_surface_velocity(model, data, gu, &con.pos);
            add_to_scl3(&mut svel, &vw, sgn);
            add_to_scl3(&mut sang, &ww, sgn);
        }
        if active {
            con.surfacevel[0] = dot3(&[con.frame[3], con.frame[4], con.frame[5]], &svel);
            con.surfacevel[1] = dot3(&[con.frame[6], con.frame[7], con.frame[8]], &svel);
            con.surfacevel[2] = dot3(&[con.frame[0], con.frame[1], con.frame[2]], &sang);
        }
    }

    con.efc_address = -1;
    con.mu = 0.0;
    con.geom1 = con.geom[0];
    con.geom2 = con.geom[1];
}

#[inline]
fn pair_max_contact(model: &MjModel, pair: &MjcPair) -> usize {
    match pair.kind {
        PairKind::GeomGeom {
            g1,
            g2,
            sub_g1,
            sub_g2,
            ..
        } => {
            let (g1u, g2u) = (idx(g1), idx(g2));
            if sub_g1 >= 0 || sub_g2 >= 0 {
                return max_contacts_single_pass(model, model.geom_type[g1u], model.geom_type[g2u]);
            }
            max_contact(model, g1u, g2u, false)
        }
        PairKind::GeomFlex { g, f } => {
            let (gu, fu) = (idx(g), idx(f));
            if model.geom_type[gu] == (GeomType::Plane as i32) {
                let mult = if rod_box_size(model, fu).is_some() {
                    2
                } else {
                    1
                };
                return idx(model.flex_vertnum[fu]).saturating_mul(mult);
            }
            MJ_MAXCONPAIR
        }
        PairKind::GeomElem { g, f, sub_g, .. } => {
            let (gu, fu) = (idx(g), idx(f));
            let dim = model.flex_dim[fu];
            let gtype = model.geom_type[gu];
            if gtype == (GeomType::Hfield as i32) && sub_g >= 0 {
                return 1;
            }
            if gtype == (GeomType::Hfield as i32)
                || (dim == 2
                    && (gtype == (GeomType::Box as i32) || gtype == (GeomType::Capsule as i32)))
            {
                return MJ_MAXCONPAIR;
            }
            if dim == 1 && gtype == (GeomType::Box as i32) && rod_box_size(model, fu).is_some() {
                return MJ_MAXCONPAIR;
            }
            if dim == 1 && (gtype == (GeomType::Capsule as i32) || gtype == (GeomType::Box as i32))
            {
                return 2;
            }
            1
        }
        PairKind::ElemElem { f1, f2, .. } => {
            let (f1u, f2u) = (idx(f1), idx(f2));
            let dim1 = model.flex_dim[f1u];
            let dim2 = model.flex_dim[f2u];
            if dim1 == 1
                && dim2 == 1
                && rod_box_size(model, f1u).is_some()
                && rod_box_size(model, f2u).is_some()
            {
                return MJ_MAXCONPAIR;
            }
            if dim1 == 1 && dim2 == 1 { 2 } else { 1 }
        }
    }
}

/// Populate `MjContact` records from `precon[..ncon]` on `data.arena` and `data.contact`;
/// returns `false` when the arena is exhausted (`addPairContacts`).
#[allow(clippy::float_cmp)]
fn add_pair_contacts(
    model: &MjModel,
    data: &mut MjData,
    precon: &[MjPreContact],
    mut ncon: usize,
    pair: &MjcPair,
    elem: Option<&[i32]>,
    vert: Option<&[i32]>,
    total_demand: i32,
) -> bool {
    if ncon == 0 {
        return true;
    }

    let con_size = size_of::<MjContact>();
    let con_align = align_of::<MjContact>();
    let mut full = false;
    if data
        .arena
        .alloc_arena(con_size.saturating_mul(ncon), con_align)
        .is_err()
    {
        warning(data, WarningType::ContactFull, total_demand);
        full = true;
        let rem = data.arena.parena() & (con_align - 1);
        let padding = if rem == 0 { 0 } else { con_align - rem };
        let avail = data.arena.bytes_available();
        ncon = avail.saturating_sub(padding) / con_size;
        if ncon == 0 {
            return false;
        }
        if data
            .arena
            .alloc_arena(con_size.saturating_mul(ncon), con_align)
            .is_err()
        {
            return false;
        }
    }

    let mut condim = 0_i32;
    let margin: Real;
    let mut friction = [0.0 as Real; 5];
    let mut solref = [0.0 as Real; MJ_NREF];
    let mut solimp = [0.0 as Real; MJ_NIMP];
    let mut adhesion: Real = 0.0;
    let mut solreffriction = [0.0 as Real; MJ_NREF];

    let (mut g1, mut g2, mut f1, mut f2) = (-1_i32, -1_i32, -1_i32, -1_i32);
    let (mut e1, mut e2) = (-1_i32, -1_i32);
    let (v1, v2) = (-1_i32, -1_i32);
    let mut spec = false;

    match pair.kind {
        PairKind::GeomGeom {
            g1: pg1,
            g2: pg2,
            ipair,
            spec: pspec,
            ..
        } => {
            g1 = pg1;
            g2 = pg2;
            spec = pspec != 0;
            margin = get_margin(model, idx(g1), idx(g2), ipair);
            if ipair >= 0 {
                let p = idx(ipair);
                condim = normalize_condim(model, model.pair_dim[p]);
                solref.copy_from_slice(&model.pair_solref[MJ_NREF * p..MJ_NREF * (p + 1)]);
                solimp.copy_from_slice(&model.pair_solimp[MJ_NIMP * p..MJ_NIMP * (p + 1)]);
                friction.copy_from_slice(&model.pair_friction[5 * p..5 * (p + 1)]);
                adhesion = model.pair_adhesion[p];
                let srf = &model.pair_solreffriction[MJ_NREF * p..MJ_NREF * (p + 1)];
                if srf[0] != 0.0 || srf[1] != 0.0 {
                    solreffriction.copy_from_slice(srf);
                }
            } else {
                contact_param(
                    model,
                    &mut condim,
                    &mut solref,
                    &mut solimp,
                    &mut friction,
                    &mut adhesion,
                    g1,
                    g2,
                    -1,
                    -1,
                );
            }
        }
        PairKind::GeomFlex { g, f } => {
            g1 = g;
            f2 = f;
            margin = assign_margin(
                model,
                model.geom_margin[idx(g1)] + model.flex_margin[idx(f2)],
            );
            contact_param(
                model,
                &mut condim,
                &mut solref,
                &mut solimp,
                &mut friction,
                &mut adhesion,
                g1,
                -1,
                -1,
                f2,
            );
        }
        PairKind::GeomElem { g, f, e, .. } => {
            g1 = g;
            f2 = f;
            e2 = e;
            margin = assign_margin(
                model,
                model.geom_margin[idx(g1)] + model.flex_margin[idx(f2)],
            );
            contact_param(
                model,
                &mut condim,
                &mut solref,
                &mut solimp,
                &mut friction,
                &mut adhesion,
                g1,
                -1,
                -1,
                f2,
            );
        }
        PairKind::ElemElem {
            f1: pf1,
            e1: pe1,
            f2: pf2,
            e2: pe2,
        } => {
            f1 = pf1;
            e1 = pe1;
            f2 = pf2;
            e2 = pe2;
            margin = if f1 == f2 {
                0.0
            } else {
                assign_margin(
                    model,
                    model.flex_margin[idx(f1)] + model.flex_margin[idx(f2)],
                )
            };
            contact_param(
                model,
                &mut condim,
                &mut solref,
                &mut solimp,
                &mut friction,
                &mut adhesion,
                -1,
                -1,
                f1,
                f2,
            );
        }
    }

    data.contact.reserve(ncon);
    for i in 0..ncon {
        let mut con = MjContact {
            dist: precon[i].dist,
            pos: precon[i].pos,
            geom: [g1, g2],
            flex: [f1, f2],
            elem: [e1, elem.map_or(e2, |el| el[i])],
            vert: [v1, vert.map_or(v2, |vt| vt[i])],
            ..MjContact::default()
        };
        con.frame[0..3].copy_from_slice(&precon[i].normal);
        con.frame[3..6].copy_from_slice(&precon[i].tangent);

        set_contact(
            model,
            data,
            &mut con,
            condim,
            margin,
            &solref,
            &solreffriction,
            &solimp,
            &friction,
            adhesion,
            spec,
        );
        data.contact.push(con);
    }
    data.ncon += to_i32(ncon);
    !full
}

/// Greedy furthest-point contact reduction down to [`MJ_MAXCONPAIR`] across a contiguous group of
/// collision pairs (`filterPreContacts`).
fn filter_pre_contacts(
    data: &mut MjData,
    pairbuffer: &mut [MjcPair],
    nconbuffer: &mut [usize],
    conbuffer: &mut [MjPreContact],
    mut flexbuffer: Option<&mut [i32]>,
    start: usize,
    group: i32,
    selected: &mut Vec<bool>,
    min_dist: &mut Vec<Real>,
) {
    let npair = pairbuffer.len();
    let mut end = start;
    let mut count = 0_usize;
    while end < npair && pairbuffer[end].group == group {
        pairbuffer[end].group = -1;
        count += nconbuffer[end];
        end += 1;
    }

    if count <= MJ_MAXCONPAIR {
        return;
    }

    let mark = data.arena.mark_stack();
    stack_alloc_typed::<u8>(&mut data.arena, count);
    stack_alloc_typed::<Real>(&mut data.arena, count);

    reuse_fill(selected, count, false);
    reuse_fill(min_dist, count, MJ_MAXVAL);

    let mut best: Option<(usize, usize, usize)> = None;
    let mut bestdist = -MJ_MAXVAL;
    let mut flat_idx = 0_usize;
    for k in start..end {
        let conpos = idx(pairbuffer[k].conpos);
        for c in 0..nconbuffer[k] {
            let dist = -conbuffer[conpos + c].dist;
            if dist > bestdist {
                bestdist = dist;
                best = Some((flat_idx, k, c));
            }
            flat_idx += 1;
        }
    }

    let mut nselected = 0_usize;
    while nselected < MJ_MAXCONPAIR
        && let Some((best_idx, best_k, best_c)) = best
    {
        selected[best_idx] = true;
        let bestpos = conbuffer[idx(pairbuffer[best_k].conpos) + best_c].pos;

        let mut nextbest: Option<(usize, usize, usize)> = None;
        let mut nextbestdist: Real = -1.0;
        flat_idx = 0;
        for k in start..end {
            let conpos = idx(pairbuffer[k].conpos);
            for c in 0..nconbuffer[k] {
                if !selected[flat_idx] {
                    let pos = conbuffer[conpos + c].pos;
                    let dx = pos[0] - bestpos[0];
                    let dy = pos[1] - bestpos[1];
                    let dz = pos[2] - bestpos[2];
                    let d2 = (dx * dx + dy * dy) + dz * dz;
                    if d2 < min_dist[flat_idx] {
                        min_dist[flat_idx] = d2;
                    }
                    if min_dist[flat_idx] > nextbestdist {
                        nextbestdist = min_dist[flat_idx];
                        nextbest = Some((flat_idx, k, c));
                    }
                }
                flat_idx += 1;
            }
        }

        nselected += 1;
        best = nextbest;
    }

    flat_idx = 0;
    for k in start..end {
        let conpos = idx(pairbuffer[k].conpos);
        let mut new_ncon = 0_usize;
        for c in 0..nconbuffer[k] {
            if selected[flat_idx] {
                if new_ncon != c {
                    conbuffer[conpos + new_ncon] = conbuffer[conpos + c];
                    if let Some(ref mut fb) = flexbuffer {
                        fb[conpos + new_ncon] = fb[conpos + c];
                    }
                }
                new_ncon += 1;
            }
            flat_idx += 1;
        }
        nconbuffer[k] = new_ncon;
    }

    let _ = data.arena.free_stack(mark);
}

/// Evaluate narrowphase collisions for all candidate pairs, prune shared filter groups, and emit
/// contacts in deterministic prefix order (`mj_narrowphase`).
fn narrowphase(
    model: &MjModel,
    data: &mut MjData,
    pairbuffer: &mut [MjcPair],
    parena: usize,
    np: &mut NarrowphaseScratch,
) {
    let npair = pairbuffer.len();
    let stack_mark = data.arena.mark_stack();

    stack_alloc_typed::<MjcPair>(&mut data.arena, npair);
    let mut maxcon = 0_usize;
    let mut has_flex = false;
    for pair in pairbuffer.iter_mut() {
        pair.conpos = to_i32(maxcon);
        maxcon += pair_max_contact(model, pair);
        if matches!(pair.kind, PairKind::GeomFlex { .. }) {
            has_flex = true;
        }
    }

    // Candidate pairs have been copied onto the scratch stack; rewind upward arena cursor so
    // emitted `MjContact` records overwrite the candidate region starting at `parena`.
    data.arena.truncate_arena(parena);

    stack_alloc_typed::<i32>(&mut data.arena, npair);
    stack_alloc_typed::<MjPreContact>(&mut data.arena, maxcon);
    if has_flex {
        stack_alloc_typed::<i32>(&mut data.arena, maxcon);
    }

    reuse_zero(&mut np.nconbuffer, npair);
    reuse_zero(&mut np.conbuffer, maxcon);
    if has_flex {
        reuse_fill(&mut np.flexbuffer, maxcon, -1_i32);
    } else {
        np.flexbuffer.clear();
    }

    let speculative = speculative_enabled(model);
    for i in 0..npair {
        let conpos = idx(pairbuffer[i].conpos);
        let next_conpos = if i + 1 < npair {
            idx(pairbuffer[i + 1].conpos)
        } else {
            maxcon
        };
        let expected_max = next_conpos - conpos;

        let ncon_pair = match pairbuffer[i].kind {
            PairKind::GeomGeom {
                g1,
                g2,
                ipair,
                sub_g1,
                sub_g2,
                ..
            } => {
                let (g1u, g2u) = (idx(g1), idx(g2));
                let type1 = model.geom_type[g1u];
                let type2 = model.geom_type[g2u];
                let margin = get_margin(model, g1u, g2u, ipair);
                let gap = get_gap(model, g1u, g2u, ipair);
                let con_slice = &mut np.conbuffer[conpos..next_conpos];

                let mut nc = if sub_g1 >= 0 || sub_g2 >= 0 {
                    convex::sub_convex(
                        model,
                        data,
                        con_slice,
                        g1u,
                        sub_g1,
                        g2u,
                        sub_g2,
                        margin + gap,
                    )
                } else if let Some(kind) = collider_kind(type1, type2) {
                    dispatch_geom_geom(kind, model, data, con_slice, g1u, g2u, margin + gap)
                } else {
                    0
                };

                if speculative && sub_g1 < 0 && sub_g2 < 0 {
                    let active = np.conbuffer[conpos..conpos + nc]
                        .iter()
                        .any(|c| c.dist < margin);
                    let min_size = pair_min_size(model, g1u, g2u);
                    if !active
                        && (geom_step_sweep(model, data, g1u, min_size, None, None) > 0.0
                            || geom_step_sweep(model, data, g2u, min_size, None, None) > 0.0)
                    {
                        let mut ccd_con = [MjPreContact::default(); 4];
                        let nccd = continuous::advance_geom_pair(
                            model,
                            data,
                            g1u,
                            g2u,
                            margin,
                            &mut ccd_con,
                        );
                        if nccd > 0 {
                            assert!(
                                nccd <= expected_max,
                                "collision function returned {nccd} contacts, expected at most {expected_max} from pairMaxContact"
                            );
                            np.conbuffer[conpos..conpos + nccd].copy_from_slice(&ccd_con[..nccd]);
                            nc = nccd;
                            if let PairKind::GeomGeom { ref mut spec, .. } = pairbuffer[i].kind {
                                *spec = 1;
                            }
                        }
                    }
                }
                nc
            }
            PairKind::GeomFlex { g, f } => {
                let (gu, fu) = (idx(g), idx(f));
                let margin = assign_margin(model, model.geom_margin[gu] + model.flex_margin[fu]);
                let gap = model.geom_gap[gu] + model.flex_gap[fu];
                let con_slice = &mut np.conbuffer[conpos..next_conpos];
                let flex_slice = &mut np.flexbuffer[conpos..next_conpos];
                if model.geom_type[gu] == (GeomType::Plane as i32) {
                    flex::plane_flex(model, data, con_slice, flex_slice, gu, fu, margin + gap)
                } else if model.geom_type[gu] == (GeomType::Sdf as i32) {
                    sdf::flex_sdf(model, data, con_slice, flex_slice, gu, fu, margin + gap)
                } else {
                    0
                }
            }
            PairKind::GeomElem { g, f, e, sub_g } => {
                let (gu, fu, eu) = (idx(g), idx(f), idx(e));
                let margin = assign_margin(model, model.geom_margin[gu] + model.flex_margin[fu]);
                let gap = model.geom_gap[gu] + model.flex_gap[fu];
                flex::sub_geom_elem(
                    model,
                    data,
                    &mut np.conbuffer[conpos..next_conpos],
                    gu,
                    sub_g,
                    fu,
                    eu,
                    margin + gap,
                )
            }
            PairKind::ElemElem { f1, e1, f2, e2 } => {
                let (f1u, e1u, f2u, e2u) = (idx(f1), idx(e1), idx(f2), idx(e2));
                let margin = if f1u == f2u {
                    0.0
                } else {
                    (assign_margin(model, model.flex_margin[f1u] + model.flex_margin[f2u])
                        + model.flex_gap[f1u])
                        + model.flex_gap[f2u]
                };
                flex::elem_elem(
                    model,
                    data,
                    &mut np.conbuffer[conpos..next_conpos],
                    f1u,
                    e1u,
                    f2u,
                    e2u,
                    margin,
                )
            }
        };

        assert!(
            ncon_pair <= expected_max,
            "collision function returned {ncon_pair} contacts, expected at most {expected_max} from pairMaxContact"
        );
        np.nconbuffer[i] = ncon_pair;
    }

    let mut lastgroup = -1_i32;
    let mut total_demand = data.ncon;
    for i in 0..npair {
        let grp = pairbuffer[i].group;
        if grp >= 0 {
            assert!(grp > lastgroup, "filter group {grp} is not contiguous");
            lastgroup = grp;
            filter_pre_contacts(
                data,
                pairbuffer,
                &mut np.nconbuffer,
                &mut np.conbuffer,
                has_flex.then_some(np.flexbuffer.as_mut_slice()),
                i,
                grp,
                &mut np.selected,
                &mut np.min_dist,
            );
        }
        total_demand = total_demand.saturating_add(to_i32(np.nconbuffer[i]));
    }

    for i in 0..npair {
        let ncon = np.nconbuffer[i];
        if ncon == 0 {
            continue;
        }
        let conpos = idx(pairbuffer[i].conpos);
        let (vert_slice, elem_slice) = match pairbuffer[i].kind {
            PairKind::GeomFlex { g, .. } if model.geom_type[idx(g)] == (GeomType::Plane as i32) => {
                (Some(&np.flexbuffer[conpos..conpos + ncon]), None)
            }
            PairKind::GeomFlex { g, .. } if model.geom_type[idx(g)] == (GeomType::Sdf as i32) => {
                (None, Some(&np.flexbuffer[conpos..conpos + ncon]))
            }
            _ => (None, None),
        };
        if !add_pair_contacts(
            model,
            data,
            &np.conbuffer[conpos..conpos + ncon],
            ncon,
            &pairbuffer[i],
            elem_slice,
            vert_slice,
            total_demand,
        ) {
            break;
        }
    }

    let _ = data.arena.free_stack(stack_mark);
}

/// Run full broadphase, BVH/cell/SAP midphase, narrowphase dispatch, contact group pruning, and
/// arena-backed contact emission (`mj_collision`).
///
/// Clears `data.ncon` and invalidates downstream `efc_*` / `efm_*` state via [`MjData::clear_efc`]
/// on entry, returning early when [`DisableFlags::CONSTRAINT`] or [`DisableFlags::CONTACT`] is set.
///
/// # Panics
/// Panics if internal BVH invariants are violated (e.g., negative leaf `bvh_nodeid` or inverted
/// `flex:body` broadphase pair ordering).
pub fn collision(model: &MjModel, data: &mut MjData) {
    let nexclude = mjsize_usize(model.nexclude);
    let npair = mjsize_usize(model.npair);
    let nbody = mjsize_usize(model.nbody);
    let nflex = mjsize_usize(model.nflex);
    let nbodyflex = nbody + nflex;
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && idx(data.nbody_awake.max(0)) < nbody;

    data.ncon = 0;
    data.clear_efc();

    if model_disabled(model, DisableFlags::CONSTRAINT)
        || model_disabled(model, DisableFlags::CONTACT)
        || nbodyflex < 2
    {
        return;
    }

    if model.vis.global.bvactive != 0 {
        let nbvh = mjsize_usize(model.nbvh);
        data.bvh_active[..nbvh].fill(false);
    }

    with_slot::<DriverScratch, _>(data, SLOT_COLLISION, |data, sc| {
        let stack_mark = data.arena.mark_stack();
        let nmaxpairs = nbodyflex.saturating_mul(nbodyflex.saturating_sub(1)) / 2;
        stack_alloc_typed::<MjPacked32>(&mut data.arena, nmaxpairs);
        reuse_zero(&mut sc.broadphasepair, nmaxpairs);
        let nbfpair = broadphase(model, data, &mut sc.broadphasepair, nmaxpairs, &mut sc.bp);
        let mut last_signature = u32::MAX;

        let mut pairadr = 0_usize;
        let mut exadr = 0_usize;
        let parena_start = data
            .arena
            .align_arena(align_of::<MjcPair>())
            .unwrap_or_else(|_| data.arena.parena());
        sc.pairs.clear();
        let mut arena = PairArena {
            parena_start,
            pairs: &mut sc.pairs,
            npair_attempted: 0,
            ngroup: 0,
        };

        let mut body_stack_init = false;
        let mut body_max_stack = 0_usize;

        for item in sc.broadphasepair.iter().take(nbfpair) {
            let bf1 = item.hi as usize;
            let bf2 = item.lo as usize;
            let signature = (u32::from(item.hi) << 16).wrapping_add(u32::from(item.lo));
            if signature == last_signature {
                continue;
            }
            last_signature = signature;

            let mut merged = false;
            let startadr = pairadr;
            #[allow(clippy::cast_sign_loss)]
            while pairadr < npair && (model.pair_signature[pairadr] as u32) <= signature {
                merged = (model.pair_signature[pairadr] as u32) == signature;
                let g1 = idx(model.pair_geom1[pairadr]);
                let g2 = idx(model.pair_geom2[pairadr]);
                let ipair = to_i32(pairadr);
                if filter_collision_pair(model, data, g1, g2, ipair, false, 0, 0) {
                    push_geom_geom(model, data, &mut arena, g1, g2, ipair);
                }
                pairadr += 1;
            }

            if bf1 >= nbody
                && bf2 >= nbody
                && continuous::ipc_owns_flex_flex(model, bf1 - nbody, bf2 - nbody)
            {
                continue;
            }

            if nexclude > 0 {
                #[allow(clippy::cast_sign_loss)]
                while exadr < nexclude && (model.exclude_signature[exadr] as u32) < signature {
                    exadr += 1;
                }
                #[allow(clippy::cast_sign_loss)]
                if exadr < nexclude && (model.exclude_signature[exadr] as u32) == signature {
                    continue;
                }
            }

            let isbody1 = bf1 < nbody;
            let isbody2 = bf2 < nbody;
            let bvh1 = if isbody1 {
                model.body_bvhadr[bf1]
            } else {
                model.flex_bvhadr[bf1 - nbody]
            };
            let bvh2 = if isbody2 {
                model.body_bvhadr[bf2]
            } else {
                model.flex_bvhadr[bf2 - nbody]
            };

            let cg1 = if isbody1 {
                single_body_geom(model, bf1)
            } else {
                None
            };
            let cg2 = if isbody2 {
                single_body_geom(model, bf2)
            } else {
                None
            };

            if let (Some(g1), Some(g2)) = (cg1, cg2) {
                if filter_collision_pair(model, data, g1, g2, -1, merged, startadr, pairadr) {
                    push_geom_geom(model, data, &mut arena, g1, g2, -1);
                }
            } else if !model_disabled(model, DisableFlags::MIDPHASE)
                && bvh1 >= 0
                && bvh2 >= 0
                && !(speculative_enabled(model)
                    && isbody1
                    && isbody2
                    && body_pair_has_fast_geom(model, data, bf1, bf2))
            {
                if isbody1 && isbody2 && !body_stack_init {
                    let mut top1 = 0_usize;
                    let mut top2 = 0_usize;
                    for b in 0..nbody {
                        let bn = idx(model.body_bvhnum[b]);
                        if bn >= top1 {
                            top2 = top1;
                            top1 = bn;
                        } else if bn > top2 {
                            top2 = bn;
                        }
                    }
                    body_max_stack = top1 + top2;
                    stack_alloc_typed::<[i32; 2]>(&mut data.arena, body_max_stack);
                    reuse_zero(&mut sc.body_stack, body_max_stack.max(1));
                    body_stack_init = true;
                }

                let mut group = -1_i32;
                if isbody1 && !isbody2 {
                    if flex_reducible(model, bf2 - nbody) {
                        group = arena.ngroup;
                        arena.ngroup += model.body_geomnum[bf1];
                    }
                } else if !isbody1
                    && flex_reducible(model, bf1 - nbody)
                    && flex_reducible(model, bf2 - nbody)
                {
                    group = arena.ngroup;
                    arena.ngroup += 1;
                }

                let shared = if isbody1 && isbody2 {
                    Some((sc.body_stack.as_mut_slice(), body_max_stack))
                } else {
                    None
                };
                collide_tree(
                    model,
                    data,
                    &mut arena,
                    bf1,
                    bf2,
                    merged,
                    startadr,
                    pairadr,
                    group,
                    shared,
                    &mut sc.local_tree_stack,
                    &mut sc.pair_sort_buf,
                );
            } else if isbody1 && isbody2 {
                let gnum1 = idx(model.body_geomnum[bf1]);
                let gnum2 = idx(model.body_geomnum[bf2]);
                if gnum1 > 0 && gnum2 > 0 {
                    let geomadr1 = idx(model.body_geomadr[bf1]);
                    let geomadr2 = idx(model.body_geomadr[bf2]);
                    let has_filter = model.callbacks.contact_filter.is_some();
                    for g1 in geomadr1..geomadr1 + gnum1 {
                        if !has_filter && filter_geom_body(model, g1, bf2) {
                            continue;
                        }
                        for g2 in geomadr2..geomadr2 + gnum2 {
                            if !has_filter && filter_geom_pair(model, g1, g2) {
                                continue;
                            }
                            if filter_collision_pair(
                                model, data, g1, g2, -1, merged, startadr, pairadr,
                            ) {
                                push_geom_geom(model, data, &mut arena, g1, g2, -1);
                            }
                        }
                    }
                }
            } else if isbody1 {
                let f = bf2 - nbody;
                let gnum1 = idx(model.body_geomnum[bf1]);
                if gnum1 > 0 {
                    let geomadr1 = idx(model.body_geomadr[bf1]);
                    for g in geomadr1..geomadr1 + gnum1 {
                        if filter_geom_flex(model, g, f)
                            || continuous::ipc_owns_flex_geom(model, f, g)
                        {
                            continue;
                        }
                        let group = if flex_reducible(model, f) {
                            let grp = arena.ngroup;
                            arena.ngroup += 1;
                            grp
                        } else {
                            -1
                        };

                        if model.geom_type[g] == (GeomType::Plane as i32) {
                            push_geom_flex(data, &mut arena, g, f, group);
                            continue;
                        }
                        if model.geom_type[g] == (GeomType::Sdf as i32) {
                            if model.flex_dim[f] == 2 || model.flex_dim[f] == 3 {
                                push_geom_flex(data, &mut arena, g, f, group);
                            }
                            continue;
                        }

                        let elemnum = idx(model.flex_elemnum[f]);
                        for e in 0..elemnum {
                            if is_elem_active(model, f, e) {
                                push_geom_elem(model, data, &mut arena, g, f, e, group);
                            }
                        }
                    }
                }
            } else {
                let f1 = bf1 - nbody;
                let f2 = bf2 - nbody;
                let group = if flex_reducible(model, f1) && flex_reducible(model, f2) {
                    let grp = arena.ngroup;
                    arena.ngroup += 1;
                    grp
                } else {
                    -1
                };

                let elemnum1 = idx(model.flex_elemnum[f1]);
                let elemnum2 = idx(model.flex_elemnum[f2]);
                for e1 in 0..elemnum1 {
                    if is_elem_active(model, f1, e1) {
                        for e2 in 0..elemnum2 {
                            if is_elem_active(model, f2, e2) {
                                push_elem_elem(data, &mut arena, f1, e1, f2, e2, group);
                            }
                        }
                    }
                }
            }
        }
        let _ = data.arena.free_stack(stack_mark);

        while pairadr < npair {
            let g1 = idx(model.pair_geom1[pairadr]);
            let g2 = idx(model.pair_geom2[pairadr]);
            let ipair = to_i32(pairadr);
            if filter_collision_pair(model, data, g1, g2, ipair, false, 0, 0) {
                push_geom_geom(model, data, &mut arena, g1, g2, ipair);
            }
            pairadr += 1;
        }

        for f in 0..nflex {
            if !model.flex_rigid[f] && (model.flex_contype[f] & model.flex_conaffinity[f]) != 0 {
                if !has_awake_dofs(model, data, nbody + f, nbody, sleep_filter) {
                    continue;
                }
                if continuous::ipc_owns_flex_flex(model, f, f) {
                    continue;
                }

                let cellnum = &model.flex_cellnum[3 * f..3 * f + 3];
                let all_excluded = model.flex_interp[f] > 0
                    && cellnum[0] <= 2
                    && cellnum[1] <= 2
                    && cellnum[2] <= 2;
                let selfcollide = model.flex_selfcollide[f];
                if selfcollide != (FlexSelf::None as i32) && !all_excluded {
                    let group = if flex_reducible(model, f) {
                        let grp = arena.ngroup;
                        arena.ngroup += 1;
                        grp
                    } else {
                        -1
                    };

                    if !model_disabled(model, DisableFlags::MIDPHASE)
                        && selfcollide != (FlexSelf::Narrow as i32)
                        && (model.flex_bvhadr[f] >= 0
                            || (selfcollide == (FlexSelf::Auto as i32) && model.flex_interp[f] > 0))
                    {
                        if selfcollide == (FlexSelf::Auto as i32) && model.flex_interp[f] > 0 {
                            collide_flex_cell_pairs(
                                model,
                                data,
                                &mut arena,
                                f,
                                group,
                                &mut sc.flex_cell,
                                &mut sc.pair_sort_buf,
                            );
                        } else if selfcollide == (FlexSelf::Bvh as i32)
                            || (selfcollide == (FlexSelf::Auto as i32) && model.flex_dim[f] == 3)
                        {
                            collide_tree(
                                model,
                                data,
                                &mut arena,
                                nbody + f,
                                nbody + f,
                                false,
                                0,
                                0,
                                group,
                                None,
                                &mut sc.local_tree_stack,
                                &mut sc.pair_sort_buf,
                            );
                        } else {
                            collide_flex_sap_pairs(
                                model,
                                data,
                                &mut arena,
                                f,
                                group,
                                &mut sc.elid,
                                &mut sc.bp,
                            );
                        }
                    } else {
                        let flex_elemnum = idx(model.flex_elemnum[f]);
                        for e1 in 0..flex_elemnum {
                            if is_elem_active(model, f, e1) {
                                for e2 in (e1 + 1)..flex_elemnum {
                                    if is_elem_active(model, f, e2) {
                                        push_self_elem_elem(
                                            model, data, &mut arena, f, e1, e2, group,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let npair_arena = arena.len();
        let npair_attempted = arena.npair_attempted;
        let parena_start = arena.parena_start;
        if npair_attempted > npair_arena {
            warning(data, WarningType::ContactFull, to_i32(npair_attempted));
        }

        if npair_arena > 0 {
            narrowphase(model, data, &mut sc.pairs, parena_start, &mut sc.np);
        }
    });
}

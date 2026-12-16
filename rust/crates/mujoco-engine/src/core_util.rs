// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Core engine utilities: model predicates, kinematic chains, dense & sparse Jacobians,
//! spatial frame velocity/acceleration transforms, flex interpolation & gather/scatter,
//! polynomial/cable/actuator/fluid helpers, and effective-metric predicates
//! (`src/engine/engine_core_util.c` and `src/engine/engine_util_misc.c` port).

#![allow(clippy::many_single_char_names, clippy::similar_names)]

use core::fmt;

use mujoco_types::{
    BiasType, DisableFlags, EnableFlags, GainType, GeomType, Integrator, JointType, MJ_MAXVAL,
    MJ_MINVAL, MJ_NPOLY, MJ_PI, MjContact, MjData, MjModel, ObjType, Real, SameFrame, SolverType,
    TendonType, TrnType, WarningType, WrapType, i32_to_real, usize_to_real,
};

use crate::math::{
    add_to_scl3, add_to3, dist3, dot3, mju_clip, mju_max, mju_min, mul_mat_mat_t3, mul_mat_mat3,
    mul_mat_t_vec, mul_mat_vec, mul_mat_vec3, scl_in_place, sub, sub3,
};
use crate::scratch::reuse_zero;
use crate::sparse::{add_to_sparse_mat, mul_mat_t_vec_sparse, mul_mat_vec_sparse};
use crate::spatial::{cross, cross_motion, mul_quat, quat_2_mat, transform_spatial};

/// Maximum number of lattice node interpolation weights for an interpolated flex point (`mjMAXFLEXINTERPW`).
pub const MJ_MAX_FLEX_INTERP_W: usize = 27;

/// Number of packed upper-triangular scalars per 2D shell bending triangle (`mjSHELL_BEND_SIZE`).
pub const MJ_SHELL_BEND_SIZE: usize = 6;

/// Number of scalars per 1D rod hinge bending record (`mjROD_HINGE_SIZE`).
pub const MJ_ROD_HINGE_SIZE: usize = 10;

/// Local triangle and tetrahedron edge endpoint pairs in compiler stiffness ordering (`mj_stretchEdges`).
pub const MJ_STRETCH_EDGES: [[[usize; 2]; 6]; 2] = [
    [[1, 2], [2, 0], [0, 1], [0, 0], [0, 0], [0, 0]],
    [[0, 1], [1, 2], [2, 0], [2, 3], [0, 3], [1, 3]],
];

/// Error returned by fallible core utility queries and discrete-integrator option checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreUtilError {
    /// Object category has no spatial frame for velocity/acceleration transformation.
    InvalidSpatialObjectType(ObjType),
    /// Unsupported flex interpolation order.
    UnsupportedFlexInterpOrder {
        /// Flex index.
        flex: usize,
        /// Observed `flex_interp` order.
        order: i32,
    },
    /// Invalid option/integrator combination rejected by `mj_checkDiscrete`.
    DiscreteOptionError(&'static str),
}

impl fmt::Display for CoreUtilError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSpatialObjectType(obj) => {
                write!(f, "invalid object type {obj:?} for spatial frame query")
            }
            Self::UnsupportedFlexInterpOrder { flex, order } => {
                write!(f, "unsupported interpolation order {order} on flex {flex}")
            }
            Self::DiscreteOptionError(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for CoreUtilError {}

/// Unpacked 12-parameter ellipsoid fluid interaction record (`mj_readFluidGeomInteraction`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluidGeomInteraction {
    /// Master interaction scale (`coefs[0]`; `0.0` disables ellipsoid fluid on this geom).
    pub interaction_coef: Real,
    /// Quadratic blunt-face drag coefficient (`coefs[1]`).
    pub blunt_drag_coef: Real,
    /// Quadratic slender-side drag coefficient (`coefs[2]`).
    pub slender_drag_coef: Real,
    /// Quadratic angular drag coefficient (`coefs[3]`).
    pub ang_drag_coef: Real,
    /// Kutta circulation lift coefficient (`coefs[4]`).
    pub kutta_lift_coef: Real,
    /// Magnus rotational lift coefficient (`coefs[5]`).
    pub magnus_lift_coef: Real,
    /// Principal added fluid mass `[mx, my, mz]` (`coefs[6..9]`).
    pub virtual_mass: [Real; 3],
    /// Principal added fluid rotational inertia `[ix, iy, iz]` (`coefs[9..12]`).
    pub virtual_inertia: [Real; 3],
}

/// Activation slot offsets for a multi-state DC motor (`mj_dcmotorSlots`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DcMotorSlots {
    /// Slew-rate limited command slot (`-1` if inactive).
    pub slew: i32,
    /// Integral error state slot (`-1` if inactive).
    pub integral: i32,
    /// Winding temperature rise slot (`-1` if inactive).
    pub temperature: i32,
    /// LuGre friction bristle deflection slot (`-1` if inactive).
    pub bristle: i32,
    /// Armature electrical current slot (`-1` if inactive).
    pub current: i32,
    /// Total number of active slots (`actnum`).
    pub num_slots: usize,
}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn mjsize_usize(n: i64) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
const fn to_i32(i: usize) -> i32 {
    i as i32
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

// ------------------------------ Model properties & numerical predicates ------------------------------

/// True when `flag` is set in `model.opt.disableflags` (`mjDISABLED`).
#[inline]
#[must_use]
#[allow(clippy::cast_sign_loss)]
pub const fn model_disabled(model: &MjModel, flag: DisableFlags) -> bool {
    DisableFlags::from_bits_retain(model.opt.disableflags as u32).contains(flag)
}

/// True when `flag` is set in `model.opt.enableflags` (`mjENABLED`).
#[inline]
#[must_use]
#[allow(clippy::cast_sign_loss)]
pub const fn model_enabled(model: &MjModel, flag: EnableFlags) -> bool {
    EnableFlags::from_bits_retain(model.opt.enableflags as u32).contains(flag)
}

/// True when friction cones are pyramidal (`mj_isPyramidal`).
#[inline]
#[must_use]
pub fn is_pyramidal(model: &MjModel) -> bool {
    model.is_pyramidal()
}

/// True when constraint Jacobians use CSR storage (`mj_isSparse`).
#[inline]
#[must_use]
pub fn is_sparse(model: &MjModel) -> bool {
    model.is_sparse()
}

/// True when the active solver uses the dual formulation (`mj_isDual`).
#[inline]
#[must_use]
pub fn is_dual(model: &MjModel) -> bool {
    model.is_dual()
}

/// True when `body` is the root of a 6-DoF free rigid subtree with fixed descendants (`mj_isFreeBody`).
#[inline]
#[must_use]
pub fn is_free_body(model: &MjModel, body: usize) -> bool {
    if model.body_jntnum[body] != 1 {
        return false;
    }
    let jadr = idx(model.body_jntadr[body]);
    if model.jnt_type[jadr] != (JointType::Free as i32) {
        return false;
    }
    let dadr = idx(model.jnt_dofadr[jadr]);
    model.tree_dofnum[idx(model.dof_treeid[dadr])] == 6
}

/// True when the 3 translational `cdof` axes starting at DoF `da` equal the 3x3 identity (`mju_cdofSlideIsEye`).
#[inline]
#[must_use]
#[allow(clippy::float_cmp)]
pub fn cdof_slide_is_eye(cdof: &[Real], da: usize) -> bool {
    let c0 = &cdof[6 * da + 3..6 * da + 6];
    let c1 = &cdof[6 * (da + 1) + 3..6 * (da + 1) + 6];
    let c2 = &cdof[6 * (da + 2) + 3..6 * (da + 2) + 6];
    c0[0] == 1.0
        && c0[1] == 0.0
        && c0[2] == 0.0
        && c1[0] == 0.0
        && c1[1] == 1.0
        && c1[2] == 0.0
        && c2[0] == 0.0
        && c2[1] == 0.0
        && c2[2] == 1.0
}

/// True when every element of `vec` numerically equals `0.0` (`-0.0` included; `mju_isZero`).
#[inline]
#[must_use]
pub fn is_zero(vec: &[Real]) -> bool {
    vec.iter().all(|&v| v == 0.0)
}

/// True when every element of `vec` has all-zero IEEE-754 bits (`+0.0` only; `-0.0` returns `false`,
/// matching `mju_isZeroByte`).
#[inline]
#[must_use]
pub fn is_zero_bits(vec: &[Real]) -> bool {
    vec.iter().all(|v| v.to_bits() == 0)
}

/// True when `x` is `NaN`, infinite, or exceeds `MJ_MAXVAL` in magnitude (`mju_isBad`).
#[inline]
#[must_use]
pub fn is_bad(x: Real) -> bool {
    !x.is_finite() || !(-MJ_MAXVAL..=MJ_MAXVAL).contains(&x)
}

/// Record a runtime diagnostic warning in `data.warning` (`mj_warning`).
#[inline]
pub fn warning(data: &mut MjData, warn_type: WarningType, info: i32) {
    let slot = &mut data.warning[warn_type as usize];
    slot.lastinfo = info;
    slot.number = slot.number.saturating_add(1);
}

/// Wrap an angle in radians into `[-pi, pi]` (`mj_wrapAngle`).
#[inline]
#[must_use]
pub fn wrap_angle(mut angle: Real) -> Real {
    if !(-MJ_PI..=MJ_PI).contains(&angle) {
        angle -= 2.0 * MJ_PI * ((angle + MJ_PI) / (2.0 * MJ_PI)).floor();
    }
    angle
}

// ------------------------------ Constraint Jacobian products ------------------------------

/// Multiply active constraint Jacobian `data.efc_J` by `vec` (`mj_mulJacVec`).
pub fn mul_jac_vec(model: &MjModel, data: &MjData, res: &mut [Real], vec: &[Real]) {
    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);
    if nefc == 0 {
        return;
    }
    if is_sparse(model) {
        mul_mat_vec_sparse(
            res,
            &data.efc_J,
            vec,
            nefc,
            &data.efc_J_rownnz,
            &data.efc_J_rowadr,
            &data.efc_J_colind,
            Some(&data.efc_J_rowsuper),
        );
    } else {
        let nv = mjsize_usize(model.nv);
        mul_mat_vec(res, &data.efc_J, vec, nefc, nv);
    }
}

/// Multiply transposed constraint Jacobian `data.efc_J^T` by `vec` (`mj_mulJacTVec`).
pub fn mul_jac_t_vec(model: &MjModel, data: &MjData, res: &mut [Real], vec: &[Real]) {
    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);
    if nefc == 0 {
        return;
    }
    let nv = mjsize_usize(model.nv);
    if is_sparse(model) {
        mul_mat_t_vec_sparse(
            res,
            &data.efc_J,
            vec,
            nefc,
            nv,
            &data.efc_J_rownnz,
            &data.efc_J_rowadr,
            &data.efc_J_colind,
        );
    } else {
        mul_mat_t_vec(res, &data.efc_J, vec, nefc, nv);
    }
}

// ------------------------------ Kinematic chains & LCA ------------------------------

/// Merge ancestor DoF chains for `b1` and `b2` in ascending DoF order (`mj_mergeChain`).
pub fn merge_chain(
    model: &MjModel,
    mut chain: Option<&mut [i32]>,
    b1: usize,
    b2: usize,
    flg_skipcommon: bool,
) -> usize {
    let bw1 = idx(model.body_weldid[b1]);
    let bw2 = idx(model.body_weldid[b2]);
    if model.body_dofnum[bw1] == 0 && model.body_dofnum[bw2] == 0 {
        return 0;
    }

    let mut da1 = if model.body_dofnum[bw1] > 0 {
        model.body_dofadr[bw1] + model.body_dofnum[bw1] - 1
    } else {
        -1
    };
    let mut da2 = if model.body_dofnum[bw2] > 0 {
        model.body_dofadr[bw2] + model.body_dofnum[bw2] - 1
    } else {
        -1
    };

    let mut nv_out = 0_usize;
    while da1 >= 0 || da2 >= 0 {
        let da = da1.max(da2);
        if flg_skipcommon && da1 == da && da2 == da {
            break;
        }
        if let Some(ref mut c) = chain {
            c[nv_out] = da;
        }
        if da1 == da {
            da1 = model.dof_parentid[idx(da1)];
        }
        if da2 == da {
            da2 = model.dof_parentid[idx(da2)];
        }
        nv_out += 1;
    }

    if let Some(c) = chain {
        c[..nv_out].reverse();
    }
    nv_out
}

fn merge_chain_simple(
    model: &MjModel,
    chain: Option<&mut [i32]>,
    mut b1: usize,
    mut b2: usize,
) -> usize {
    if b1 > b2 {
        core::mem::swap(&mut b1, &mut b2);
    }
    let n1 = idx(model.body_dofnum[b1]);
    let n2 = idx(model.body_dofnum[b2]);
    if n1 == 0 && n2 == 0 {
        return 0;
    }
    if let Some(c) = chain {
        if n1 > 0 {
            let d1 = model.body_dofadr[b1];
            for (i, slot) in c.iter_mut().enumerate().take(n1) {
                *slot = d1 + to_i32(i);
            }
        }
        if n2 > 0 {
            let d2 = model.body_dofadr[b2];
            for (i, slot) in c[n1..n1 + n2].iter_mut().enumerate() {
                *slot = d2 + to_i32(i);
            }
        }
    }
    n1 + n2
}

/// Populate `chain` with the ascending ancestor DoF indices of `body`, returning the count (`mj_bodyChain`).
pub fn body_chain(model: &MjModel, body: usize, chain: &mut [i32]) -> usize {
    if model.body_simple[body] != 0 {
        let dofnum = idx(model.body_dofnum[body]);
        if dofnum > 0 {
            let dadr = model.body_dofadr[body];
            for (i, slot) in chain.iter_mut().take(dofnum).enumerate() {
                *slot = dadr + to_i32(i);
            }
        }
        return dofnum;
    }

    let bw = idx(model.body_weldid[body]);
    if model.body_dofnum[bw] == 0 {
        return 0;
    }
    let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
    let mut nv_out = 0_usize;
    while da >= 0 {
        chain[nv_out] = da;
        nv_out += 1;
        da = model.dof_parentid[idx(da)];
    }
    chain[..nv_out].reverse();
    nv_out
}

/// Lowest common ancestor body index of `b1` and `b2` (`mj_bodyLCA`).
#[inline]
#[must_use]
pub fn body_lca(model: &MjModel, mut b1: usize, mut b2: usize) -> usize {
    while b1 != b2 {
        if b1 > b2 {
            b1 = idx(model.body_parentid[b1]);
        } else {
            b2 = idx(model.body_parentid[b2]);
        }
    }
    b1
}

/// Body index associated with tendon wrap element `wrap_index`, or `None` for pulleys/empty slots (`mj_wrapBodyId`).
#[inline]
#[must_use]
pub fn wrap_body_id(model: &MjModel, wrap_index: usize) -> Option<usize> {
    let objid = usize::try_from(model.wrap_objid[wrap_index]).ok()?;
    match WrapType::try_from(model.wrap_type[wrap_index]) {
        Ok(WrapType::Joint) => usize::try_from(model.jnt_bodyid[objid]).ok(),
        Ok(WrapType::Site) => usize::try_from(model.site_bodyid[objid]).ok(),
        Ok(WrapType::Sphere | WrapType::Cylinder | WrapType::Spool) => {
            usize::try_from(model.geom_bodyid[objid]).ok()
        }
        _ => None,
    }
}

// ------------------------------ Dense & sparse Jacobians ------------------------------

#[inline]
fn write_jac_col(
    jacp: Option<&mut [Real]>,
    jacr: Option<&mut [Real]>,
    cdof: &[Real],
    offset: &[Real; 3],
    col: usize,
    stride: usize,
) {
    if let Some(jr) = jacr {
        jr[col] = cdof[0];
        jr[col + stride] = cdof[1];
        jr[col + 2 * stride] = cdof[2];
    }
    if let Some(jp) = jacp {
        let ang = [cdof[0], cdof[1], cdof[2]];
        let tmp = cross(&ang, offset);
        jp[col] = cdof[3] + tmp[0];
        jp[col + stride] = cdof[4] + tmp[1];
        jp[col + 2 * stride] = cdof[5] + tmp[2];
    }
}

/// Compute `3 x nv` translational (`jacp`) and/or rotational (`jacr`) world-frame Jacobian of
/// `point` attached to `body` (`mj_jac`).
pub fn jac(
    model: &MjModel,
    data: &MjData,
    mut jacp: Option<&mut [Real]>,
    mut jacr: Option<&mut [Real]>,
    point: &[Real; 3],
    body: usize,
) {
    let nv = mjsize_usize(model.nv);
    let mut offset = [0.0 as Real; 3];
    if let Some(ref mut jp) = jacp {
        jp[..3 * nv].fill(0.0);
        let root = idx(model.body_rootid[body]);
        let com = [
            data.subtree_com[3 * root],
            data.subtree_com[3 * root + 1],
            data.subtree_com[3 * root + 2],
        ];
        offset = sub3(point, &com);
    }
    if let Some(ref mut jr) = jacr {
        jr[..3 * nv].fill(0.0);
    }

    let bw = idx(model.body_weldid[body]);
    if model.body_dofnum[bw] == 0 {
        return;
    }

    let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
    while da >= 0 {
        let dau = idx(da);
        write_jac_col(
            jacp.as_deref_mut(),
            jacr.as_deref_mut(),
            &data.cdof[6 * dau..6 * dau + 6],
            &offset,
            dau,
            nv,
        );
        da = model.dof_parentid[dau];
    }
}

/// Compute body regular-frame (`xpos[body]`) Jacobian (`mj_jacBody`).
#[inline]
pub fn jac_body(
    model: &MjModel,
    data: &MjData,
    jacp: Option<&mut [Real]>,
    jacr: Option<&mut [Real]>,
    body: usize,
) {
    let pt = [
        data.xpos[3 * body],
        data.xpos[3 * body + 1],
        data.xpos[3 * body + 2],
    ];
    jac(model, data, jacp, jacr, &pt, body);
}

/// Compute body center-of-mass (`xipos[body]`) Jacobian (`mj_jacBodyCom`).
#[inline]
pub fn jac_body_com(
    model: &MjModel,
    data: &MjData,
    jacp: Option<&mut [Real]>,
    jacr: Option<&mut [Real]>,
    body: usize,
) {
    let pt = [
        data.xipos[3 * body],
        data.xipos[3 * body + 1],
        data.xipos[3 * body + 2],
    ];
    jac(model, data, jacp, jacr, &pt, body);
}

/// Compute subtree center-of-mass translational Jacobian (`3 x nv`) for `body` (`mj_jacSubtreeCom`).
pub fn jac_subtree_com(model: &MjModel, data: &MjData, jacp: &mut [Real], body: usize) {
    let nv = mjsize_usize(model.nv);
    let nbody = mjsize_usize(model.nbody);
    jacp[..3 * nv].fill(0.0);
    if nv == 0 {
        return;
    }

    for b in body..nbody {
        if b > body && idx(model.body_parentid[b]) < body {
            break;
        }
        let bw = idx(model.body_weldid[b]);
        if model.body_dofnum[bw] == 0 {
            continue;
        }
        let mass = model.body_mass[b];
        let pt = [
            data.xipos[3 * b],
            data.xipos[3 * b + 1],
            data.xipos[3 * b + 2],
        ];
        let root = idx(model.body_rootid[b]);
        let com = [
            data.subtree_com[3 * root],
            data.subtree_com[3 * root + 1],
            data.subtree_com[3 * root + 2],
        ];
        let offset = sub3(&pt, &com);
        let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
        while da >= 0 {
            let dau = idx(da);
            let cdof = &data.cdof[6 * dau..6 * dau + 6];
            let ang = [cdof[0], cdof[1], cdof[2]];
            let tmp = cross(&ang, &offset);
            jacp[dau] += (cdof[3] + tmp[0]) * mass;
            jacp[nv + dau] += (cdof[4] + tmp[1]) * mass;
            jacp[2 * nv + dau] += (cdof[5] + tmp[2]) * mass;
            da = model.dof_parentid[dau];
        }
    }
    scl_in_place(&mut jacp[..3 * nv], 1.0 / model.body_subtreemass[body]);
}

/// Compute geom center (`geom_xpos[geom]`) Jacobian (`mj_jacGeom`).
#[inline]
pub fn jac_geom(
    model: &MjModel,
    data: &MjData,
    jacp: Option<&mut [Real]>,
    jacr: Option<&mut [Real]>,
    geom: usize,
) {
    let pt = [
        data.geom_xpos[3 * geom],
        data.geom_xpos[3 * geom + 1],
        data.geom_xpos[3 * geom + 2],
    ];
    jac(model, data, jacp, jacr, &pt, idx(model.geom_bodyid[geom]));
}

/// Compute site center (`site_xpos[site]`) Jacobian (`mj_jacSite`).
#[inline]
pub fn jac_site(
    model: &MjModel,
    data: &MjData,
    jacp: Option<&mut [Real]>,
    jacr: Option<&mut [Real]>,
    site: usize,
) {
    let pt = [
        data.site_xpos[3 * site],
        data.site_xpos[3 * site + 1],
        data.site_xpos[3 * site + 2],
    ];
    jac(model, data, jacp, jacr, &pt, idx(model.site_bodyid[site]));
}

/// Compute translational Jacobian of `point` and rotational rate Jacobian of unit `axis` (`jacr x axis`)
/// attached to `body` (`mj_jacPointAxis`).
pub fn jac_point_axis(
    model: &MjModel,
    data: &MjData,
    jac_point: Option<&mut [Real]>,
    jac_axis: Option<&mut [Real]>,
    point: &[Real; 3],
    axis: &[Real; 3],
    body: usize,
) {
    let nv = mjsize_usize(model.nv);
    if let Some(ja) = jac_axis {
        jac(model, data, jac_point, Some(ja), point, body);
        for i in 0..nv {
            let r0 = ja[i];
            let r1 = ja[nv + i];
            let r2 = ja[2 * nv + i];
            ja[i] = r1 * axis[2] - r2 * axis[1];
            ja[nv + i] = r2 * axis[0] - r0 * axis[2];
            ja[2 * nv + i] = r0 * axis[1] - r1 * axis[0];
        }
    } else {
        jac(model, data, jac_point, None, point, body);
    }
}

/// Compute `3 x nv_chain` sparse Jacobian of `point` on `body` restricted to `chain[..nv_chain]` (`mj_jacSparse`).
#[allow(clippy::too_many_arguments)]
pub fn jac_sparse(
    model: &MjModel,
    data: &MjData,
    mut jacp: Option<&mut [Real]>,
    mut jacr: Option<&mut [Real]>,
    point: &[Real; 3],
    body: usize,
    nv_chain: usize,
    chain: &[i32],
    flg_skipcommon: bool,
) {
    if let Some(ref mut jp) = jacp {
        jp[..3 * nv_chain].fill(0.0);
    }
    if let Some(ref mut jr) = jacr {
        jr[..3 * nv_chain].fill(0.0);
    }

    let root = idx(model.body_rootid[body]);
    let com = [
        data.subtree_com[3 * root],
        data.subtree_com[3 * root + 1],
        data.subtree_com[3 * root + 2],
    ];
    let offset = sub3(point, &com);

    let bw = idx(model.body_weldid[body]);
    if model.body_dofnum[bw] == 0 || nv_chain == 0 {
        return;
    }

    let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
    #[allow(clippy::cast_possible_wrap)]
    let mut ci = (nv_chain as isize) - 1;

    while da >= 0 {
        #[allow(clippy::cast_sign_loss)]
        while ci >= 0 && chain[ci as usize] > da {
            ci -= 1;
        }
        let dau = idx(da);
        #[allow(clippy::cast_sign_loss)]
        if ci < 0 || chain[ci as usize] != da {
            if flg_skipcommon {
                da = model.dof_parentid[dau];
                continue;
            }
            break;
        }
        #[allow(clippy::cast_sign_loss)]
        write_jac_col(
            jacp.as_deref_mut(),
            jacr.as_deref_mut(),
            &data.cdof[6 * dau..6 * dau + 6],
            &offset,
            ci as usize,
            nv_chain,
        );
        da = model.dof_parentid[dau];
    }
}

#[allow(clippy::too_many_arguments)]
fn jac_sparse_simple(
    model: &MjModel,
    data: &MjData,
    mut jacdifp: Option<&mut [Real]>,
    mut jacdifr: Option<&mut [Real]>,
    point: &[Real; 3],
    body: usize,
    flg_second: bool,
    nv_chain: usize,
    start: usize,
) {
    let dofnum = idx(model.body_dofnum[body]);
    if dofnum == 0 {
        return;
    }
    let root = idx(model.body_rootid[body]);
    let com = [
        data.subtree_com[3 * root],
        data.subtree_com[3 * root + 1],
        data.subtree_com[3 * root + 2],
    ];
    let offset = sub3(point, &com);

    let dadr = idx(model.body_dofadr[body]);
    for k in 0..dofnum {
        let ci = start + k;
        let cdof = &data.cdof[6 * (dadr + k)..6 * (dadr + k) + 6];
        if let Some(ref mut jr) = jacdifr {
            if flg_second {
                jr[ci] = cdof[0];
                jr[ci + nv_chain] = cdof[1];
                jr[ci + 2 * nv_chain] = cdof[2];
            } else {
                jr[ci] = -cdof[0];
                jr[ci + nv_chain] = -cdof[1];
                jr[ci + 2 * nv_chain] = -cdof[2];
            }
        }
        if let Some(ref mut jp) = jacdifp {
            let ang = [cdof[0], cdof[1], cdof[2]];
            let tmp = cross(&ang, &offset);
            if flg_second {
                jp[ci] = cdof[3] + tmp[0];
                jp[ci + nv_chain] = cdof[4] + tmp[1];
                jp[ci + 2 * nv_chain] = cdof[5] + tmp[2];
            } else {
                // Negate after summing to preserve exact IEEE-754 `-0.0` parity with C.
                jp[ci] = -(cdof[3] + tmp[0]);
                jp[ci + nv_chain] = -(cdof[4] + tmp[1]);
                jp[ci + 2 * nv_chain] = -(cdof[5] + tmp[2]);
            }
        }
    }
}

/// Compute dense or sparse Jacobian difference `jac(pos2, b2) - jac(pos1, b1)`, returning column
/// count `NV` (`mj_jacDifPair`).
///
/// When all Jacobian output buffers are `None`, performs count-only chain construction.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn jac_dif_pair(
    model: &MjModel,
    data: &MjData,
    mut chain: Option<&mut [i32]>,
    b1: usize,
    b2: usize,
    pos1: &[Real; 3],
    pos2: &[Real; 3],
    mut jac1p: Option<&mut [Real]>,
    mut jac2p: Option<&mut [Real]>,
    mut jacdifp: Option<&mut [Real]>,
    mut jac1r: Option<&mut [Real]>,
    mut jac2r: Option<&mut [Real]>,
    mut jacdifr: Option<&mut [Real]>,
    issparse: bool,
    flg_skipcommon: bool,
) -> usize {
    let nv = mjsize_usize(model.nv);
    if nv == 0 {
        return 0;
    }
    let issimple = b1 != b2 && model.body_simple[b1] != 0 && model.body_simple[b2] != 0;
    let nv_out = if issparse {
        if issimple {
            merge_chain_simple(model, chain.as_deref_mut(), b1, b2)
        } else {
            merge_chain(model, chain.as_deref_mut(), b1, b2, flg_skipcommon)
        }
    } else {
        nv
    };
    if nv_out == 0 {
        return 0;
    }

    if jacdifp.is_none() && jacdifr.is_none() && jac1p.is_none() && jac1r.is_none() {
        return nv_out;
    }

    if issparse {
        if issimple {
            let start1 = if b1 < b2 {
                0
            } else {
                idx(model.body_dofnum[b2])
            };
            let start2 = if b2 < b1 {
                0
            } else {
                idx(model.body_dofnum[b1])
            };
            jac_sparse_simple(
                model,
                data,
                jacdifp.as_deref_mut(),
                jacdifr.as_deref_mut(),
                pos1,
                b1,
                false,
                nv_out,
                start1,
            );
            jac_sparse_simple(
                model, data, jacdifp, jacdifr, pos2, b2, true, nv_out, start2,
            );
        } else {
            let chain_ref = chain.as_deref().unwrap_or(&[]);
            jac_sparse(
                model,
                data,
                jac1p.as_deref_mut(),
                jac1r.as_deref_mut(),
                pos1,
                b1,
                nv_out,
                chain_ref,
                flg_skipcommon,
            );
            jac_sparse(
                model,
                data,
                jac2p.as_deref_mut(),
                jac2r.as_deref_mut(),
                pos2,
                b2,
                nv_out,
                chain_ref,
                flg_skipcommon,
            );
            if let (Some(jdp), Some(j1p), Some(j2p)) = (jacdifp, jac1p, jac2p) {
                sub(
                    &mut jdp[..3 * nv_out],
                    &j2p[..3 * nv_out],
                    &j1p[..3 * nv_out],
                );
            }
            if let (Some(jdr), Some(j1r), Some(j2r)) = (jacdifr, jac1r, jac2r) {
                sub(
                    &mut jdr[..3 * nv_out],
                    &j2r[..3 * nv_out],
                    &j1r[..3 * nv_out],
                );
            }
        }
    } else {
        jac(
            model,
            data,
            jac1p.as_deref_mut(),
            jac1r.as_deref_mut(),
            pos1,
            b1,
        );
        jac(
            model,
            data,
            jac2p.as_deref_mut(),
            jac2r.as_deref_mut(),
            pos2,
            b2,
        );
        if let (Some(jdp), Some(j1p), Some(j2p)) = (jacdifp, jac1p, jac2p) {
            sub(
                &mut jdp[..3 * nv_out],
                &j2p[..3 * nv_out],
                &j1p[..3 * nv_out],
            );
        }
        if let (Some(jdr), Some(j1r), Some(j2r)) = (jacdifr, jac1r, jac2r) {
            sub(
                &mut jdr[..3 * nv_out],
                &j2r[..3 * nv_out],
                &j1r[..3 * nv_out],
            );
        }
    }

    nv_out
}

/// Sort dynamic welded bodies by `treeid`, merging identical welded bodies (summing weights) and
/// returning `None` if two distinct welded bodies share a kinematic tree or exceed `maxn` (`mj_jacDisjointBodies`).
pub fn jac_disjoint_bodies(
    model: &MjModel,
    body: &[i32],
    weight: Option<&[Real]>,
    out_bw: &mut [i32],
    mut out_w: Option<&mut [Real]>,
    maxn: usize,
) -> Option<usize> {
    let mut u = 0_usize;
    for (i, &b_raw) in body.iter().enumerate() {
        let bw_i32 = model.body_weldid[idx(b_raw)];
        let bw = idx(bw_i32);
        if model.body_dofnum[bw] == 0 {
            continue;
        }
        let t = model.body_treeid[bw];

        let mut lo = 0_usize;
        if u > 0 && model.body_treeid[idx(out_bw[u - 1])] < t {
            lo = u;
        } else {
            let mut hi = u;
            while lo < hi {
                let mid = usize::midpoint(lo, hi);
                if model.body_treeid[idx(out_bw[mid])] < t {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
        }

        if lo < u && model.body_treeid[idx(out_bw[lo])] == t {
            if out_bw[lo] == bw_i32 {
                if let (Some(w_in), Some(w_out)) = (weight, out_w.as_deref_mut()) {
                    w_out[lo] += w_in[i];
                }
                continue;
            }
            return None;
        }

        if u >= maxn {
            return None;
        }
        out_bw.copy_within(lo..u, lo + 1);
        out_bw[lo] = bw_i32;
        if let (Some(w_in), Some(w_out)) = (weight, out_w.as_deref_mut()) {
            w_out.copy_within(lo..u, lo + 1);
            w_out[lo] = w_in[i];
        }
        u += 1;
    }
    Some(u)
}

#[allow(clippy::too_many_arguments)]
fn jac_body_sparse_packed(
    model: &MjModel,
    data: &MjData,
    jac_packed: &mut [Real],
    flg_rot: bool,
    point: &[Real; 3],
    body: usize,
    nv_chain: usize,
    chain: &[i32],
) {
    let (jp, jr_tail) = jac_packed.split_at_mut(3 * nv_chain);
    let jr = if flg_rot {
        Some(&mut jr_tail[..3 * nv_chain])
    } else {
        None
    };
    if model.body_simple[body] != 0 {
        jac_sparse_simple(model, data, Some(jp), jr, point, body, true, nv_chain, 0);
    } else {
        jac_sparse(
            model,
            data,
            Some(jp),
            jr,
            point,
            body,
            nv_chain,
            chain,
            false,
        );
    }
}

/// Reusable scratch workspace for [`jac_sum_with_scratch`].
#[derive(Default)]
pub(crate) struct JacSumScratch {
    jtmp: Vec<Real>,
    jac_acc: Vec<Real>,
    buf: Vec<Real>,
    buf_ind: Vec<i32>,
    bodychain: Vec<i32>,
}

/// Zero-allocation scratch variant of [`jac_sum`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn jac_sum_with_scratch(
    model: &MjModel,
    data: &MjData,
    chain: &mut [i32],
    body: &[i32],
    weight: &[Real],
    point: &[Real; 3],
    jacp: &mut [Real],
    mut jacr: Option<&mut [Real]>,
    flg_rot: bool,
    sc: &mut JacSumScratch,
) -> usize {
    let n = body.len().min(weight.len());
    if n == 0 {
        return 0;
    }
    let use_rot = flg_rot && jacr.is_some();
    let nv = mjsize_usize(model.nv);

    if !is_sparse(model) {
        jacp[..3 * nv].fill(0.0);
        if use_rot && let Some(ref mut jr) = jacr {
            jr[..3 * nv].fill(0.0);
        }

        for k in 0..n {
            let w = weight[k];
            let bw = idx(model.body_weldid[idx(body[k])]);
            if w == 0.0 || model.body_dofnum[bw] == 0 {
                continue;
            }
            let root = idx(model.body_rootid[bw]);
            let com = [
                data.subtree_com[3 * root],
                data.subtree_com[3 * root + 1],
                data.subtree_com[3 * root + 2],
            ];
            let offset = sub3(point, &com);
            let mut j = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
            while j >= 0 {
                let ju = idx(j);
                let cdof = &data.cdof[6 * ju..6 * ju + 6];
                if cdof[0] == 0.0 && cdof[1] == 0.0 && cdof[2] == 0.0 {
                    jacp[ju] += w * cdof[3];
                    jacp[ju + nv] += w * cdof[4];
                    jacp[ju + 2 * nv] += w * cdof[5];
                } else {
                    if use_rot && let Some(ref mut jr) = jacr {
                        jr[ju] += w * cdof[0];
                        jr[ju + nv] += w * cdof[1];
                        jr[ju + 2 * nv] += w * cdof[2];
                    }
                    let tmp = cross(&[cdof[0], cdof[1], cdof[2]], &offset);
                    jacp[ju] += w * (cdof[3] + tmp[0]);
                    jacp[ju + nv] += w * (cdof[4] + tmp[1]);
                    jacp[ju + 2 * nv] += w * (cdof[5] + tmp[2]);
                }
                j = model.dof_parentid[ju];
            }
        }
        return nv;
    }

    // Sparse path: attempt O(u) disjoint-tree fast path first (`2 * MJ_MAX_FLEX_INTERP_W = 54`).
    let mut dyn_bw = [0_i32; 2 * MJ_MAX_FLEX_INTERP_W];
    let mut dyn_w = [0.0 as Real; 2 * MJ_MAX_FLEX_INTERP_W];
    if let Some(u) = jac_disjoint_bodies(
        model,
        &body[..n],
        Some(&weight[..n]),
        &mut dyn_bw,
        Some(&mut dyn_w),
        2 * MJ_MAX_FLEX_INTERP_W,
    ) {
        if u == 0 {
            return 0;
        }
        let mut total_nv = 0_usize;
        for &bw_raw in &dyn_bw[..u] {
            let bw = idx(bw_raw);
            if model.body_simple[bw] != 0 {
                total_nv += idx(model.body_dofnum[bw]);
            } else {
                total_nv += body_chain(model, bw, chain);
            }
        }

        let mut pos = 0_usize;
        for k in 0..u {
            let bw = idx(dyn_bw[k]);
            let w = dyn_w[k];
            let simple = model.body_simple[bw];
            if simple == 2 {
                let da = idx(model.body_dofadr[bw]);
                let bnv = idx(model.body_dofnum[bw]);
                for r in 0..bnv {
                    chain[pos + r] = to_i32(da + r);
                    let cdof = &data.cdof[6 * (da + r)..6 * (da + r) + 6];
                    jacp[pos + r] = w * cdof[3];
                    jacp[total_nv + pos + r] = w * cdof[4];
                    jacp[2 * total_nv + pos + r] = w * cdof[5];
                    if use_rot && let Some(ref mut jr) = jacr {
                        jr[pos + r] = 0.0;
                        jr[total_nv + pos + r] = 0.0;
                        jr[2 * total_nv + pos + r] = 0.0;
                    }
                }
                pos += bnv;
            } else if simple != 0 {
                let da = model.body_dofadr[bw];
                let bnv = idx(model.body_dofnum[bw]);
                for r in 0..bnv {
                    chain[pos + r] = da + to_i32(r);
                }
                jac_sparse_simple(
                    model,
                    data,
                    Some(jacp),
                    if use_rot { jacr.as_deref_mut() } else { None },
                    point,
                    bw,
                    true,
                    total_nv,
                    pos,
                );
                if (w - 1.0).abs() > 0.0 {
                    for row in 0..3 {
                        scl_in_place(
                            &mut jacp[row * total_nv + pos..row * total_nv + pos + bnv],
                            w,
                        );
                    }
                    if use_rot && let Some(ref mut jr) = jacr {
                        for row in 0..3 {
                            scl_in_place(
                                &mut jr[row * total_nv + pos..row * total_nv + pos + bnv],
                                w,
                            );
                        }
                    }
                }
                pos += bnv;
            } else {
                let bnv = body_chain(model, bw, &mut chain[pos..]);
                for row in 0..3 {
                    jacp[row * total_nv + pos..row * total_nv + pos + bnv].fill(0.0);
                }
                if use_rot && let Some(ref mut jr) = jacr {
                    for row in 0..3 {
                        jr[row * total_nv + pos..row * total_nv + pos + bnv].fill(0.0);
                    }
                }
                if model.body_dofnum[bw] != 0 && bnv != 0 {
                    let root = idx(model.body_rootid[bw]);
                    let com = [
                        data.subtree_com[3 * root],
                        data.subtree_com[3 * root + 1],
                        data.subtree_com[3 * root + 2],
                    ];
                    let offset = sub3(point, &com);
                    let sub_chain = &chain[pos..pos + bnv];
                    let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
                    #[allow(clippy::cast_possible_wrap)]
                    let mut ci = (bnv as isize) - 1;
                    while da >= 0 {
                        #[allow(clippy::cast_sign_loss)]
                        while ci >= 0 && sub_chain[ci as usize] > da {
                            ci -= 1;
                        }
                        let dau = idx(da);
                        #[allow(clippy::cast_sign_loss)]
                        if ci < 0 || sub_chain[ci as usize] != da {
                            break;
                        }
                        #[allow(clippy::cast_sign_loss)]
                        write_jac_col(
                            Some(jacp),
                            if use_rot { jacr.as_deref_mut() } else { None },
                            &data.cdof[6 * dau..6 * dau + 6],
                            &offset,
                            pos + (ci as usize),
                            total_nv,
                        );
                        da = model.dof_parentid[dau];
                    }
                }
                for row in 0..3 {
                    scl_in_place(
                        &mut jacp[row * total_nv + pos..row * total_nv + pos + bnv],
                        w,
                    );
                }
                if use_rot && let Some(ref mut jr) = jacr {
                    for row in 0..3 {
                        scl_in_place(&mut jr[row * total_nv + pos..row * total_nv + pos + bnv], w);
                    }
                }
                pos += bnv;
            }
        }
        return total_nv;
    }

    // General sparse merge when multiple bodies share a kinematic tree.
    let nrow = if use_rot { 6 } else { 3 };
    reuse_zero(&mut sc.jtmp, nrow * nv);
    reuse_zero(&mut sc.jac_acc, nrow * nv);
    reuse_zero(&mut sc.buf, nrow * nv);
    reuse_zero(&mut sc.buf_ind, nv);
    reuse_zero(&mut sc.bodychain, nv);

    let mut total_nv = body_chain(model, idx(body[0]), chain);
    if total_nv > 0 {
        jac_body_sparse_packed(
            model,
            data,
            &mut sc.jac_acc,
            use_rot,
            point,
            idx(body[0]),
            total_nv,
            &chain[..total_nv],
        );
        scl_in_place(&mut sc.jac_acc[..nrow * total_nv], weight[0]);
    }

    for i in 1..n {
        let body_nv = body_chain(model, idx(body[i]), &mut sc.bodychain);
        if body_nv == 0 {
            continue;
        }
        jac_body_sparse_packed(
            model,
            data,
            &mut sc.jtmp,
            use_rot,
            point,
            idx(body[i]),
            body_nv,
            &sc.bodychain[..body_nv],
        );
        total_nv = add_to_sparse_mat(
            &mut sc.jac_acc,
            &sc.jtmp,
            nv,
            nrow,
            weight[i],
            total_nv,
            body_nv,
            chain,
            &sc.bodychain[..body_nv],
            &mut sc.buf,
            &mut sc.buf_ind,
        );
    }

    if total_nv > 0 {
        jacp[..3 * total_nv].copy_from_slice(&sc.jac_acc[..3 * total_nv]);
        if use_rot && let Some(jr) = jacr {
            jr[..3 * total_nv].copy_from_slice(&sc.jac_acc[3 * total_nv..6 * total_nv]);
        }
    }
    total_nv
}

/// Compute dense or sparse weighted sum of multiple body Jacobians evaluated at `point`, returning
/// column count `NV` (`mj_jacSum`).
#[allow(clippy::too_many_arguments)]
pub fn jac_sum(
    model: &MjModel,
    data: &MjData,
    chain: &mut [i32],
    body: &[i32],
    weight: &[Real],
    point: &[Real; 3],
    jacp: &mut [Real],
    jacr: Option<&mut [Real]>,
    flg_rot: bool,
) -> usize {
    let mut sc = JacSumScratch::default();
    jac_sum_with_scratch(
        model, data, chain, body, weight, point, jacp, jacr, flg_rot, &mut sc,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn add_jac_dot_col(
    jacp: Option<&mut [Real]>,
    jacr: Option<&mut [Real]>,
    cdof: &[Real],
    cdof_dot: &[Real; 6],
    offset: &[Real; 3],
    pvel: &[Real; 6],
    col: usize,
    stride: usize,
) {
    if let Some(jr) = jacr {
        jr[col] += cdof_dot[0];
        jr[col + stride] += cdof_dot[1];
        jr[col + 2 * stride] += cdof_dot[2];
    }
    if let Some(jp) = jacp {
        let tmp1 = cross(&[cdof_dot[0], cdof_dot[1], cdof_dot[2]], offset);
        let tmp2 = cross(&[cdof[0], cdof[1], cdof[2]], &[pvel[3], pvel[4], pvel[5]]);
        jp[col] += (cdof_dot[3] + tmp1[0]) + tmp2[0];
        jp[col + stride] += (cdof_dot[4] + tmp1[1]) + tmp2[1];
        jp[col + 2 * stride] += (cdof_dot[5] + tmp1[2]) + tmp2[2];
    }
}

#[inline]
fn effective_cdof_dot(model: &MjModel, data: &MjData, da: usize) -> [Real; 6] {
    let jnt = idx(model.dof_jntid[da]);
    let jtype = JointType::try_from(model.jnt_type[jnt]);
    let dofadr = idx(model.jnt_dofadr[jnt]);
    let is_quat = matches!(jtype, Ok(JointType::Ball))
        || (matches!(jtype, Ok(JointType::Free)) && da >= dofadr + 3);
    if is_quat {
        let db = idx(model.dof_bodyid[da]);
        let cvel = slice6(&data.cvel, 6 * db);
        let cdof = slice6(&data.cdof, 6 * da);
        cross_motion(&cvel, &cdof)
    } else {
        slice6(&data.cdof_dot, 6 * da)
    }
}

/// Compute `3 x nv` dense Jacobian time derivative of `point` attached to `body` (`mj_jacDot`).
pub fn jac_dot(
    model: &MjModel,
    data: &MjData,
    mut jacp: Option<&mut [Real]>,
    mut jacr: Option<&mut [Real]>,
    point: &[Real; 3],
    body: usize,
) {
    let nv = mjsize_usize(model.nv);
    let mut offset = [0.0 as Real; 3];
    let mut pvel = [0.0 as Real; 6];
    if let Some(ref mut jp) = jacp {
        jp[..3 * nv].fill(0.0);
        let root = idx(model.body_rootid[body]);
        let com = slice3(&data.subtree_com, 3 * root);
        offset = sub3(point, &com);
        let cvel_b = slice6(&data.cvel, 6 * body);
        pvel = transform_spatial(&cvel_b, false, point, &com, None);
    }
    if let Some(ref mut jr) = jacr {
        jr[..3 * nv].fill(0.0);
    }

    let bw = idx(model.body_weldid[body]);
    if model.body_dofnum[bw] == 0 {
        return;
    }

    let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
    while da >= 0 {
        let dau = idx(da);
        let cdot = effective_cdof_dot(model, data, dau);
        add_jac_dot_col(
            jacp.as_deref_mut(),
            jacr.as_deref_mut(),
            &data.cdof[6 * dau..6 * dau + 6],
            &cdot,
            &offset,
            &pvel,
            dau,
            nv,
        );
        da = model.dof_parentid[dau];
    }
}

/// Compute `3 x nv_chain` sparse Jacobian time derivative of `point` on `body` restricted to `chain` (`mj_jacDotSparse`).
#[allow(clippy::too_many_arguments)]
pub fn jac_dot_sparse(
    model: &MjModel,
    data: &MjData,
    mut jacp: Option<&mut [Real]>,
    mut jacr: Option<&mut [Real]>,
    point: &[Real; 3],
    body: usize,
    nv_chain: usize,
    chain: &[i32],
    flg_skipcommon: bool,
) {
    let mut offset = [0.0 as Real; 3];
    let mut pvel = [0.0 as Real; 6];
    if let Some(ref mut jp) = jacp {
        jp[..3 * nv_chain].fill(0.0);
        let root = idx(model.body_rootid[body]);
        let com = slice3(&data.subtree_com, 3 * root);
        offset = sub3(point, &com);
        let cvel_b = slice6(&data.cvel, 6 * body);
        pvel = transform_spatial(&cvel_b, false, point, &com, None);
    }
    if let Some(ref mut jr) = jacr {
        jr[..3 * nv_chain].fill(0.0);
    }

    let bw = idx(model.body_weldid[body]);
    if model.body_dofnum[bw] == 0 || nv_chain == 0 {
        return;
    }

    let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
    #[allow(clippy::cast_possible_wrap)]
    let mut ci = (nv_chain as isize) - 1;
    while da >= 0 {
        #[allow(clippy::cast_sign_loss)]
        while ci >= 0 && chain[ci as usize] > da {
            ci -= 1;
        }
        let dau = idx(da);
        #[allow(clippy::cast_sign_loss)]
        if ci < 0 || chain[ci as usize] != da {
            if flg_skipcommon {
                da = model.dof_parentid[dau];
                continue;
            }
            break;
        }
        let cdot = effective_cdof_dot(model, data, dau);
        #[allow(clippy::cast_sign_loss)]
        add_jac_dot_col(
            jacp.as_deref_mut(),
            jacr.as_deref_mut(),
            &data.cdof[6 * dau..6 * dau + 6],
            &cdot,
            &offset,
            &pvel,
            ci as usize,
            nv_chain,
        );
        da = model.dof_parentid[dau];
    }
}

/// Compute `3 x nv` subtree angular momentum matrix about `data.subtree_com[body]` (`mj_angmomMat`).
pub fn angmom_mat(model: &MjModel, data: &MjData, mat: &mut [Real], body: usize) {
    let nv = mjsize_usize(model.nv);
    let nbody = mjsize_usize(model.nbody);
    mat[..3 * nv].fill(0.0);
    if nv == 0 {
        return;
    }

    let subtree_com = [
        data.subtree_com[3 * body],
        data.subtree_com[3 * body + 1],
        data.subtree_com[3 * body + 2],
    ];

    for b in body..nbody {
        if b > body && idx(model.body_parentid[b]) < body {
            break;
        }
        let bw = idx(model.body_weldid[b]);
        if model.body_dofnum[bw] == 0 {
            continue;
        }
        let ximat = slice9(&data.ximat, 9 * b);
        let inertia = [
            model.body_inertia[3 * b],
            0.0,
            0.0,
            0.0,
            model.body_inertia[3 * b + 1],
            0.0,
            0.0,
            0.0,
            model.body_inertia[3 * b + 2],
        ];
        let tmp1 = mul_mat_mat3(&ximat, &inertia);
        let tmp2 = mul_mat_mat_t3(&tmp1, &ximat);

        let xipos = [
            data.xipos[3 * b],
            data.xipos[3 * b + 1],
            data.xipos[3 * b + 2],
        ];
        let com = sub3(&xipos, &subtree_com);
        let com_mat = [
            0.0, -com[2], com[1], com[2], 0.0, -com[0], -com[1], com[0], 0.0,
        ];
        let root = idx(model.body_rootid[b]);
        let root_com = [
            data.subtree_com[3 * root],
            data.subtree_com[3 * root + 1],
            data.subtree_com[3 * root + 2],
        ];
        let offset = sub3(&xipos, &root_com);
        let mass = model.body_mass[b];

        let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
        while da >= 0 {
            let dau = idx(da);
            let cdof = &data.cdof[6 * dau..6 * dau + 6];
            let jr = [cdof[0], cdof[1], cdof[2]];
            let cr = cross(&jr, &offset);
            let jp = [cdof[3] + cr[0], cdof[4] + cr[1], cdof[5] + cr[2]];

            for i in 0..3 {
                let mut t1: Real = 0.0;
                let mut t2: Real = 0.0;
                for k in 0..3 {
                    let a1 = tmp2[3 * i + k];
                    if a1 != 0.0 {
                        t1 += jr[k] * a1;
                    }
                    let a2 = com_mat[3 * i + k];
                    if a2 != 0.0 {
                        t2 += jp[k] * a2;
                    }
                }
                t2 *= mass;
                mat[i * nv + dau] += t1;
                mat[i * nv + dau] += t2;
            }
            da = model.dof_parentid[dau];
        }
    }
}

// ------------------------------ Spatial frame velocity, acceleration & local2Global ------------------------------

type SpatialFrame = (usize, [Real; 3], Option<[Real; 9]>);

fn object_frame(
    model: &MjModel,
    data: &MjData,
    obj_type: ObjType,
    obj_id: usize,
    flg_local: bool,
) -> Result<SpatialFrame, CoreUtilError> {
    match obj_type {
        ObjType::Body => Ok((
            obj_id,
            slice3(&data.xipos, 3 * obj_id),
            flg_local.then(|| slice9(&data.ximat, 9 * obj_id)),
        )),
        ObjType::XBody => Ok((
            obj_id,
            slice3(&data.xpos, 3 * obj_id),
            flg_local.then(|| slice9(&data.xmat, 9 * obj_id)),
        )),
        ObjType::Geom => Ok((
            idx(model.geom_bodyid[obj_id]),
            slice3(&data.geom_xpos, 3 * obj_id),
            flg_local.then(|| slice9(&data.geom_xmat, 9 * obj_id)),
        )),
        ObjType::Site => Ok((
            idx(model.site_bodyid[obj_id]),
            slice3(&data.site_xpos, 3 * obj_id),
            flg_local.then(|| slice9(&data.site_xmat, 9 * obj_id)),
        )),
        ObjType::Camera => Ok((
            idx(model.cam_bodyid[obj_id]),
            slice3(&data.cam_xpos, 3 * obj_id),
            flg_local.then(|| slice9(&data.cam_xmat, 9 * obj_id)),
        )),
        other => Err(CoreUtilError::InvalidSpatialObjectType(other)),
    }
}

/// Compute 6D spatial `[angular; linear]` velocity of `(obj_type, obj_id)` in object-centered
/// world (`flg_local = false`) or local (`flg_local = true`) coordinates (`mj_objectVelocity`).
///
/// # Errors
/// Returns [`CoreUtilError::InvalidSpatialObjectType`] if `obj_type` is not `Body`, `XBody`, `Geom`, `Site`, or `Camera`.
pub fn object_velocity(
    model: &MjModel,
    data: &MjData,
    obj_type: ObjType,
    obj_id: usize,
    flg_local: bool,
) -> Result<[Real; 6], CoreUtilError> {
    let (body_id, pos, rot) = object_frame(model, data, obj_type, obj_id, flg_local)?;
    if model.body_dofnum[idx(model.body_weldid[body_id])] == 0 {
        return Ok([0.0; 6]);
    }
    let root = idx(model.body_rootid[body_id]);
    let com = slice3(&data.subtree_com, 3 * root);
    let cvel = slice6(&data.cvel, 6 * body_id);
    Ok(transform_spatial(&cvel, false, &pos, &com, rot.as_ref()))
}

/// Compute world-frame `(linear, angular)` material surface velocity of `geom_id` at `point` (`mj_geomSurfaceVelocity`).
#[must_use]
pub fn geom_surface_velocity(
    model: &MjModel,
    data: &MjData,
    geom_id: usize,
    point: &[Real; 3],
) -> ([Real; 3], [Real; 3]) {
    let sv = &model.geom_surfacevel[6 * geom_id..6 * geom_id + 6];
    let xmat = slice9(&data.geom_xmat, 9 * geom_id);
    let mut linear = mul_mat_vec3(&xmat, &[sv[0], sv[1], sv[2]]);
    let angular = mul_mat_vec3(&xmat, &[sv[3], sv[4], sv[5]]);
    let gpos = slice3(&data.geom_xpos, 3 * geom_id);
    let arm = sub3(point, &gpos);
    let wxr = cross(&angular, &arm);
    add_to3(&mut linear, &wxr);
    (linear, angular)
}

/// Compute 6D spatial `[angular; linear]` acceleration of `(obj_type, obj_id)` including rotating-frame
/// Coriolis acceleration (`mj_objectAcceleration`).
///
/// # Errors
/// Returns [`CoreUtilError::InvalidSpatialObjectType`] if `obj_type` has no spatial frame.
pub fn object_acceleration(
    model: &MjModel,
    data: &MjData,
    obj_type: ObjType,
    obj_id: usize,
    flg_local: bool,
) -> Result<[Real; 6], CoreUtilError> {
    let (body_id, pos, rot) = object_frame(model, data, obj_type, obj_id, flg_local)?;
    let root = idx(model.body_rootid[body_id]);
    let com = slice3(&data.subtree_com, 3 * root);
    let cacc = slice6(&data.cacc, 6 * body_id);
    let mut res = transform_spatial(&cacc, false, &pos, &com, rot.as_ref());

    if model.body_dofnum[idx(model.body_weldid[body_id])] == 0 {
        return Ok(res);
    }

    let cvel = slice6(&data.cvel, 6 * body_id);
    let vel = transform_spatial(&cvel, false, &pos, &com, rot.as_ref());
    let correction = cross(&[vel[0], vel[1], vel[2]], &[vel[3], vel[4], vel[5]]);
    res[3] += correction[0];
    res[4] += correction[1];
    res[5] += correction[2];
    Ok(res)
}

/// Map local `(pos, quat)` attached to `body` into global `(xpos, xmat)` respecting `sameframe` (`mj_local2Global`).
pub fn local_2_global(
    data: &MjData,
    xpos: Option<&mut [Real; 3]>,
    xmat: Option<&mut [Real; 9]>,
    pos: Option<&[Real; 3]>,
    quat: Option<&[Real; 4]>,
    body: usize,
    sameframe: SameFrame,
) {
    if let (Some(xp), Some(p)) = (xpos, pos) {
        match sameframe {
            SameFrame::None | SameFrame::BodyRot | SameFrame::InertiaRot => {
                let bmat = slice9(&data.xmat, 9 * body);
                let bpos = slice3(&data.xpos, 3 * body);
                let mut g = mul_mat_vec3(&bmat, p);
                add_to3(&mut g, &bpos);
                *xp = g;
            }
            SameFrame::Body => {
                xp.copy_from_slice(&data.xpos[3 * body..3 * body + 3]);
            }
            SameFrame::Inertia => {
                xp.copy_from_slice(&data.xipos[3 * body..3 * body + 3]);
            }
        }
    }

    if let (Some(xm), Some(q)) = (xmat, quat) {
        match sameframe {
            SameFrame::None => {
                let bquat = slice4(&data.xquat, 4 * body);
                let gq = mul_quat(&bquat, q);
                *xm = quat_2_mat(&gq);
            }
            SameFrame::Body | SameFrame::BodyRot => {
                xm.copy_from_slice(&data.xmat[9 * body..9 * body + 9]);
            }
            SameFrame::Inertia | SameFrame::InertiaRot => {
                xm.copy_from_slice(&data.ximat[9 * body..9 * body + 9]);
            }
        }
    }
}

// ------------------------------ Polynomials, simplex weights, fluid & DC motor helpers ------------------------------

/// Evaluate polynomial stiffness/damping factor `linear + poly[0]*u + poly[1]*u^2` where `u = |x|`
/// if `flg_odd` else `x` (`mju_polyForce`).
#[inline]
#[must_use]
pub fn poly_force(linear: Real, poly: &[Real], x: Real, flg_odd: bool) -> Real {
    let u = if flg_odd { x.abs() } else { x };
    let mut res = linear;
    let mut xpow: Real = 1.0;
    for &p in poly {
        xpow *= u;
        res += p * xpow;
    }
    res
}

/// Evaluate derivative `d/dx (x * poly_force(linear, poly, x, flg_odd))` (`mjd_xPolyForce`).
#[inline]
#[must_use]
pub fn x_poly_force(linear: Real, poly: &[Real], x: Real, flg_odd: bool) -> Real {
    let u = if flg_odd { x.abs() } else { x };
    let mut res = linear;
    let mut xpow: Real = 1.0;
    for (i, &p) in poly.iter().enumerate() {
        xpow *= u;
        res += (usize_to_real(i + 2) * p) * xpow;
    }
    res
}

/// Evaluate potential energy integral `int_0^x t * poly_force(linear, poly, t, flg_odd) dt` (`mju_polyPotential`).
#[inline]
#[must_use]
pub fn poly_potential(linear: Real, poly: &[Real], x: Real, flg_odd: bool) -> Real {
    let u = if flg_odd { x.abs() } else { x };
    let mut res = linear * (u * u) / 2.0;
    let mut xpow = u;
    for (i, &p) in poly.iter().enumerate() {
        xpow *= u;
        res += (p / usize_to_real(i + 3)) * (xpow * u);
    }
    res
}

/// Smooth quintic `[0, 1]` sigmoid `6*x^5 - 15*x^4 + 10*x^3` (`mju_sigmoid`).
#[inline]
#[must_use]
pub fn sigmoid(x: Real) -> Real {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)
    }
}

/// Barycentric coordinates `[w_a, w_b, w_c]` of the point on triangle `(a, b, c)` closest to `p` (`mjc_triWeights`).
#[must_use]
pub fn tri_weights(p: &[Real; 3], a: &[Real; 3], b: &[Real; 3], c: &[Real; 3]) -> [Real; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let bp = sub3(p, b);
    let cp = sub3(p, c);

    let d1 = dot3(&ab, &ap);
    let d2 = dot3(&ac, &ap);
    let d3 = dot3(&ab, &bp);
    let d4 = dot3(&ac, &bp);
    let d5 = dot3(&ab, &cp);
    let d6 = dot3(&ac, &cp);

    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }

    let va = d3 * d6 - d5 * d4;
    let vb = d5 * d2 - d1 * d6;
    let vc = d1 * d4 - d3 * d2;

    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && d1 > d3 {
        let t = d1 / (d1 - d3);
        return [1.0 - t, t, 0.0];
    }
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && d2 > d6 {
        let t = d2 / (d2 - d6);
        return [1.0 - t, 0.0, t];
    }
    let d43 = d4 - d3;
    let d56 = d5 - d6;
    if va <= 0.0 && d43 >= 0.0 && d56 >= 0.0 && d43 + d56 > 0.0 {
        let t = d43 / (d43 + d56);
        return [0.0, 1.0 - t, t];
    }

    let denom = va + vb + vc;
    if denom <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let inv = 1.0 / denom;
    let t = vb * inv;
    let u = vc * inv;
    [1.0 - t - u, t, u]
}

#[inline]
fn clamp_seg_pair(s: Real, t: Real, s0: Real, s1: Real) -> (Real, Real) {
    if t < 0.0 {
        (mju_clip(s0, 0.0, 1.0), 0.0)
    } else if t > 1.0 {
        (mju_clip(s1, 0.0, 1.0), 1.0)
    } else {
        (s, t)
    }
}

/// Closest-point line parameters `w = [s1, t1, s2, t2]` in `[0, 1]` between segment `AB`
/// (`a + s * (b - a)`) and segment `CD` (`c + t * (d - c)`) (`mjc_segWeights`).
///
/// Returns `1` for skew/degenerate segments (populating `w[0..2]`) or `2` for near-parallel
/// segments (populating both `w[0..2]` and `w[2..4]`).
pub fn seg_weights(
    w: &mut [Real; 4],
    a: &[Real; 3],
    b: &[Real; 3],
    c: &[Real; 3],
    d: &[Real; 3],
) -> usize {
    const SIN2: Real = 1e-8;

    let ab = sub3(b, a);
    let cd = sub3(d, c);
    let ca = sub3(a, c);

    let dot1 = dot3(&ab, &ab);
    let dot2 = dot3(&cd, &cd);
    let dot3_val = dot3(&cd, &ca);
    let dot4 = dot3(&ab, &ca);
    let dot5 = dot3(&ab, &cd);

    if dot1 <= MJ_MINVAL && dot2 <= MJ_MINVAL {
        w[0] = 0.0;
        w[1] = 0.0;
        return 1;
    }
    if dot1 <= MJ_MINVAL {
        w[0] = 0.0;
        w[1] = mju_clip(dot3_val / dot2, 0.0, 1.0);
        return 1;
    }
    if dot2 <= MJ_MINVAL {
        w[0] = mju_clip(-dot4 / dot1, 0.0, 1.0);
        w[1] = 0.0;
        return 1;
    }

    let s0 = -dot4 / dot1;
    let s1 = (dot5 - dot4) / dot1;

    let cr = cross(&ab, &cd);
    let det = dot3(&cr, &cr);

    if det > SIN2 * dot1 * dot2 {
        let cross_ca = cross(&cd, &ca);
        let s = mju_clip(dot3(&cr, &cross_ca) / det, 0.0, 1.0);
        let (ws, wt) = clamp_seg_pair(s, (dot5 * s + dot3_val) / dot2, s0, s1);
        w[0] = ws;
        w[1] = wt;
        return 1;
    }

    let (ws1, wt1) = clamp_seg_pair(0.0, dot3_val / dot2, s0, s1);
    let (ws2, wt2) = clamp_seg_pair(1.0, (dot5 + dot3_val) / dot2, s0, s1);
    w[0] = ws1;
    w[1] = wt1;
    w[2] = ws2;
    w[3] = wt2;
    2
}

#[allow(clippy::cast_precision_loss)]
fn simplex_weights(w: &mut [Real; 4], p: &[Real; 3], x: &[[Real; 3]], n: usize) {
    match n {
        1 => {
            w[0] = 1.0;
        }
        2 => {
            let ab = sub3(&x[1], &x[0]);
            let ap = sub3(p, &x[0]);
            let len2 = dot3(&ab, &ab);
            let t = if len2 > MJ_MINVAL {
                mju_clip(dot3(&ap, &ab) / len2, 0.0, 1.0)
            } else {
                0.0
            };
            w[0] = 1.0 - t;
            w[1] = t;
        }
        3 => {
            let tw = tri_weights(p, &x[0], &x[1], &x[2]);
            w[0] = tw[0];
            w[1] = tw[1];
            w[2] = tw[2];
        }
        _ => {
            const FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
            let e1 = sub3(&x[1], &x[0]);
            let e2 = sub3(&x[2], &x[0]);
            let e3 = sub3(&x[3], &x[0]);
            let ep = sub3(p, &x[0]);
            let mut c = cross(&e2, &e3);
            let det = dot3(&e1, &c);
            if det.abs() > MJ_MINVAL {
                w[1] = dot3(&ep, &c) / det;
                c = cross(&ep, &e3);
                w[2] = dot3(&e1, &c) / det;
                c = cross(&e2, &ep);
                w[3] = dot3(&e1, &c) / det;
                w[0] = 1.0 - w[1] - w[2] - w[3];
                if w[0] >= 0.0
                    && w[1] >= 0.0
                    && w[2] >= 0.0
                    && w[3] >= 0.0
                    && !w.iter().any(|&wi| is_bad(wi))
                {
                    return;
                }
            }

            let mut mindist = MJ_MAXVAL;
            *w = [0.25; 4];
            for (i, face) in FACES.iter().enumerate() {
                let wf = tri_weights(p, &x[face[0]], &x[face[1]], &x[face[2]]);
                let mut cp = [0.0 as Real; 3];
                for k in 0..3 {
                    add_to_scl3(&mut cp, &x[face[k]], wf[k]);
                }
                let dist = dist3(&cp, p);
                if dist < mindist {
                    mindist = dist;
                    w[i] = 0.0;
                    for k in 0..3 {
                        w[face[k]] = wf[k];
                    }
                }
            }
        }
    }

    if w[..n].iter().any(|&wi| is_bad(wi)) {
        let unif = 1.0 / usize_to_real(n);
        for slot in &mut w[..n] {
            *slot = unif;
        }
    }
}

/// Effective ellipsoid semi-axes `[sx, sy, sz]` of a geom for fluid interaction (`mju_geomSemiAxes`).
#[inline]
#[must_use]
pub fn geom_semi_axes(geom_size: &[Real; 3], geom_type: GeomType) -> [Real; 3] {
    match geom_type {
        GeomType::Sphere => [geom_size[0], geom_size[0], geom_size[0]],
        GeomType::Capsule => [geom_size[0], geom_size[0], geom_size[1] + geom_size[0]],
        GeomType::Cylinder => [geom_size[0], geom_size[0], geom_size[1]],
        _ => *geom_size,
    }
}

/// Unpack a 12-scalar `geom_fluid` slice into [`FluidGeomInteraction`] (`mj_readFluidGeomInteraction`).
#[inline]
#[must_use]
pub fn read_fluid_geom_interaction(coefs: &[Real]) -> FluidGeomInteraction {
    FluidGeomInteraction {
        interaction_coef: coefs[0],
        blunt_drag_coef: coefs[1],
        slender_drag_coef: coefs[2],
        ang_drag_coef: coefs[3],
        kutta_lift_coef: coefs[4],
        magnus_lift_coef: coefs[5],
        virtual_mass: [coefs[6], coefs[7], coefs[8]],
        virtual_inertia: [coefs[9], coefs[10], coefs[11]],
    }
}

/// Compute activation state slot offsets for a DC motor (`mj_dcmotorSlots`).
#[inline]
#[must_use]
pub fn dcmotor_slots(dynprm: &[Real], gainprm: &[Real]) -> DcMotorSlots {
    let mut num = 0_usize;
    let mut next = || {
        let cur = to_i32(num);
        num += 1;
        cur
    };
    let slew = if dynprm[7] > 0.0 { next() } else { -1 };
    let integral = if gainprm[5] > 0.0 { next() } else { -1 };
    let temperature = if dynprm[2] > 0.0 { next() } else { -1 };
    let bristle = if dynprm[5] > 0.0 { next() } else { -1 };
    let current = if dynprm[0] > 0.0 { next() } else { -1 };
    DcMotorSlots {
        slew,
        integral,
        temperature,
        bristle,
        current,
        num_slots: num,
    }
}

/// Compute DC motor winding electrical resistance at the current temperature (`mj_dcmotorResistance`).
#[must_use]
pub fn dcmotor_resistance(model: &MjModel, data: &MjData, id: usize) -> Real {
    let dynprm = &model.actuator_dynprm[10 * id..10 * id + 10];
    let gainprm = &model.actuator_gainprm[10 * id..10 * id + 10];
    let mut r = gainprm[0];
    let slots = dcmotor_slots(dynprm, gainprm);
    if slots.temperature >= 0 {
        let act_idx = idx(model.actuator_actadr[id] + slots.temperature);
        let temp_rise = data.act[act_idx];
        let alpha = gainprm[2];
        let t0 = gainprm[3];
        let ta = dynprm[4];
        r *= 1.0 + alpha * ((temp_rise + ta) - t0);
    }
    mju_max(MJ_MINVAL, r)
}

fn actuator_gear_sum(
    model: &MjModel,
    obj_type: ObjType,
    id: usize,
    val: &[Real],
    valpoly: Option<&[Real]>,
    mut poly: Option<&mut [Real; MJ_NPOLY]>,
) -> Real {
    let actuator_id = match obj_type {
        ObjType::Joint => model.jnt_actuatorid[id],
        ObjType::Tendon => model.tendon_actuatorid[id],
        _ => return 0.0,
    };
    if actuator_id == -1 {
        return 0.0;
    }
    if let Ok(aid) = usize::try_from(actuator_id) {
        let gear = model.actuator_gear[6 * idx(model.actuator_outadr[aid])];
        let gear2 = gear * gear;
        if let (Some(vp), Some(p)) = (valpoly, poly.as_deref_mut()) {
            for j in 0..MJ_NPOLY {
                p[j] += vp[MJ_NPOLY * aid + j] * gear2;
            }
        }
        return val[aid] * gear2;
    }

    let nact = mjsize_usize(model.nactuator);
    let target_id = to_i32(id);
    let mut total: Real = 0.0;
    for k in 0..nact {
        if model.actuator_trnid[2 * k] != target_id {
            continue;
        }
        let trn = TrnType::try_from(model.actuator_trntype[k]);
        match obj_type {
            ObjType::Joint if !matches!(trn, Ok(TrnType::Joint | TrnType::JointInParent)) => {
                continue;
            }
            ObjType::Tendon if !matches!(trn, Ok(TrnType::Tendon)) => continue,
            _ => {}
        }
        let gear = model.actuator_gear[6 * idx(model.actuator_outadr[k])];
        let gear2 = gear * gear;
        total += val[k] * gear2;
        if let (Some(vp), Some(p)) = (valpoly, poly.as_deref_mut()) {
            for j in 0..MJ_NPOLY {
                p[j] += vp[MJ_NPOLY * k + j] * gear2;
            }
        }
    }
    total
}

/// Reflected actuator damping contribution (linear + `poly` accumulation) on a joint or tendon (`mj_actuatorDamping`).
#[inline]
pub fn actuator_damping(
    model: &MjModel,
    obj_type: ObjType,
    id: usize,
    poly: &mut [Real; MJ_NPOLY],
) -> Real {
    actuator_gear_sum(
        model,
        obj_type,
        id,
        &model.actuator_damping,
        Some(&model.actuator_dampingpoly),
        Some(poly),
    )
}

/// Reflected actuator rotor armature contribution on a joint or tendon (`mj_actuatorArmature`).
#[inline]
#[must_use]
pub fn actuator_armature(model: &MjModel, obj_type: ObjType, id: usize) -> Real {
    actuator_gear_sum(model, obj_type, id, &model.actuator_armature, None, None)
}

// ------------------------------ Tendon limits, cables, spring-dampers & contact force ------------------------------

/// Number of active length limit violations (`0`, `1`, or `2`) on tendon `i` (`mj_tendonLimit`).
#[inline]
#[must_use]
pub fn tendon_limit(model: &MjModel, ten_length: &[Real], i: usize) -> i32 {
    if !model.tendon_limited[i] {
        return 0;
    }
    let value = ten_length[i];
    let margin = model.tendon_margin[i];
    let mut nl = 0;
    if -(model.tendon_range[2 * i] - value) < margin {
        nl += 1;
    }
    if (model.tendon_range[2 * i + 1] - value) < margin {
        nl += 1;
    }
    nl
}

#[inline]
fn tendon_length_spring(model: &MjModel, data: &MjData, i: usize) -> [Real; 2] {
    let padr = model.tendon_plasticadr[i];
    if let Ok(pu) = usize::try_from(padr) {
        [data.plastic[pu], data.plastic[pu + 1]]
    } else {
        [
            model.tendon_lengthspring[2 * i],
            model.tendon_lengthspring[2 * i + 1],
        ]
    }
}

fn tendon_damper_force(
    model: &MjModel,
    data: &MjData,
    i: usize,
    d_out: &mut Real,
    dd_out: Option<&mut Real>,
) -> bool {
    if model_disabled(model, DisableFlags::DAMPER) {
        return false;
    }
    let mut dpoly = [
        model.tendon_dampingpoly[2 * i],
        model.tendon_dampingpoly[2 * i + 1],
    ];
    let damping = model.tendon_damping[i] + actuator_damping(model, ObjType::Tendon, i, &mut dpoly);
    if damping == 0.0 && is_zero(&dpoly) {
        return false;
    }
    let v = data.ten_velocity[i];
    *d_out = v * poly_force(damping, &dpoly, v, true);
    if let Some(dd) = dd_out {
        *dd = x_poly_force(damping, &dpoly, v, true);
    }
    true
}

/// Evaluate pull-only spring-damper forces and tension derivatives for a spatial cable tendon
/// (`lengthspring == [0, L]` with `L > 0`), returning `false` if tendon `i` is not a cable (`mj_tendonCable`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn tendon_cable(
    model: &MjModel,
    data: &MjData,
    i: usize,
    frc: Option<&mut Real>,
    frc_spring: Option<&mut Real>,
    frc_damper: Option<&mut Real>,
    dtdx: Option<&mut Real>,
    mut dtdv: Option<&mut Real>,
) -> bool {
    if model.tendon_type[i] != (TendonType::Spatial as i32) {
        return false;
    }
    let ls = tendon_length_spring(model, data, i);
    if ls[0] != 0.0 || ls[1].partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
        return false;
    }

    let mut out_frc: Real = 0.0;
    let mut out_fs: Real = 0.0;
    let mut out_fd: Real = 0.0;
    let mut out_dtdx: Real = 0.0;
    let mut out_dtdv: Real = 0.0;

    let x = data.ten_length[i] - ls[1];
    let stiffness = model.tendon_stiffness[i];
    let spoly = &model.tendon_stiffnesspoly[2 * i..2 * i + 2];

    if x > 0.0 && !model_disabled(model, DisableFlags::SPRING) {
        let s_val = x * poly_force(stiffness, spoly, x, false);
        if s_val > 0.0 {
            #[cfg(feature = "single-precision")]
            const ZMAX: Real = 4096.0;
            #[cfg(not(feature = "single-precision"))]
            const ZMAX: Real = 1e8;

            let mut d_val: Real = 0.0;
            let mut dd_val: Real = 0.0;
            let _ = tendon_damper_force(
                model,
                data,
                i,
                &mut d_val,
                if dtdv.is_some() {
                    Some(&mut dd_val)
                } else {
                    None
                },
            );

            let g: Real = if d_val > 0.0 { 2.0 } else { 1.0 };
            let ds = d_val / s_val;
            let (t_s, t_val, t_d, fd) = if ds.abs() < ZMAX * g {
                let z = ds / g;
                let r2 = 1.0 / (1.0 + z * z);
                let r = r2.sqrt();
                let u = z * r;
                let (ts, tv, fd_inner) = if d_val > 0.0 {
                    (
                        1.0 + ((2.0 * u) * u) * u,
                        s_val * (1.0 + 2.0 * u),
                        mju_max(-d_val * r, -2.0 * s_val),
                    )
                } else {
                    let a = r2 / (1.0 - u);
                    let ts = a * ((1.0 - u) + u * u);
                    let tv = s_val * a;
                    let fd_inner = if d_val < 0.0 {
                        mju_min(-d_val * r, s_val)
                    } else {
                        0.0
                    };
                    (ts, tv, fd_inner)
                };
                (ts, tv, r2 * r, fd_inner)
            } else {
                let ts: Real = if d_val > 0.0 { 3.0 } else { 0.0 };
                let tv = if ts == 0.0 { 0.0 } else { ts * s_val };
                let fd_outer = if d_val > 0.0 { -2.0 * s_val } else { s_val };
                (ts, tv, 0.0, fd_outer)
            };

            out_frc = -t_val;
            out_fs = -s_val;
            out_fd = fd;
            out_dtdx = if t_s == 0.0 {
                0.0
            } else {
                t_s * x_poly_force(stiffness, spoly, x, false)
            };
            out_dtdv = if t_d == 0.0 { 0.0 } else { t_d * dd_val };
        }
    }

    if let Some(f) = frc {
        *f = out_frc;
    }
    if let Some(fs) = frc_spring {
        *fs = out_fs;
    }
    if let Some(fd) = frc_damper {
        *fd = out_fd;
    }
    if let Some(dx) = dtdx {
        *dx = out_dtdx;
    }
    if let Some(ref mut dv) = dtdv {
        **dv = out_dtdv;
    }
    true
}

/// Compute scalar `(frc_spring, frc_damper)` along tendon `i` (`mj_tendonSpringDamper`).
#[must_use]
pub fn tendon_spring_damper(model: &MjModel, data: &MjData, i: usize) -> (Real, Real) {
    let mut frc_spring: Real = 0.0;
    let mut frc_damper: Real = 0.0;
    if tendon_cable(
        model,
        data,
        i,
        None,
        Some(&mut frc_spring),
        Some(&mut frc_damper),
        None,
        None,
    ) {
        return (frc_spring, frc_damper);
    }

    if !model_disabled(model, DisableFlags::SPRING) {
        let stiffness = model.tendon_stiffness[i];
        let spoly = &model.tendon_stiffnesspoly[2 * i..2 * i + 2];
        if stiffness != 0.0 || !is_zero(spoly) {
            let length = data.ten_length[i];
            let [lower, upper] = tendon_length_spring(model, data, i);
            let x = if length > upper {
                length - upper
            } else if length < lower {
                length - lower
            } else {
                0.0
            };
            frc_spring = -x * poly_force(stiffness, spoly, x, false);
        }
    }

    let mut d_val: Real = 0.0;
    if tendon_damper_force(model, data, i, &mut d_val, None) {
        frc_damper = -d_val;
    }
    (frc_spring, frc_damper)
}

/// Extract 6D `[normal_force, tangent1, tangent2, torque_n, roll1, roll2]` contact wrench in
/// contact frame (`mj_contactForce`).
#[must_use]
pub fn contact_force(model: &MjModel, data: &MjData, id: usize) -> [Real; 6] {
    let mut result = [0.0 as Real; 6];
    let ncon = usize::try_from(data.ncon.max(0)).unwrap_or(0);
    if id < ncon
        && let Ok(efc_adr) = usize::try_from(data.contact[id].efc_address)
    {
        let con = &data.contact[id];
        let dim = idx(con.dim);
        let efc = &data.efc_force[efc_adr..];
        if is_pyramidal(model) {
            if dim == 1 {
                result[0] = efc[0];
            } else {
                let facets = 2 * (dim - 1);
                for &f in &efc[..facets] {
                    result[0] += f;
                }
                for k in 0..(dim - 1) {
                    result[k + 1] = (efc[2 * k] - efc[2 * k + 1]) * con.friction[k];
                }
            }
        } else {
            result[..dim].copy_from_slice(&efc[..dim]);
        }
        result[0] -= con.adhesion;
    }
    result
}

// ------------------------------ Effective-metric predicates & discrete validation ------------------------------

/// True when the active integrator solves constraints in the effective metric (`mj_isMetric`).
#[inline]
#[must_use]
pub fn is_metric(model: &MjModel) -> bool {
    model.opt.integrator == (Integrator::Discrete as i32)
}

/// True when the active effective-metric step uses the `qH` backbone factor (`mj_effUseQH`).
#[inline]
#[must_use]
pub fn eff_use_qh(data: &MjData) -> bool {
    data.efm_active != 0 && (!data.efm_diag.is_empty() || data.nefmK > 0)
}

/// True when tendon and actuator couplings enter the effective metric (`mj_effCouplings`).
#[inline]
#[must_use]
pub fn eff_couplings(model: &MjModel) -> bool {
    is_metric(model) && model.opt.solver != (SolverType::Pgs as i32)
}

/// True when tendon `i` has nonzero linear or polynomial spring stiffness (`mj_tendonHasStiffness`).
#[inline]
#[must_use]
pub fn tendon_has_stiffness(model: &MjModel, i: usize) -> bool {
    model.tendon_stiffness[i] != 0.0 || !is_zero(&model.tendon_stiffnesspoly[2 * i..2 * i + 2])
}

/// True when tendon `i` has nonzero damping or an attached damped/armatured actuator (`mj_tendonHasDamping`).
#[inline]
#[must_use]
pub fn tendon_has_damping(model: &MjModel, i: usize) -> bool {
    model.tendon_damping[i] != 0.0
        || !is_zero(&model.tendon_dampingpoly[2 * i..2 * i + 2])
        || model.tendon_actuatorid[i] != -1
}

/// Number of coarse surface quads on a shrink-wrapped shell cage flex (`flex_interp < 0`, `mj_flexCageQuadNum`).
#[inline]
#[must_use]
pub fn flex_cage_quad_num(model: &MjModel, f: usize) -> usize {
    if model.flex_interp[f] >= 0 {
        return 0;
    }
    let cx = idx(model.flex_cellnum[3 * f]);
    let cy = idx(model.flex_cellnum[3 * f + 1]);
    let cz = idx(model.flex_cellnum[3 * f + 2]);
    2 * (cx * cy + cy * cz + cx * cz)
}

/// Number of coarse surface triangles on a shell cage flex (`mj_flexCageElemNum`).
#[inline]
#[must_use]
pub fn flex_cage_elem_num(model: &MjModel, f: usize) -> usize {
    2 * flex_cage_quad_num(model, f)
}

/// Number of coarse surface edges on a shell cage flex (`mj_flexCageEdgeNum`).
#[inline]
#[must_use]
pub fn flex_cage_edge_num(model: &MjModel, f: usize) -> usize {
    3 * flex_cage_quad_num(model, f)
}

/// True when flex `f` carries a nonzero stretch stiffness block (`mj_flexHasStiffness`).
#[must_use]
pub fn flex_has_stiffness(model: &MjModel, f: usize) -> bool {
    let Ok(adr) = usize::try_from(model.flex_stiffnessadr[f]) else {
        return false;
    };
    let k = &model.flex_stiffness[adr..];
    let order = model.flex_interp[f];
    if order == 0 {
        return !k.is_empty() && k[0] != 0.0;
    }
    if order < 0 {
        let nelem = flex_cage_elem_num(model, f);
        return (0..nelem).any(|t| k[21 * t] != 0.0);
    }
    let order_u = idx(order);
    let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
    let cx = idx(model.flex_cellnum[3 * f]);
    let cy = idx(model.flex_cellnum[3 * f + 1]);
    let cz = idx(model.flex_cellnum[3 * f + 2]);
    let nelem = cx * cy * cz;
    let stride = 9 * npe * npe;
    (0..nelem).any(|e| k[e * stride] != 0.0)
}

/// True when flex `f` uses passive metric-carried contacts (`mj_effFlexContactPossible`).
#[inline]
#[must_use]
pub fn eff_flex_contact_possible(model: &MjModel, f: usize) -> bool {
    model.flex_passive[f] != 0
        && !model.flex_rigid[f]
        && model.flex_dim[f] >= 2
        && !model_enabled(model, EnableFlags::IPC)
}

/// True when flex `f` can contribute elastic stiffness to the effective metric (`mj_effFlexStiffPossible`).
#[must_use]
pub fn eff_flex_stiff_possible(model: &MjModel, f: usize) -> bool {
    if model.flex_rigid[f] {
        return false;
    }
    if model.flex_dim[f] == 1 {
        return model.flex_bendingadr[f] >= 0;
    }
    if model.flex_edgeequality[f] != 3 && flex_has_stiffness(model, f) {
        return true;
    }
    let Ok(badr) = usize::try_from(model.flex_bendingadr[f]) else {
        return false;
    };
    if model.flex_interp[f] < 0 {
        let start = badr + flex_cage_edge_num(model, f);
        let len = 6 * flex_cage_elem_num(model, f);
        return !is_zero(&model.flex_bending[start..start + len]);
    }
    if model.flex_dim[f] == 2 && model.flex_interp[f] == 0 {
        let start = badr + idx(model.flex_edgenum[f]);
        let len = 6 * idx(model.flex_elemnum[f]);
        return !is_zero(&model.flex_bending[start..start + len]);
    }
    let nflex = mjsize_usize(model.nflex);
    let mut end = mjsize_usize(model.nflexbending);
    for &adr in &model.flex_bendingadr[(f + 1)..nflex] {
        if let Ok(next_adr) = usize::try_from(adr) {
            end = next_adr;
            break;
        }
    }
    !is_zero(&model.flex_bending[badr..end])
}

/// True when flex `f` requires implicit effective-metric treatment (`mj_effFlexPossible`).
#[inline]
#[must_use]
pub fn eff_flex_possible(model: &MjModel, f: usize) -> bool {
    eff_flex_stiff_possible(model, f) || eff_flex_contact_possible(model, f)
}

/// True when any flex in `model` requires effective-metric treatment (`mj_effFlexAny`).
#[must_use]
pub fn eff_flex_any(model: &MjModel) -> bool {
    let nflex = mjsize_usize(model.nflex);
    (0..nflex).any(|f| eff_flex_possible(model, f))
}

/// Non-negative effective-metric damping coefficient of flex `f` (`mj_effFlexDamping`).
#[inline]
#[must_use]
pub fn eff_flex_damping(model: &MjModel, f: usize) -> Real {
    mju_max(0.0, model.flex_damping[f])
}

/// True when tendon `i` can contribute to the effective metric (`mj_effTendonPossible`).
#[inline]
#[must_use]
pub fn eff_tendon_possible(model: &MjModel, i: usize) -> bool {
    (!model_disabled(model, DisableFlags::SPRING) && tendon_has_stiffness(model, i))
        || (!model_disabled(model, DisableFlags::DAMPER) && tendon_has_damping(model, i))
}

/// True when actuator `i` can contribute stiffness/damping coupling to the effective metric (`mj_effActuatorPossible`).
#[inline]
#[must_use]
pub fn eff_actuator_possible(model: &MjModel, i: usize) -> bool {
    if model_disabled(model, DisableFlags::ACTUATION) {
        return false;
    }
    let bias = BiasType::try_from(model.actuator_biastype[i]);
    let gain = GainType::try_from(model.actuator_gaintype[i]);
    matches!(
        bias,
        Ok(BiasType::Affine | BiasType::So3 | BiasType::DcMotor | BiasType::Muscle)
    ) || matches!(
        gain,
        Ok(GainType::Affine | GainType::So3 | GainType::Muscle | GainType::DcMotor)
    )
}

/// Validate integrator, solver, IPC, SNH, and sleep option combinations (`mj_checkDiscrete`).
///
/// # Errors
/// Returns [`CoreUtilError::DiscreteOptionError`] if the active option combination is unsupported.
pub fn check_discrete(model: &MjModel) -> Result<(), CoreUtilError> {
    let ipc = model_enabled(model, EnableFlags::IPC);
    let metric = is_metric(model);
    if ipc && !metric {
        return Err(CoreUtilError::DiscreteOptionError(
            "flag ipc requires integrator='discrete'",
        ));
    }
    if ipc
        && model.opt.solver != (SolverType::Newton as i32)
        && model.opt.solver != (SolverType::Cg as i32)
    {
        return Err(CoreUtilError::DiscreteOptionError(
            "flag ipc requires solver='Newton' or 'CG'",
        ));
    }
    if ipc && model_enabled(model, EnableFlags::FWDINV) {
        return Err(CoreUtilError::DiscreteOptionError(
            "flag ipc does not support flag fwdinv: inverse dynamics is not available",
        ));
    }
    if ipc && model_enabled(model, EnableFlags::SLEEP) {
        return Err(CoreUtilError::DiscreteOptionError(
            "flag ipc does not support flag sleep",
        ));
    }

    let nflex = mjsize_usize(model.nflex);
    if !metric {
        for f in 0..nflex {
            if model.flex_interp[f] == 0
                && model.flex_dim[f] == 3
                && let Ok(sadr) = usize::try_from(model.flex_stiffnessadr[f])
                && model.flex_stiffness[sadr + 21] != 0.0
            {
                return Err(CoreUtilError::DiscreteOptionError(
                    "stable Neo-Hookean elasticity requires integrator='discrete'",
                ));
            }
            if eff_flex_contact_possible(model, f) {
                return Err(CoreUtilError::DiscreteOptionError(
                    "passive flex contact requires an integrator with the effective metric: set integrator='discrete'",
                ));
            }
        }
        if model.opt.integrator == (Integrator::Implicit as i32)
            || model.opt.integrator == (Integrator::ImplicitFast as i32)
        {
            for f in 0..nflex {
                if eff_flex_stiff_possible(model, f) {
                    return Err(CoreUtilError::DiscreteOptionError(
                        "flex elasticity is no longer integrated implicitly under integrator='implicit' and 'implicitfast': set integrator='discrete', or 'Euler' with a small timestep",
                    ));
                }
            }
        }
        return Ok(());
    }

    for f in 0..nflex {
        if !model.flex_rigid[f]
            && (model.flex_edgestiffness[f] != 0.0 || model.flex_edgedamping[f] != 0.0)
        {
            return Err(CoreUtilError::DiscreteOptionError(
                "discrete integrator: flex edge stiffness and damping are not supported; use <elasticity> or <edge equality> instead",
            ));
        }
    }
    if is_dual(model) && eff_flex_any(model) {
        return Err(CoreUtilError::DiscreteOptionError(
            "discrete integrator: PGS and noslip not yet supported with flex",
        ));
    }
    if model_enabled(model, EnableFlags::SLEEP) && model_disabled(model, DisableFlags::ISLAND) {
        return Err(CoreUtilError::DiscreteOptionError(
            "discrete integrator: sleep without islands not yet supported",
        ));
    }
    Ok(())
}

// ------------------------------ Flex interpolation, gather/scatter & 1D rod topology queries ------------------------------

/// 1D Lagrange basis function `phi_i(s)` of `order` (`1` or `2`) on `[0, 1]` (`mju_flexPhi`).
#[inline]
#[must_use]
pub fn flex_phi(s: Real, i: usize, order: i32) -> Real {
    if order == 1 {
        if i == 0 { 1.0 - s } else { s }
    } else {
        match i {
            0 => (2.0 * s) * s - 3.0 * s + 1.0,
            1 => 4.0 * (s - s * s),
            2 => (2.0 * s) * s - s,
            _ => 0.0,
        }
    }
}

/// Derivative `d/ds phi_i(s)` of 1D Lagrange basis of `order` (`1` or `2`, `mju_flexDphi`).
#[inline]
#[must_use]
pub fn flex_dphi(s: Real, i: usize, order: i32) -> Real {
    if order == 1 {
        if i == 0 { -1.0 } else { 1.0 }
    } else {
        match i {
            0 => 4.0 * s - 3.0,
            1 => 4.0 * (1.0 - 2.0 * s),
            2 => 4.0 * s - 1.0,
            _ => 0.0,
        }
    }
}

/// Locate the active non-empty interpolation cell containing or nearest to `[0, 1]^3` `coord` (`mju_flexActiveCell`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn flex_active_cell(coord: &[Real; 3], cellnum: &[i32; 3], cellempty: Option<&[bool]>) -> i32 {
    let (cx, cy, cz) = (cellnum[0], cellnum[1], cellnum[2]);
    if cx == 1 && cy == 1 && cz == 1 {
        return 0;
    }
    let ci = ((coord[0] * i32_to_real(cx)).floor() as i32)
        .min(cx - 1)
        .max(0);
    let cj = ((coord[1] * i32_to_real(cy)).floor() as i32)
        .min(cy - 1)
        .max(0);
    let ck = ((coord[2] * i32_to_real(cz)).floor() as i32)
        .min(cz - 1)
        .max(0);
    let mut cell = ci * cy * cz + cj * cz + ck;

    let Some(empty) = cellempty else {
        return cell;
    };
    if !empty[idx(cell)] {
        return cell;
    }

    let u = [
        coord[0] * i32_to_real(cx),
        coord[1] * i32_to_real(cy),
        coord[2] * i32_to_real(cz),
    ];
    let mut best = MJ_MAXVAL;
    for i in 0..cx {
        let dx = u[0] - mju_clip(u[0], i32_to_real(i), i32_to_real(i + 1));
        for j in 0..cy {
            let dy = u[1] - mju_clip(u[1], i32_to_real(j), i32_to_real(j + 1));
            for k in 0..cz {
                let c = i * cy * cz + j * cz + k;
                if empty[idx(c)] {
                    continue;
                }
                let dz = u[2] - mju_clip(u[2], i32_to_real(k), i32_to_real(k + 1));
                let dist2 = (dx * dx + dy * dy) + dz * dz;
                if dist2 < best {
                    best = dist2;
                    cell = c;
                }
            }
        }
    }
    cell
}

/// Resolve cell indices `(ci, cj, ck)` and local coordinates `[0, 1]^3` (or `[-0.02, 1.02]^3` for
/// reassigned boundary vertices) within `cell` (`mju_flexCellLocal`).
#[allow(clippy::cast_possible_truncation)]
pub fn flex_cell_local(coord: &[Real; 3], cellnum: &[i32; 3], cell: i32) -> ([i32; 3], [Real; 3]) {
    const MAX_EXTRAP: Real = 0.02;
    let (cx, cy, cz) = (cellnum[0], cellnum[1], cellnum[2]);
    let mut ci = ((coord[0] * i32_to_real(cx)).floor() as i32)
        .min(cx - 1)
        .max(0);
    let mut cj = ((coord[1] * i32_to_real(cy)).floor() as i32)
        .min(cy - 1)
        .max(0);
    let mut ck = ((coord[2] * i32_to_real(cz)).floor() as i32)
        .min(cz - 1)
        .max(0);

    let local = if cell >= 0 && cell != ci * cy * cz + cj * cz + ck {
        ck = cell % cz;
        cj = (cell / cz) % cy;
        ci = cell / (cy * cz);
        [
            mju_clip(
                coord[0] * i32_to_real(cx) - i32_to_real(ci),
                -MAX_EXTRAP,
                1.0 + MAX_EXTRAP,
            ),
            mju_clip(
                coord[1] * i32_to_real(cy) - i32_to_real(cj),
                -MAX_EXTRAP,
                1.0 + MAX_EXTRAP,
            ),
            mju_clip(
                coord[2] * i32_to_real(cz) - i32_to_real(ck),
                -MAX_EXTRAP,
                1.0 + MAX_EXTRAP,
            ),
        ]
    } else {
        [
            mju_clip(coord[0] * i32_to_real(cx) - i32_to_real(ci), 0.0, 1.0),
            mju_clip(coord[1] * i32_to_real(cy) - i32_to_real(cj), 0.0, 1.0),
            mju_clip(coord[2] * i32_to_real(cz) - i32_to_real(ck), 0.0, 1.0),
        ]
    };
    ([ci, cj, ck], local)
}

/// Compute local cell coordinates and optional lattice node indices for `coord` (`mju_cellLookup`).
pub fn cell_lookup(
    coord: &[Real; 3],
    cellnum: &[i32; 3],
    order: i32,
    cell: i32,
    mut node_indices: Option<&mut [i32]>,
) -> (usize, [Real; 3]) {
    let ([ci, cj, ck], local) = flex_cell_local(coord, cellnum, cell);
    let order_u = idx(order);
    let npc = (order_u + 1) * (order_u + 1) * (order_u + 1);
    if let Some(ref mut out) = node_indices {
        let ny_g = cellnum[1] * order + 1;
        let nz_g = cellnum[2] * order + 1;
        let mut ni = 0_usize;
        for li in 0..=order {
            for lj in 0..=order {
                for lk in 0..=order {
                    out[ni] = (ci * order + li) * ny_g * nz_g
                        + (cj * order + lj) * nz_g
                        + (ck * order + lk);
                    ni += 1;
                }
            }
        }
    }
    (npc, local)
}

/// Evaluate 3D tensor-product Lagrange basis values at `local` (`mju_evalBasisArray`).
pub fn eval_basis_array(basis: &mut [Real], local: &[Real; 3], order: i32) {
    let order_u = idx(order);
    let mut p = [[0.0 as Real; 3]; 3];
    for (d, row) in p.iter_mut().enumerate() {
        for (i, slot) in row.iter_mut().enumerate().take(order_u + 1) {
            *slot = flex_phi(local[d], i, order);
        }
    }
    let mut j = 0_usize;
    for i0 in 0..=order_u {
        for i1 in 0..=order_u {
            for i2 in 0..=order_u {
                basis[j] = (p[0][i0] * p[1][i1]) * p[2][i2];
                j += 1;
            }
        }
    }
}

/// Compute world-frame position of global lattice node `n` of interpolated flex `f` (`mj_flexNodePos`).
#[inline]
#[must_use]
pub fn flex_node_pos(model: &MjModel, data: &MjData, f: usize, n: usize) -> [Real; 3] {
    let b = idx(model.flex_nodebodyid[n]);
    let off = slice3(&model.flex_node, 3 * n);
    let bpos = slice3(&data.xpos, 3 * b);
    if model.flex_centered[f] || (off[0] == 0.0 && off[1] == 0.0 && off[2] == 0.0) {
        bpos
    } else {
        let bmat = slice9(&data.xmat, 9 * b);
        let mut g = mul_mat_vec3(&bmat, &off);
        add_to3(&mut g, &bpos);
        g
    }
}

/// Complete a lattice node vector in place (no-op in 4.1.1; `mj_flexInterpNodes`).
#[inline]
pub const fn flex_interp_nodes(_model: &MjModel, _f: usize, _nodevec: &mut [Real]) {}

#[allow(clippy::too_many_arguments)]
fn flex_point_base_1d(
    model: &MjModel,
    f: usize,
    coord: &[Real; 3],
    cellnum: &[i32; 3],
    mut cell: i32,
    order: i32,
    nyz_g: usize,
    nz_g: usize,
    p: &mut [[Real; 3]; 3],
) -> usize {
    if cell < 0 {
        let cellempty = usize::try_from(model.flex_celladr[f])
            .ok()
            .map(|adr| &model.flex_cellempty[adr..]);
        cell = flex_active_cell(coord, cellnum, cellempty);
    }
    let ([ci, cj, ck], local) = flex_cell_local(coord, cellnum, cell);
    let order_u = idx(order);
    for (d, row) in p.iter_mut().enumerate() {
        for (i, slot) in row.iter_mut().enumerate().take(order_u + 1) {
            *slot = flex_phi(local[d], i, order);
        }
    }
    idx(ci * order) * nyz_g + idx(cj * order) * nz_g + idx(ck * order)
}

/// Interpolate `3 * flex_vertnum[f]` vertex vectors from `nodevec` for interpolated flex `f` (`mj_flexInterpVert`).
///
/// # Errors
/// Returns [`CoreUtilError::UnsupportedFlexInterpOrder`] if `flex_interp[f]` is not `< 0`, `1`, or `2`.
pub fn flex_interp_vert(
    model: &MjModel,
    f: usize,
    nodevec: &[Real],
    vertvec: &mut [Real],
) -> Result<(), CoreUtilError> {
    let interp = model.flex_interp[f];
    let nvert = idx(model.flex_vertnum[f]);
    if interp < 0 {
        let cvadr = idx(model.flex_cagevertadr[f]);
        for v in 0..nvert {
            let base = 4 * (cvadr + v);
            let n0 = 3 * idx(model.flex_vertnode[base]);
            let n1 = 3 * idx(model.flex_vertnode[base + 1]);
            let n2 = 3 * idx(model.flex_vertnode[base + 2]);
            let n3 = 3 * idx(model.flex_vertnode[base + 3]);
            let w0 = model.flex_vertweight[base];
            let w1 = model.flex_vertweight[base + 1];
            let w2 = model.flex_vertweight[base + 2];
            let w3 = model.flex_vertweight[base + 3];
            for c in 0..3 {
                vertvec[3 * v + c] = ((w0 * nodevec[n0 + c] + w1 * nodevec[n1 + c])
                    + w2 * nodevec[n2 + c])
                    + w3 * nodevec[n3 + c];
            }
        }
        return Ok(());
    }
    if interp != 1 && interp != 2 {
        return Err(CoreUtilError::UnsupportedFlexInterpOrder {
            flex: f,
            order: interp,
        });
    }
    if nvert == 0 {
        return Ok(());
    }

    let cellnum = [
        model.flex_cellnum[3 * f],
        model.flex_cellnum[3 * f + 1],
        model.flex_cellnum[3 * f + 2],
    ];
    let order_u = idx(interp);
    let nz_g = idx(cellnum[2]) * order_u + 1;
    let nyz_g = (idx(cellnum[1]) * order_u + 1) * nz_g;
    let vadr = idx(model.flex_vertadr[f]);
    let mut p = [[0.0 as Real; 3]; 3];

    for v in 0..nvert {
        let gv = vadr + v;
        let coord = [
            model.flex_vert0[3 * gv],
            model.flex_vert0[3 * gv + 1],
            model.flex_vert0[3 * gv + 2],
        ];
        let base = flex_point_base_1d(
            model,
            f,
            &coord,
            &cellnum,
            model.flex_vertcell[gv],
            interp,
            nyz_g,
            nz_g,
            &mut p,
        );
        let mut r = [0.0 as Real; 3];
        for li in 0..=order_u {
            let w0 = p[0][li];
            for lj in 0..=order_u {
                let w01 = w0 * p[1][lj];
                for (lk, &p2k) in p[2].iter().enumerate().take(order_u + 1) {
                    let w = w01 * p2k;
                    let n_idx = base + li * nyz_g + lj * nz_g + lk;
                    r[0] += nodevec[3 * n_idx] * w;
                    r[1] += nodevec[3 * n_idx + 1] * w;
                    r[2] += nodevec[3 * n_idx + 2] * w;
                }
            }
        }
        vertvec[3 * v..3 * v + 3].copy_from_slice(&r);
    }
    Ok(())
}

/// Transpose of [`flex_interp_vert`], scattering `vertvec` into `nodevec` (`flexInterpVertT`).
///
/// # Errors
/// Returns [`CoreUtilError::UnsupportedFlexInterpOrder`] if `flex_interp[f]` is not `< 0`, `1`, or `2`.
pub fn flex_interp_vert_t(
    model: &MjModel,
    f: usize,
    vertvec: &[Real],
    nodevec: &mut [Real],
) -> Result<(), CoreUtilError> {
    let interp = model.flex_interp[f];
    let nvert = idx(model.flex_vertnum[f]);
    if interp < 0 {
        let cvadr = idx(model.flex_cagevertadr[f]);
        for v in 0..nvert {
            let x = &vertvec[3 * v..3 * v + 3];
            if x[0] == 0.0 && x[1] == 0.0 && x[2] == 0.0 {
                continue;
            }
            let base = 4 * (cvadr + v);
            for k in 0..4 {
                let w = model.flex_vertweight[base + k];
                if w != 0.0 {
                    let ni = 3 * idx(model.flex_vertnode[base + k]);
                    nodevec[ni] += x[0] * w;
                    nodevec[ni + 1] += x[1] * w;
                    nodevec[ni + 2] += x[2] * w;
                }
            }
        }
        return Ok(());
    }
    if interp != 1 && interp != 2 {
        return Err(CoreUtilError::UnsupportedFlexInterpOrder {
            flex: f,
            order: interp,
        });
    }

    let cellnum = [
        model.flex_cellnum[3 * f],
        model.flex_cellnum[3 * f + 1],
        model.flex_cellnum[3 * f + 2],
    ];
    let order_u = idx(interp);
    let nz_g = idx(cellnum[2]) * order_u + 1;
    let nyz_g = (idx(cellnum[1]) * order_u + 1) * nz_g;
    let vadr = idx(model.flex_vertadr[f]);
    let mut p = [[0.0 as Real; 3]; 3];

    for v in 0..nvert {
        let x = &vertvec[3 * v..3 * v + 3];
        if x[0] == 0.0 && x[1] == 0.0 && x[2] == 0.0 {
            continue;
        }
        let gv = vadr + v;
        let coord = [
            model.flex_vert0[3 * gv],
            model.flex_vert0[3 * gv + 1],
            model.flex_vert0[3 * gv + 2],
        ];
        let base = flex_point_base_1d(
            model,
            f,
            &coord,
            &cellnum,
            model.flex_vertcell[gv],
            interp,
            nyz_g,
            nz_g,
            &mut p,
        );
        for li in 0..=order_u {
            for lj in 0..=order_u {
                for (lk, &p2k) in p[2].iter().enumerate().take(order_u + 1) {
                    let w = (p[0][li] * p[1][lj]) * p2k;
                    let n_idx = 3 * (base + li * nyz_g + lj * nz_g + lk);
                    nodevec[n_idx] += x[0] * w;
                    nodevec[n_idx + 1] += x[1] * w;
                    nodevec[n_idx + 2] += x[2] * w;
                }
            }
        }
    }
    Ok(())
}

fn flex_interp_weights_cell(
    model: &MjModel,
    f: usize,
    coord: &[Real; 3],
    mut cell: i32,
    node: &mut [i32],
    weight: &mut [Real],
) -> usize {
    let order = model.flex_interp[f];
    if order != 1 && order != 2 {
        return 0;
    }
    let cellnum = [
        model.flex_cellnum[3 * f],
        model.flex_cellnum[3 * f + 1],
        model.flex_cellnum[3 * f + 2],
    ];
    if cell < 0 {
        let cellempty = usize::try_from(model.flex_celladr[f])
            .ok()
            .map(|adr| &model.flex_cellempty[adr..]);
        cell = flex_active_cell(coord, &cellnum, cellempty);
    }
    let mut cnode = [0_i32; MJ_MAX_FLEX_INTERP_W];
    let mut cweight = [0.0 as Real; MJ_MAX_FLEX_INTERP_W];
    let (npc, local) = cell_lookup(coord, &cellnum, order, cell, Some(&mut cnode));
    eval_basis_array(&mut cweight[..npc], &local, order);

    let mut nn = 0_usize;
    for j in 0..npc {
        if cweight[j] != 0.0 {
            node[nn] = cnode[j];
            weight[nn] = cweight[j];
            nn += 1;
        }
    }
    nn
}

/// Nonzero lattice node indices and interpolation weights for `coord` in volumetric interpolated flex `f` (`mj_flexInterpWeights`).
pub fn flex_interp_weights(
    model: &MjModel,
    f: usize,
    coord: &[Real; 3],
    node: &mut [i32],
    weight: &mut [Real],
) -> usize {
    flex_interp_weights_cell(model, f, coord, -1, node, weight)
}

/// Nonzero node indices and weights for flex-local vertex `v` of interpolated flex `f` (`mj_flexVertWeights`).
pub fn flex_vert_weights(
    model: &MjModel,
    f: usize,
    v: usize,
    node: &mut [i32],
    weight: &mut [Real],
) -> usize {
    if model.flex_interp[f] < 0 {
        let cv = idx(model.flex_cagevertadr[f]) + v;
        let ni = &model.flex_vertnode[4 * cv..4 * cv + 4];
        let wi = &model.flex_vertweight[4 * cv..4 * cv + 4];
        let mut nn = 0_usize;
        for k in 0..4 {
            if wi[k] == 0.0 {
                continue;
            }
            if let Some(pos) = node[..nn].iter().position(|&existing| existing == ni[k]) {
                weight[pos] += wi[k];
            } else {
                node[nn] = ni[k];
                weight[nn] = wi[k];
                nn += 1;
            }
        }
        return nn;
    }
    let gv = idx(model.flex_vertadr[f]) + v;
    let coord = [
        model.flex_vert0[3 * gv],
        model.flex_vert0[3 * gv + 1],
        model.flex_vert0[3 * gv + 2],
    ];
    flex_interp_weights_cell(model, f, &coord, model.flex_vertcell[gv], node, weight)
}

/// True when `body`'s weld root has 3 ordered world-XYZ slide joints attached to a static parent (`mj_flexBodySimple`).
#[must_use]
pub fn flex_body_simple(model: &MjModel, body: usize) -> bool {
    let bw = idx(model.body_weldid[body]);
    let parent_weld = idx(model.body_weldid[idx(model.body_parentid[bw])]);
    if model.body_dofnum[bw] != 3
        || model.body_jntnum[bw] != 3
        || model.body_dofnum[parent_weld] != 0
    {
        return false;
    }
    let jadr = idx(model.body_jntadr[bw]);
    for j in 0..3 {
        if model.jnt_type[jadr + j] != (JointType::Slide as i32) {
            return false;
        }
        for k in 0..3 {
            let target: Real = if j == k { 1.0 } else { 0.0 };
            if (model.jnt_axis[3 * (jadr + j) + k] - target).abs() > MJ_MINVAL {
                return false;
            }
        }
    }
    true
}

/// True when all dynamic vertex/node attachments of flex `f` satisfy [`flex_body_simple`] (`mj_flexSimple`).
#[must_use]
pub fn flex_simple(model: &MjModel, f: usize) -> bool {
    let interp = model.flex_interp[f];
    if interp > 0 {
        return false;
    }
    if interp < 0 {
        let start = idx(model.flex_nodeadr[f]);
        let end = start + idx(model.flex_nodenum[f]);
        for n in start..end {
            let bw = idx(model.body_weldid[idx(model.flex_nodebodyid[n])]);
            if model.body_dofnum[bw] != 0 && !flex_body_simple(model, bw) {
                return false;
            }
        }
        return true;
    }
    let start = idx(model.flex_vertadr[f]);
    let end = start + idx(model.flex_vertnum[f]);
    for v in start..end {
        let bw = idx(model.body_weldid[idx(model.flex_vertbodyid[v])]);
        if model.body_dofnum[bw] != 0 && !flex_body_simple(model, bw) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn flex_point_map(
    model: &MjModel,
    data: &MjData,
    body: usize,
    point: &[Real; 3],
    res: &mut [Real],
    vec: &[Real],
    scale: Real,
    transpose_mode: bool,
) {
    let bw = idx(model.body_weldid[body]);
    let dofnum = idx(model.body_dofnum[bw]);
    if dofnum == 0 {
        return;
    }
    let da = idx(model.body_dofadr[bw]);

    if model.body_simple[bw] == 2 {
        for j in 0..dofnum {
            let axis = [
                data.cdof[6 * (da + j) + 3],
                data.cdof[6 * (da + j) + 4],
                data.cdof[6 * (da + j) + 5],
            ];
            if transpose_mode {
                let f = [vec[0], vec[1], vec[2]];
                res[da + j] += scale * dot3(&axis, &f);
            } else {
                let v = vec[da + j];
                res[0] += axis[0] * v;
                res[1] += axis[1] * v;
                res[2] += axis[2] * v;
            }
        }
        return;
    }

    let root = idx(model.body_rootid[bw]);
    let com = [
        data.subtree_com[3 * root],
        data.subtree_com[3 * root + 1],
        data.subtree_com[3 * root + 2],
    ];
    let offset = sub3(point, &com);
    let mut i = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
    while i >= 0 {
        let iu = idx(i);
        let cdof = &data.cdof[6 * iu..6 * iu + 6];
        let mut column = cross(&[cdof[0], cdof[1], cdof[2]], &offset);
        column[0] += cdof[3];
        column[1] += cdof[4];
        column[2] += cdof[5];
        if transpose_mode {
            res[iu] += scale * dot3(&column, &[vec[0], vec[1], vec[2]]);
        } else {
            let v = vec[iu];
            res[0] += column[0] * v;
            res[1] += column[1] * v;
            res[2] += column[2] * v;
        }
        i = model.dof_parentid[iu];
    }
}

/// Gather world-frame `3 * flex_nodenum[f]` node vectors `J_node * vec` (`mj_flexNodeGather`).
pub fn flex_node_gather(model: &MjModel, data: &MjData, f: usize, res: &mut [Real], vec: &[Real]) {
    let nadr = idx(model.flex_nodeadr[f]);
    let nodenum = idx(model.flex_nodenum[f]);
    for i in 0..nodenum {
        let point = flex_node_pos(model, data, f, nadr + i);
        res[3 * i..3 * i + 3].fill(0.0);
        flex_point_map(
            model,
            data,
            idx(model.flex_nodebodyid[nadr + i]),
            &point,
            &mut res[3 * i..3 * i + 3],
            vec,
            1.0,
            false,
        );
    }
}

/// Scatter `scale * J_node^T * vec` into generalized force vector `res` (`mj_flexNodeScatter`).
pub fn flex_node_scatter(
    model: &MjModel,
    data: &MjData,
    f: usize,
    res: &mut [Real],
    vec: &[Real],
    scale: Real,
) {
    let nadr = idx(model.flex_nodeadr[f]);
    let nodenum = idx(model.flex_nodenum[f]);
    for i in 0..nodenum {
        let f_i = &vec[3 * i..3 * i + 3];
        if f_i[0] == 0.0 && f_i[1] == 0.0 && f_i[2] == 0.0 {
            continue;
        }
        let point = flex_node_pos(model, data, f, nadr + i);
        flex_point_map(
            model,
            data,
            idx(model.flex_nodebodyid[nadr + i]),
            &point,
            res,
            f_i,
            scale,
            true,
        );
    }
}

/// Zero-allocation scratch variant of [`flex_gather`].
pub(crate) fn flex_gather_with_scratch(
    model: &MjModel,
    data: &MjData,
    f: usize,
    res: &mut [Real],
    vec: &[Real],
    node_buf: &mut Vec<Real>,
) {
    if model.flex_interp[f] == 0 {
        let vadr = idx(model.flex_vertadr[f]);
        let vertnum = idx(model.flex_vertnum[f]);
        for v in 0..vertnum {
            let gv = vadr + v;
            let point = [
                data.flexvert_xpos[3 * gv],
                data.flexvert_xpos[3 * gv + 1],
                data.flexvert_xpos[3 * gv + 2],
            ];
            res[3 * v..3 * v + 3].fill(0.0);
            flex_point_map(
                model,
                data,
                idx(model.flex_vertbodyid[gv]),
                &point,
                &mut res[3 * v..3 * v + 3],
                vec,
                1.0,
                false,
            );
        }
    } else {
        let nodenum = idx(model.flex_nodenum[f]);
        reuse_zero(node_buf, 3 * nodenum);
        flex_node_gather(model, data, f, node_buf, vec);
        flex_interp_nodes(model, f, node_buf);
        let _ = flex_interp_vert(model, f, node_buf, res);
    }
}

/// Gather world-frame `3 * flex_vertnum[f]` vertex velocities/vectors `J * vec` (`mj_flexGather`).
pub fn flex_gather(model: &MjModel, data: &MjData, f: usize, res: &mut [Real], vec: &[Real]) {
    let mut node_buf = Vec::new();
    flex_gather_with_scratch(model, data, f, res, vec, &mut node_buf);
}

/// Zero-allocation scratch variant of [`flex_scatter`].
pub(crate) fn flex_scatter_with_scratch(
    model: &MjModel,
    data: &MjData,
    f: usize,
    res: &mut [Real],
    vec: &[Real],
    scale: Real,
    node_buf: &mut Vec<Real>,
) {
    if model.flex_interp[f] == 0 {
        let vadr = idx(model.flex_vertadr[f]);
        let vertnum = idx(model.flex_vertnum[f]);
        for v in 0..vertnum {
            let gv = vadr + v;
            let point = [
                data.flexvert_xpos[3 * gv],
                data.flexvert_xpos[3 * gv + 1],
                data.flexvert_xpos[3 * gv + 2],
            ];
            flex_point_map(
                model,
                data,
                idx(model.flex_vertbodyid[gv]),
                &point,
                res,
                &vec[3 * v..3 * v + 3],
                scale,
                true,
            );
        }
    } else {
        let nodenum = idx(model.flex_nodenum[f]);
        reuse_zero(node_buf, 3 * nodenum);
        let _ = flex_interp_vert_t(model, f, vec, node_buf);
        flex_node_scatter(model, data, f, res, node_buf, scale);
    }
}

/// Scatter `scale * J^T * vec` world-frame vertex forces into generalized forces `res` (`mj_flexScatter`).
pub fn flex_scatter(
    model: &MjModel,
    data: &MjData,
    f: usize,
    res: &mut [Real],
    vec: &[Real],
    scale: Real,
) {
    let mut node_buf = Vec::new();
    flex_scatter_with_scratch(model, data, f, res, vec, scale, &mut node_buf);
}

/// Gather global node positions and optional velocities for interpolated flex `f` (`mju_flexGatherState`).
pub fn flex_gather_state(
    model: &MjModel,
    data: &MjData,
    f: usize,
    xpos: &mut [Real],
    mut vel: Option<&mut [Real]>,
) {
    let nodenum = idx(model.flex_nodenum[f]);
    let nstart = idx(model.flex_nodeadr[f]);
    for i in 0..nodenum {
        let bid = idx(model.flex_nodebodyid[nstart + i]);
        let pos = flex_node_pos(model, data, f, nstart + i);
        xpos[3 * i..3 * i + 3].copy_from_slice(&pos);
        if let Some(ref mut vel_out) = vel {
            let body_vel =
                object_velocity(model, data, ObjType::Body, bid, false).unwrap_or([0.0; 6]);
            let xipos = [
                data.xipos[3 * bid],
                data.xipos[3 * bid + 1],
                data.xipos[3 * bid + 2],
            ];
            let r = sub3(&pos, &xipos);
            let wxr = cross(&[body_vel[0], body_vel[1], body_vel[2]], &r);
            vel_out[3 * i] = body_vel[3] + wxr[0];
            vel_out[3 * i + 1] = body_vel[4] + wxr[1];
            vel_out[3 * i + 2] = body_vel[5] + wxr[2];
        }
    }
    flex_interp_nodes(model, f, xpos);
    if let Some(vel_out) = vel {
        flex_interp_nodes(model, f, vel_out);
    }
}

/// Representative body index of contact `side` (`0` or `1`) on a flex contact (`mj_flexBody`).
#[must_use]
pub fn flex_body(model: &MjModel, con: &MjContact, side: usize) -> i32 {
    let f = idx(con.flex[side]);
    if con.vert[side] >= 0 && model.flex_interp[f] == 0 {
        return model.flex_vertbodyid[idx(model.flex_vertadr[f] + con.vert[side])];
    }
    if con.elem[side] >= 0 && model.flex_interp[f] == 0 {
        let dim = idx(model.flex_dim[f]);
        let ebase = idx(model.flex_elemdataadr[f]) + idx(con.elem[side]) * (dim + 1);
        let edata = &model.flex_elem[ebase..=(ebase + dim)];
        let vadr = idx(model.flex_vertadr[f]);
        for &ev in edata {
            let b = model.flex_vertbodyid[vadr + idx(ev)];
            if model.body_treeid[idx(b)] >= 0 {
                return b;
            }
        }
        return model.flex_vertbodyid[vadr + idx(edata[0])];
    }
    let nodenum = idx(model.flex_nodenum[f]);
    let nadr = idx(model.flex_nodeadr[f]);
    for j in 0..nodenum {
        let b = model.flex_nodebodyid[nadr + j];
        if model.body_treeid[idx(b)] >= 0 {
            return b;
        }
    }
    model.flex_nodebodyid[nadr]
}

// ------------------------------ 1D DER rod topology queries & contact body weights ------------------------------

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rod_chain_vert(b: &[Real], nhinge: usize, k: usize) -> usize {
    if k < nhinge {
        idx(b[1 + MJ_ROD_HINGE_SIZE * k] as i32)
    } else {
        idx(b[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1) + 1 + (k - nhinge)] as i32)
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rod_root_clamped_inner(model: &MjModel, f: usize, b: &[Real]) -> bool {
    let va = idx(model.flex_vertadr[f]);
    let v0 = idx(b[1] as i32);
    let v1 = idx(b[2] as i32);
    model.flex_vertbodyid[va + v0] == model.flex_vertbodyid[va + v1]
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rod_tail_clamped_inner(model: &MjModel, f: usize, b: &[Real]) -> bool {
    let nhinge = b[0] as isize;
    if nhinge < 2 {
        return false;
    }
    #[allow(clippy::cast_sign_loss)]
    let last = &b[1 + MJ_ROD_HINGE_SIZE * ((nhinge as usize) - 1)..];
    let va = idx(model.flex_vertadr[f]);
    model.flex_vertbodyid[va + idx(last[1] as i32)]
        == model.flex_vertbodyid[va + idx(last[2] as i32)]
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rod_edge_twist_jnt_raw(b: &[Real], nhinge: usize, root_clamped: bool, e: usize) -> i32 {
    if e > nhinge {
        return -1;
    }
    if e == 0 {
        let h0 = &b[1..];
        if h0[3] >= 0.0 {
            return -1;
        }
        let jnt1 = h0[7] as i32;
        return if !root_clamped && jnt1 >= 1 {
            jnt1 - 1
        } else {
            -1
        };
    }
    let h = &b[1 + MJ_ROD_HINGE_SIZE * (e - 1)..];
    if h[3] >= 0.0 {
        return -1;
    }
    h[7] as i32
}

/// True when 1D flex `f` is an open DER rod chain with per-edge twist `DoFs` or a box section (`mj_rodHasTwist`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn rod_has_twist(model: &MjModel, f: usize) -> bool {
    if model.flex_dim[f] != 1
        || model.flex_interp[f] != 0
        || model.flex_elemnum[f] <= 0
        || model.flex_bendingadr[f] < 0
    {
        return false;
    }
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    let nhinge_i = b[0] as isize;
    if nhinge_i <= 0 {
        return false;
    }
    #[allow(clippy::cast_sign_loss)]
    let nhinge = nhinge_i as usize;
    let hinge0 = &b[1..=MJ_ROD_HINGE_SIZE];
    let last_hinge = &b[(1 + MJ_ROD_HINGE_SIZE * (nhinge - 1))..=(MJ_ROD_HINGE_SIZE * nhinge)];

    for h in 0..nhinge {
        let hinge = &b[(1 + MJ_ROD_HINGE_SIZE * h)..=(MJ_ROD_HINGE_SIZE * (h + 1))];
        if hinge[3] >= 0.0 {
            return false;
        }
        if h > 0 {
            let prev = &b[(1 + MJ_ROD_HINGE_SIZE * (h - 1))..=(MJ_ROD_HINGE_SIZE * h)];
            if (hinge[0] as i32) != (prev[1] as i32) || (hinge[1] as i32) != (prev[2] as i32) {
                return false;
            }
        }
    }
    if (last_hinge[1] as i32) == (hinge0[0] as i32) || (last_hinge[2] as i32) == (hinge0[0] as i32)
    {
        return false;
    }
    hinge0[7] >= 0.0 || last_hinge[7] >= 0.0 || hinge0[9] != 0.0
}

/// Return `Some([a_half, b_half])` (`a_half >= b_half`) if 1D flex `f` is a box-section DER rod (`mj_rodBoxSize`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn rod_box_size(model: &MjModel, f: usize) -> Option<[Real; 2]> {
    if model.flex_dim[f] != 1 || model.flex_bendingadr[f] < 0 {
        return None;
    }
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    if (b[0] as isize) <= 0 {
        return None;
    }
    let hinge = &b[1..=MJ_ROD_HINGE_SIZE];
    if hinge[3] >= 0.0 || hinge[4] <= 0.0 || hinge[9] == 0.0 {
        return None;
    }
    let b_half = hinge[9].abs();
    let a_half = b_half * mju_max(1.0, 1.0 + hinge[5] / hinge[4]).sqrt();
    Some([a_half, b_half])
}

/// Return `(root_clamped, tail_clamped)` flags for 1D DER rod flex `f` (`mj_rodClampedEnds`).
#[must_use]
pub fn rod_clamped_ends(model: &MjModel, f: usize) -> (bool, bool) {
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    (
        rod_root_clamped_inner(model, f, b),
        rod_tail_clamped_inner(model, f, b),
    )
}

/// Twist hinge joint index of chain edge `c` (`0 <= c <= nhinge`) of 1D rod flex `f` (`mj_rodChainTwistJnt`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn rod_chain_twist_jnt(model: &MjModel, f: usize, c: usize) -> Option<usize> {
    if model.flex_dim[f] != 1 || model.flex_bendingadr[f] < 0 {
        return None;
    }
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    let nhinge_i = b[0] as isize;
    if nhinge_i <= 0 || b[4] >= 0.0 {
        return None;
    }
    #[allow(clippy::cast_sign_loss)]
    let nhinge = nhinge_i as usize;
    let jnt = rod_edge_twist_jnt_raw(b, nhinge, rod_root_clamped_inner(model, f, b), c);
    let ju = usize::try_from(jnt).ok()?;
    (ju < mjsize_usize(model.njnt)).then_some(ju)
}

/// DoF address of the twist hinge of chain edge `c` of 1D rod flex `f` (`mj_rodChainTwistDof`).
#[inline]
#[must_use]
pub fn rod_chain_twist_dof(model: &MjModel, f: usize, c: usize) -> Option<usize> {
    let jnt = rod_chain_twist_jnt(model, f, c)?;
    usize::try_from(model.jnt_dofadr[jnt]).ok()
}

/// Twist hinge joint index and orientation sign (`1` or `-1`) of element `e` of 1D rod flex `f` (`mj_rodEdgeTwistJnt`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn rod_edge_twist_jnt(model: &MjModel, f: usize, e: usize) -> (Option<usize>, i32) {
    let elemnum = idx(model.flex_elemnum[f]);
    if model.flex_dim[f] != 1 || model.flex_bendingadr[f] < 0 || e >= elemnum {
        return (None, 1);
    }
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    let nhinge_i = b[0] as isize;
    if nhinge_i <= 0 || b[4] >= 0.0 {
        return (None, 1);
    }
    #[allow(clippy::cast_sign_loss)]
    let nhinge = nhinge_i as usize;
    let last_hinge = &b[(1 + MJ_ROD_HINGE_SIZE * (nhinge - 1))..=(MJ_ROD_HINGE_SIZE * nhinge)];
    let nedge = nhinge + 1;
    let edata = &model.flex_elem[idx(model.flex_elemdataadr[f]) + 2 * e..];
    let (v0, v1) = (edata[0], edata[1]);

    let mut c_target: Option<usize> = None;
    let mut sgn = 1_i32;
    for step in 0..=nedge {
        let k = if step == 0 { e } else { step - 1 };
        if k >= nedge {
            continue;
        }
        let cv0 = if k < nhinge {
            b[1 + MJ_ROD_HINGE_SIZE * k] as i32
        } else {
            last_hinge[1] as i32
        };
        let cv1 = if k < nhinge {
            b[1 + MJ_ROD_HINGE_SIZE * k + 1] as i32
        } else {
            last_hinge[2] as i32
        };
        if cv0 == v0 && cv1 == v1 {
            c_target = Some(k);
            sgn = 1;
            break;
        } else if cv0 == v1 && cv1 == v0 {
            c_target = Some(k);
            sgn = -1;
            break;
        }
    }

    let Some(ct) = c_target else {
        return (None, sgn);
    };
    let jnt = rod_edge_twist_jnt_raw(b, nhinge, rod_root_clamped_inner(model, f, b), ct);
    let valid = usize::try_from(jnt)
        .ok()
        .filter(|&ju| ju < mjsize_usize(model.njnt));
    (valid, sgn)
}

/// Element index of 1D flex `f` incident to flex-local vertex `v` (`mj_rodVertElem`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn rod_vert_elem(model: &MjModel, f: usize, v: i32) -> Option<usize> {
    if model.flex_dim[f] != 1 || v < 0 {
        return None;
    }
    let vu = idx(v);
    let elemnum = idx(model.flex_elemnum[f]);
    let elem = &model.flex_elem[idx(model.flex_elemdataadr[f])..];

    if let Ok(badr) = usize::try_from(model.flex_bendingadr[f]) {
        let b = &model.flex_bending[badr..];
        let nhinge_i = b[0] as isize;
        if nhinge_i > 0 && b[4] < 0.0 {
            #[allow(clippy::cast_sign_loss)]
            let nhinge = nhinge_i as usize;
            let nvert = nhinge + 2;
            let k_opt = if vu < nvert && rod_chain_vert(b, nhinge, vu) == vu {
                Some(vu)
            } else {
                (0..nvert).find(|&j| rod_chain_vert(b, nhinge, j) == vu)
            };
            if let Some(k) = k_opt {
                let c = k.min(nhinge);
                let c0 = to_i32(rod_chain_vert(b, nhinge, c));
                let c1 = to_i32(rod_chain_vert(b, nhinge, c + 1));
                for step in 0..=elemnum {
                    let e = if step == 0 { c } else { step - 1 };
                    if e >= elemnum {
                        continue;
                    }
                    let (ed0, ed1) = (elem[2 * e], elem[2 * e + 1]);
                    if (ed0 == c0 && ed1 == c1) || (ed0 == c1 && ed1 == c0) {
                        return Some(e);
                    }
                }
            }
        }
    }

    (0..elemnum).find(|&e| elem[2 * e] == v || elem[2 * e + 1] == v)
}

fn flex_add_weight_hash(
    key: &mut [i32],
    weight: &mut [Real],
    slot: &mut [i8; 256],
    n: usize,
    cap: usize,
    k: i32,
    w: Real,
) -> usize {
    #[allow(clippy::cast_sign_loss)]
    let mut h = (((k as u32).wrapping_mul(2_654_435_761_u32)) >> 24) as usize;
    loop {
        let s = slot[h];
        if s < 0 {
            if n >= cap {
                return n;
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                slot[h] = n as i8;
            }
            key[n] = k;
            weight[n] = w;
            return n + 1;
        }
        #[allow(clippy::cast_sign_loss)]
        let existing_idx = s as usize;
        if key[existing_idx] == k {
            weight[existing_idx] += w;
            return n;
        }
        h = (h + 1) & 255;
    }
}

#[allow(clippy::too_many_arguments)]
fn elem_vert_weight(
    model: &MjModel,
    data: &MjData,
    f: usize,
    e: usize,
    skip_v: i32,
    point: &[Real; 3],
    vertid: &mut [usize; 4],
    weight: &mut [Real; 4],
) -> usize {
    let dim = idx(model.flex_dim[f]);
    let ebase = idx(model.flex_elemdataadr[f]) + e * (dim + 1);
    let edata = &model.flex_elem[ebase..=(ebase + dim)];
    let vadr = idx(model.flex_vertadr[f]);
    let mut x = [[0.0 as Real; 3]; 4];
    let mut n = 0_usize;
    for &ev in edata {
        if ev != skip_v {
            let gv = vadr + idx(ev);
            vertid[n] = gv;
            x[n] = [
                data.flexvert_xpos[3 * gv],
                data.flexvert_xpos[3 * gv + 1],
                data.flexvert_xpos[3 * gv + 2],
            ];
            n += 1;
        }
    }
    simplex_weights(weight, point, &x, n);
    n
}

/// Compute participating body indices and optional interpolation weights for `side` (`0` or `1`)
/// of `con`, returning the number of bodies written (`mj_contactBodyWeight`).
#[allow(clippy::too_many_lines)]
pub fn contact_body_weight(
    model: &MjModel,
    data: &MjData,
    con: &MjContact,
    side: usize,
    body: &mut [i32],
    mut weight: Option<&mut [Real]>,
) -> usize {
    if con.geom[side] >= 0 {
        body[0] = model.geom_bodyid[idx(con.geom[side])];
        if let Some(w) = weight {
            w[0] = 1.0;
        }
        return 1;
    }

    let f = idx(con.flex[side]);
    let mut vid = [0_usize; 4];
    let mut vweight = [0.0 as Real; 4];
    let nw = if con.vert[side] >= 0 {
        vid[0] = idx(model.flex_vertadr[f] + con.vert[side]);
        vweight[0] = 1.0;
        1
    } else {
        let other = 1 - side;
        let skip_v = if con.flex[other] == con.flex[side] {
            con.vert[other]
        } else {
            -1
        };
        if weight.is_none() && model.flex_interp[f] == 0 && !rod_has_twist(model, f) {
            let dim = idx(model.flex_dim[f]);
            let ebase = idx(model.flex_elemdataadr[f]) + idx(con.elem[side]) * (dim + 1);
            let edata = &model.flex_elem[ebase..=(ebase + dim)];
            let vadr = idx(model.flex_vertadr[f]);
            let mut nb = 0_usize;
            for &ev in edata {
                if ev != skip_v {
                    body[nb] = model.flex_vertbodyid[vadr + idx(ev)];
                    nb += 1;
                }
            }
            return nb;
        }
        elem_vert_weight(
            model,
            data,
            f,
            idx(con.elem[side]),
            skip_v,
            &con.pos,
            &mut vid,
            &mut vweight,
        )
    };

    if model.flex_interp[f] != 0 {
        if model.flex_nodebodyid.is_empty() {
            return 0;
        }
        let nstart = idx(model.flex_nodeadr[f]);
        let mut wtmp = [0.0 as Real; MJ_MAX_FLEX_INTERP_W];
        let bw: &mut [Real] = match weight {
            Some(ref mut w_out) => w_out,
            None => &mut wtmp,
        };
        let mut slot = [-1_i8; 256];
        let mut nb = 0_usize;

        if model.flex_interp[f] < 0 {
            let vadr = idx(model.flex_vertadr[f]);
            for i in 0..nw {
                let mut node = [0_i32; 4];
                let mut nweight = [0.0 as Real; 4];
                let nn = flex_vert_weights(model, f, vid[i] - vadr, &mut node, &mut nweight);
                for q in 0..nn {
                    let wq = vweight[i] * nweight[q];
                    if wq != 0.0 {
                        nb = flex_add_weight_hash(
                            body,
                            bw,
                            &mut slot,
                            nb,
                            MJ_MAX_FLEX_INTERP_W,
                            model.flex_nodebodyid[nstart + idx(node[q])],
                            wq,
                        );
                    }
                }
            }
            return nb;
        }

        let (coord, cell) = if nw == 1 {
            (
                [
                    model.flex_vert0[3 * vid[0]],
                    model.flex_vert0[3 * vid[0] + 1],
                    model.flex_vert0[3 * vid[0] + 2],
                ],
                model.flex_vertcell[vid[0]],
            )
        } else {
            let mut c = [0.0 as Real; 3];
            for i in 0..nw {
                let v0 = [
                    model.flex_vert0[3 * vid[i]],
                    model.flex_vert0[3 * vid[i] + 1],
                    model.flex_vert0[3 * vid[i] + 2],
                ];
                add_to_scl3(&mut c, &v0, vweight[i]);
            }
            for (k, ck) in c.iter_mut().enumerate() {
                let mut lo = model.flex_vert0[3 * vid[0] + k];
                let mut hi = lo;
                for &vi in &vid[1..nw] {
                    let val = model.flex_vert0[3 * vi + k];
                    lo = mju_min(lo, val);
                    hi = mju_max(hi, val);
                }
                *ck = mju_clip(*ck, lo, hi);
            }
            (c, -1)
        };

        let mut node = [0_i32; MJ_MAX_FLEX_INTERP_W];
        let mut nweight = [0.0 as Real; MJ_MAX_FLEX_INTERP_W];
        let nn = flex_interp_weights_cell(model, f, &coord, cell, &mut node, &mut nweight);
        for q in 0..nn {
            if nweight[q] != 0.0 {
                nb = flex_add_weight_hash(
                    body,
                    bw,
                    &mut slot,
                    nb,
                    MJ_MAX_FLEX_INTERP_W,
                    model.flex_nodebodyid[nstart + idx(node[q])],
                    nweight[q],
                );
            }
        }
        return nb;
    }

    let mut nb = nw;
    for k in 0..nw {
        body[k] = model.flex_vertbodyid[vid[k]];
        if let Some(ref mut w_out) = weight {
            w_out[k] = vweight[k];
        }
    }

    if rod_has_twist(model, f) && model.flex_elemnum[f] > 0 {
        let elem_opt = if con.elem[side] >= 0 {
            Some(idx(con.elem[side]))
        } else {
            rod_vert_elem(model, f, con.vert[side])
        };
        let other = 1 - side;
        let v_other = if con.flex[other] == con.flex[side] {
            con.vert[other]
        } else {
            -1
        };
        if let Some(elem) = elem_opt {
            let ebase = idx(model.flex_elemdataadr[f]) + 2 * elem;
            let edata = &model.flex_elem[ebase..ebase + 2];
            if edata[0] != v_other && edata[1] != v_other {
                let vadr = idx(model.flex_vertadr[f]);
                let mut b_extra = [0_i32; 3];
                b_extra[0] = model.flex_vertbodyid[vadr + idx(edata[0])];
                b_extra[1] = model.flex_vertbodyid[vadr + idx(edata[1])];
                let mut n_extra = 2_usize;
                if let (Some(jnt_e), _) = rod_edge_twist_jnt(model, f, elem) {
                    b_extra[n_extra] = model.jnt_bodyid[jnt_e];
                    n_extra += 1;
                }
                for &b in &b_extra[..n_extra] {
                    if !body[..nb].contains(&b) {
                        if let Some(ref mut w_out) = weight {
                            w_out[nb] = 0.0;
                        }
                        body[nb] = b;
                        nb += 1;
                    }
                }
            }
        }
    }

    nb
}

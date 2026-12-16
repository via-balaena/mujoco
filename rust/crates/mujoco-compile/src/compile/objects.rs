// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Compilation of non-tree model objects: contact pairs, exclusions, equalities, tendons & wraps,
//! actuators, sensors, custom numerics/texts/tuples, and plugins (`src/user/user_objects.cc`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::collections::HashMap;

use mujoco_engine::contact_param::{mix_friction, mix_sol_imp, mix_sol_ref};
use mujoco_types::{
    BiasType, ConDataField, CtrlChart, DataType, DynType, EqualityType, GainType, GeomType,
    JointType, MJ_NBIAS, MJ_NCONDATA, MJ_NDYN, MJ_NEQDATA, MJ_NGAIN, MJ_NIMP, MJ_NPOLY,
    MJ_NRAYDATA, MJ_NREF, MJ_NSENS, MjSize, ObjType, ProjectionType, Real, SensorType, Stage,
    TendonType, TrnType, WrapType, condata_size, ctrl_input, f64_to_real, raydata_size,
    real_to_f64,
};

use crate::compile::tree::CompiledTree;
use crate::defaults::SpecError;
use crate::flex::CompiledFlexes;
use crate::spec::{Limited, MjSpec, is_defined, norm_vec};

/// Maximum history buffer samples (`kMaxHistorySamples = 1 << 24`).
pub const MAX_HISTORY_SAMPLES: i32 = 1 << 24;

/// 64-bit history buffer length `(2 + nsample * (1 + dim))` preventing 32-bit wrap (`D-HISTORY-SIZE`).
#[inline]
#[must_use]
pub fn history_buffer_size(nsample: i32, dim: usize) -> Option<MjSize> {
    if nsample <= 0 {
        return Some(0);
    }
    let n = MjSize::from(nsample);
    let d = MjSize::try_from(dim).ok()?;
    let stride = d.checked_add(1)?;
    let prod = n.checked_mul(stride)?;
    prod.checked_add(2)
}

/// Compiled explicit contact pair (`mjCPair`).
#[derive(Clone, Debug)]
pub struct CompiledPair {
    pub name: String,
    pub geom1: usize,
    pub geom2: usize,
    pub signature: i32,
    pub condim: i32,
    pub solref: [Real; MJ_NREF],
    pub solreffriction: [Real; MJ_NREF],
    pub solimp: [Real; MJ_NIMP],
    pub margin: f64,
    pub gap: f64,
    pub adhesion: f64,
    pub friction: [f64; 5],
}

/// Compiled contact exclusion pair (`mjCBodyPair`).
#[derive(Clone, Debug)]
pub struct CompiledExclude {
    pub name: String,
    pub signature: i32,
}

/// Compiled equality constraint (`mjCEquality`).
#[derive(Clone, Debug)]
pub struct CompiledEquality {
    pub name: String,
    pub kind: EqualityType,
    pub obj1id: i32,
    pub obj2id: i32,
    pub objtype: ObjType,
    pub active0: bool,
    pub solref: [Real; MJ_NREF],
    pub solimp: [Real; MJ_NIMP],
    pub data: [f64; MJ_NEQDATA],
}

/// Compiled tendon wrap item (`mjCWrap`).
#[derive(Clone, Debug)]
pub struct CompiledWrap {
    pub kind: WrapType,
    pub objid: i32,
    pub sideid: i32,
    pub prm: f64,
    pub turns: f64,
}

/// Compiled tendon (`mjCTendon`).
#[derive(Clone, Debug)]
pub struct CompiledTendon {
    pub name: String,
    pub kind: TendonType,
    pub matid: i32,
    pub group: i32,
    pub limited: bool,
    pub actfrclimited: bool,
    pub width: f64,
    pub solref_limit: [Real; MJ_NREF],
    pub solimp_limit: [Real; MJ_NIMP],
    pub solref_friction: [Real; MJ_NREF],
    pub solimp_friction: [Real; MJ_NIMP],
    pub range: [f64; 2],
    pub actfrcrange: [f64; 2],
    pub margin: f64,
    pub stiffness: [f64; MJ_NPOLY + 1],
    pub damping: [f64; MJ_NPOLY + 1],
    pub armature: f64,
    pub frictionloss: f64,
    pub springlength: [f64; 2],
    pub springyield: f64,
    pub rgba: [f32; 4],
    pub userdata: Vec<f64>,
    pub path: Vec<CompiledWrap>,
}

/// Compiled actuator (`mjCActuator`).
#[derive(Clone, Debug)]
pub struct CompiledActuator {
    pub name: String,
    pub trntype: TrnType,
    pub dyntype: DynType,
    pub gaintype: GainType,
    pub biastype: BiasType,
    pub trnid: [i32; 2],
    pub actdim: i32,
    pub actearly: bool,
    pub ctrlnum: usize,
    pub ctrlspec: i32,
    pub outnum: usize,
    pub group: i32,
    pub ctrllimiteds: [bool; 4],
    pub ctrlranges: [[f64; 2]; 4],
    pub forcelimited: bool,
    pub actlimited: bool,
    pub dynprm: [f64; MJ_NDYN],
    pub gainprm: [f64; MJ_NGAIN],
    pub biasprm: [f64; MJ_NBIAS],
    pub gear: [f64; 6],
    pub cranklength: f64,
    pub lengthrange: [f64; 2],
    pub forcerange: [f64; 2],
    pub actrange: [f64; 2],
    pub damping: [f64; MJ_NPOLY + 1],
    pub armature: f64,
    pub nsample: i32,
    pub interp: i32,
    pub delay: f64,
    pub userdata: Vec<f64>,
    pub pending_act: Vec<(String, Vec<f64>)>,
    pub pending_ctrl: Vec<(String, Vec<f64>)>,
}

/// Compiled sensor (`mjCSensor`).
#[derive(Clone, Debug)]
pub struct CompiledSensor {
    pub name: String,
    pub kind: SensorType,
    pub datatype: DataType,
    pub needstage: Stage,
    pub objtype: ObjType,
    pub objid: i32,
    pub reftype: ObjType,
    pub refid: i32,
    pub intprm: [i32; MJ_NSENS],
    pub dim: usize,
    pub cutoff: f64,
    pub noise: f64,
    pub nsample: i32,
    pub interp: i32,
    pub delay: f64,
    pub interval: [f64; 2],
    pub userdata: Vec<f64>,
}

/// Compiled numeric custom array (`mjCNumeric`).
#[derive(Clone, Debug)]
pub struct CompiledNumeric {
    pub name: String,
    pub data: Vec<f64>,
}

/// Compiled text custom entry (`mjCText`).
#[derive(Clone, Debug)]
pub struct CompiledText {
    pub name: String,
    pub data: String,
}

/// Compiled tuple (`mjCTuple`).
#[derive(Clone, Debug)]
pub struct CompiledTuple {
    pub name: String,
    pub objtype: Vec<ObjType>,
    pub objid: Vec<i32>,
    pub objprm: Vec<f64>,
}

/// Complete compiled non-tree objects table.
#[derive(Clone, Debug, Default)]
pub struct CompiledObjects {
    pub pairs: Vec<CompiledPair>,
    pub excludes: Vec<CompiledExclude>,
    pub equalities: Vec<CompiledEquality>,
    pub tendons: Vec<CompiledTendon>,
    pub actuators: Vec<CompiledActuator>,
    pub sensors: Vec<CompiledSensor>,
    pub numerics: Vec<CompiledNumeric>,
    pub texts: Vec<CompiledText>,
    pub tuples: Vec<CompiledTuple>,
    pub pair_map: HashMap<String, usize>,
    pub exclude_map: HashMap<String, usize>,
    pub eq_map: HashMap<String, usize>,
    pub tendon_map: HashMap<String, usize>,
    pub actuator_map: HashMap<String, usize>,
    pub sensor_map: HashMap<String, usize>,
    pub numeric_map: HashMap<String, usize>,
    pub text_map: HashMap<String, usize>,
    pub tuple_map: HashMap<String, usize>,
    pub key_map: HashMap<String, usize>,
    pub warnings: Vec<String>,
}

fn check_unique(
    map: &mut HashMap<String, usize>,
    kind: &str,
    name: &str,
    id: usize,
) -> Result<(), SpecError> {
    if name.is_empty() {
        map.insert(String::new(), id);
    } else if map.insert(name.to_owned(), id).is_some() {
        return Err(SpecError::new(format!("repeated name '{name}' in {kind}")));
    }
    Ok(())
}

#[inline]
fn is_limited(mode: Limited, range: [f64; 2]) -> bool {
    mode == Limited::True || (mode == Limited::Auto && range[0] < range[1])
}

#[inline]
fn check_auto_limited(
    autolimits: bool,
    entity: &str,
    attr: &str,
    mode: Limited,
    range: [f64; 2],
) -> Result<(), SpecError> {
    if !autolimits && mode == Limited::Auto && (range[0] != 0.0 || range[1] != 0.0) {
        return Err(SpecError::new(format!(
            "{entity} has `{attr}range` but `{attr}limited` is auto and autolimits is false"
        )));
    }
    Ok(())
}

/// Compile all non-tree objects against a compiled kinematic tree and flex table.
///
/// # Errors
/// Returns [`SpecError`] on unresolved names, invalid parameters, or unsupported configurations.
pub(crate) fn compile_objects(
    spec: &MjSpec,
    tree: &CompiledTree,
    flexes: &CompiledFlexes,
) -> Result<CompiledObjects, SpecError> {
    let mut out = CompiledObjects::default();

    // Reject external C++ plugin declarations (`<extension><plugin>` / implicit `<plugin>`) cleanly.
    // Pure-Rust MuJoCo does not load dynamic C++ plugin DSOs; runtime Rust plugins are attached via
    // `MjModel::attach_sdf_plugin`, `MjModel::attach_actuator_plugin`, and `ModelCallbacks`.
    if let Some((pi, plug)) = spec.plugins.iter().enumerate().next() {
        if plug.plugin_name.is_empty() {
            return Err(SpecError::new(format!(
                "plugin instance {} ('{}') has empty plugin_name",
                pi, plug.name
            )));
        }
        return Err(SpecError::new(format!(
            "unsupported external plugin '{}' (instance '{}'): dynamic C++ plugins are not supported in pure-Rust mode",
            plug.plugin_name, plug.name
        )));
    }

    // 1. Pairs (compile + sort by ascending signature, matching `sortid(pairs_, CompareSignature)`).
    for (pi, p) in spec.pairs.iter().enumerate() {
        if !matches!(p.condim, 1 | 3 | 4 | 6) {
            return Err(SpecError::new(format!(
                "invalid condim {} in contact pair {pi}",
                p.condim
            )));
        }
        let mut g1 = *tree.geom_map.get(&p.geomname1).ok_or_else(|| {
            SpecError::new(format!("geom '{}' not found in pair {pi}", p.geomname1))
        })?;
        let mut g2 = *tree.geom_map.get(&p.geomname2).ok_or_else(|| {
            SpecError::new(format!("geom '{}' not found in pair {pi}", p.geomname2))
        })?;
        if tree.geoms[g1].bodyid > tree.geoms[g2].bodyid {
            core::mem::swap(&mut g1, &mut g2);
        }
        let cg1 = &tree.geoms[g1];
        let cg2 = &tree.geoms[g2];
        let signature = ((cg1.bodyid as u32) << 16).wrapping_add(cg2.bodyid as u32) as i32;

        let margin = if is_defined(p.margin) {
            p.margin
        } else {
            cg1.margin.max(cg2.margin)
        };
        let gap = if is_defined(p.gap) {
            p.gap
        } else {
            cg1.gap.max(cg2.gap)
        };
        let mut friction = p.friction;
        let mut solref = p.solref;
        let mut solimp = p.solimp;

        if cg1.priority == cg2.priority {
            if !is_defined(friction[0]) {
                let f1 = [
                    f64_to_real(cg1.friction[0]),
                    f64_to_real(cg1.friction[1]),
                    f64_to_real(cg1.friction[2]),
                ];
                let f2 = [
                    f64_to_real(cg2.friction[0]),
                    f64_to_real(cg2.friction[1]),
                    f64_to_real(cg2.friction[2]),
                ];
                let mut fri = [0.0 as Real; 3];
                mix_friction(&mut fri, &f1, &f2, spec.option.fricmix);
                friction = [
                    real_to_f64(fri[0]),
                    real_to_f64(fri[0]),
                    real_to_f64(fri[1]),
                    real_to_f64(fri[2]),
                    real_to_f64(fri[2]),
                ];
            }
            if !is_defined(real_to_f64(solref[0])) {
                mix_sol_ref(&mut solref, &cg1.solref, &cg2.solref, spec.option.solmix);
            }
            if !is_defined(real_to_f64(solimp[0])) {
                mix_sol_imp(&mut solimp, &cg1.solimp, &cg2.solimp, spec.option.solmix);
            }
        } else {
            let hi = if cg1.priority > cg2.priority {
                cg1
            } else {
                cg2
            };
            if !is_defined(friction[0]) {
                friction = [
                    hi.friction[0],
                    hi.friction[0],
                    hi.friction[1],
                    hi.friction[2],
                    hi.friction[2],
                ];
            }
            if !is_defined(real_to_f64(solref[0])) {
                solref = hi.solref;
            }
            if !is_defined(real_to_f64(solimp[0])) {
                solimp = hi.solimp;
            }
        }

        out.pairs.push(CompiledPair {
            name: p.name.clone(),
            geom1: g1,
            geom2: g2,
            signature,
            condim: p.condim,
            solref,
            solreffriction: p.solreffriction,
            solimp,
            margin,
            gap,
            adhesion: p.adhesion,
            friction,
        });
    }
    out.pairs.sort_by_key(|p| p.signature);
    for (id, p) in out.pairs.iter().enumerate() {
        check_unique(&mut out.pair_map, "pair", &p.name, id)?;
    }

    // 2. Excludes (sorted by ascending signature).
    for (ei, ex) in spec.excludes.iter().enumerate() {
        let mut b1 = *tree.body_map.get(&ex.bodyname1).ok_or_else(|| {
            SpecError::new(format!("body '{}' not found in exclude {ei}", ex.bodyname1))
        })?;
        let mut b2 = *tree.body_map.get(&ex.bodyname2).ok_or_else(|| {
            SpecError::new(format!("body '{}' not found in exclude {ei}", ex.bodyname2))
        })?;
        if b1 > b2 {
            core::mem::swap(&mut b1, &mut b2);
        }
        let signature = ((b1 as u32) << 16).wrapping_add(b2 as u32) as i32;
        out.excludes.push(CompiledExclude {
            name: ex.name.clone(),
            signature,
        });
    }
    out.excludes.sort_by_key(|e| e.signature);
    for (id, e) in out.excludes.iter().enumerate() {
        check_unique(&mut out.exclude_map, "exclude", &e.name, id)?;
    }

    // 3. Tendons (compiled before equalities & actuators because both reference tendons).
    for (ti, t) in spec.tendons.iter().enumerate() {
        if t.userdata.len() > tree.nuser.tendon {
            return Err(SpecError::new(
                "user has more values than nuser_tendon in tendon",
            ));
        }
        let mut userdata = t.userdata.clone();
        userdata.resize(tree.nuser.tendon, 0.0);

        if t.path.is_empty() {
            return Err(SpecError::new(format!(
                "tendon '{}' (id = {ti}): path cannot be empty",
                t.name
            )));
        }
        if t.armature < 0.0 {
            return Err(SpecError::new(format!(
                "tendon '{}' (id = {ti}): armature cannot be negative",
                t.name
            )));
        }
        let is_fixed = t.path.iter().all(|w| w.kind == WrapType::Joint);
        let tkind = if is_fixed {
            TendonType::Fixed
        } else {
            TendonType::Spatial
        };
        if tkind == TendonType::Spatial && t.path.len() < 2 {
            return Err(SpecError::new(format!(
                "tendon '{}' (id = {ti}): spatial path must contain at least two objects",
                t.name
            )));
        }
        if tkind == TendonType::Spatial && t.width <= 0.0 {
            return Err(SpecError::new(format!(
                "tendon '{}' (id = {ti}) must have positive width",
                t.name
            )));
        }

        let matid = if t.material.is_empty() {
            -1
        } else {
            *tree.assets.material_map.get(&t.material).ok_or_else(|| {
                SpecError::new(format!(
                    "unknown material '{}' in tendon '{}'",
                    t.material, t.name
                ))
            })? as i32
        };

        let mut compiled_wraps: Vec<CompiledWrap> = Vec::with_capacity(t.path.len());
        for (wi, w) in t.path.iter().enumerate() {
            let is_geom_spec = matches!(
                w.kind,
                WrapType::Sphere | WrapType::Cylinder | WrapType::Spool
            );
            if is_defined(w.turns) && !is_geom_spec {
                return Err(SpecError::new(format!(
                    "turns can only be set on a geom wrap in tendon {ti}, wrap {wi}"
                )));
            }
            match w.kind {
                WrapType::Joint => {
                    let &jid = tree.joint_map.get(&w.target).ok_or_else(|| {
                        SpecError::new(format!(
                            "joint '{}' not found in tendon {ti}, wrap {wi}",
                            w.target
                        ))
                    })?;
                    let jtype = tree.joints[jid].kind;
                    if !matches!(jtype, JointType::Slide | JointType::Hinge) {
                        return Err(SpecError::new(format!(
                            "joint '{}' in tendon {ti} must be slide or hinge",
                            w.target
                        )));
                    }
                    if compiled_wraps
                        .iter()
                        .any(|prev| prev.kind == WrapType::Joint && prev.objid == jid as i32)
                    {
                        return Err(SpecError::new(format!(
                            "tendon '{}': joint '{}' is repeated",
                            t.name, w.target
                        )));
                    }
                    compiled_wraps.push(CompiledWrap {
                        kind: WrapType::Joint,
                        objid: jid as i32,
                        sideid: -1,
                        prm: w.prm,
                        turns: f64::NAN,
                    });
                }
                WrapType::Site => {
                    let &sid = tree.site_map.get(&w.target).ok_or_else(|| {
                        SpecError::new(format!(
                            "site '{}' not found in tendon {ti}, wrap {wi}",
                            w.target
                        ))
                    })?;
                    compiled_wraps.push(CompiledWrap {
                        kind: WrapType::Site,
                        objid: sid as i32,
                        sideid: -1,
                        prm: 0.0,
                        turns: f64::NAN,
                    });
                }
                WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => {
                    let &gid = tree.geom_map.get(&w.target).ok_or_else(|| {
                        SpecError::new(format!(
                            "geom '{}' not found in tendon {ti}, wrap {wi}",
                            w.target
                        ))
                    })?;
                    let mut wtype = match tree.geoms[gid].kind {
                        GeomType::Sphere => WrapType::Sphere,
                        GeomType::Cylinder => WrapType::Cylinder,
                        _ => {
                            return Err(SpecError::new(format!(
                                "geom '{}' in tendon {ti} is not sphere or cylinder",
                                w.target
                            )));
                        }
                    };
                    let sideid = if w.sidesite.is_empty() {
                        -1
                    } else {
                        *tree.site_map.get(&w.sidesite).ok_or_else(|| {
                            SpecError::new(format!(
                                "side site '{}' not found in tendon {ti}",
                                w.sidesite
                            ))
                        })? as i32
                    };
                    if is_defined(w.turns) {
                        if !w.turns.is_finite() || w.turns.abs() > 1e6 {
                            return Err(SpecError::new(
                                "spool turns must be finite and at most 1e6",
                            ));
                        }
                        if wtype != WrapType::Cylinder {
                            return Err(SpecError::new("spool turns requires a cylinder geom"));
                        }
                        if sideid >= 0 {
                            return Err(SpecError::new("spool geom cannot have a side site"));
                        }
                        wtype = WrapType::Spool;
                    }
                    if t.armature > 0.0 {
                        return Err(SpecError::new(
                            "geom wrapping not supported by tendon armature",
                        ));
                    }
                    compiled_wraps.push(CompiledWrap {
                        kind: wtype,
                        objid: gid as i32,
                        sideid,
                        prm: w.prm,
                        turns: w.turns,
                    });
                }
                WrapType::Pulley => {
                    if w.prm <= 0.0 {
                        return Err(SpecError::new(format!(
                            "pulley divisor must be positive in tendon {ti}, wrap {wi}"
                        )));
                    }
                    compiled_wraps.push(CompiledWrap {
                        kind: WrapType::Pulley,
                        objid: -1,
                        sideid: -1,
                        prm: w.prm,
                        turns: f64::NAN,
                    });
                }
                WrapType::None => {
                    return Err(SpecError::new(format!(
                        "invalid wrap type None in tendon {ti}, wrap {wi}"
                    )));
                }
            }
        }

        // Validate spatial path adjacency rules.
        if tkind == TendonType::Spatial {
            let sz = compiled_wraps.len();
            let is_geom =
                |k: WrapType| matches!(k, WrapType::Sphere | WrapType::Cylinder | WrapType::Spool);
            for i in 0..sz {
                match compiled_wraps[i].kind {
                    WrapType::Pulley => {
                        if i > 0 && compiled_wraps[i - 1].kind == WrapType::Pulley {
                            return Err(SpecError::new(format!(
                                "tendon '{}': consecutive pulleys",
                                t.name
                            )));
                        }
                        if i == sz - 1 {
                            return Err(SpecError::new(format!(
                                "tendon '{}': path ends with pulley",
                                t.name
                            )));
                        }
                    }
                    WrapType::Site => {
                        if (i == 0 || compiled_wraps[i - 1].kind == WrapType::Pulley)
                            && (i == sz - 1 || compiled_wraps[i + 1].kind == WrapType::Pulley)
                        {
                            return Err(SpecError::new(format!(
                                "tendon '{}': site {i} needs a non-pulley neighbor",
                                t.name
                            )));
                        }
                        if i + 1 < sz
                            && compiled_wraps[i + 1].kind == WrapType::Site
                            && compiled_wraps[i].objid == compiled_wraps[i + 1].objid
                        {
                            return Err(SpecError::new(format!(
                                "tendon '{}': site {i} is repeated",
                                t.name
                            )));
                        }
                    }
                    WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => {
                        let prev_ok = i > 0
                            && (compiled_wraps[i - 1].kind == WrapType::Site
                                || is_geom(compiled_wraps[i - 1].kind));
                        let next_ok = i + 1 < sz
                            && (compiled_wraps[i + 1].kind == WrapType::Site
                                || matches!(
                                    compiled_wraps[i + 1].kind,
                                    WrapType::Sphere | WrapType::Cylinder
                                ));
                        if !prev_ok || !next_ok {
                            return Err(SpecError::new(format!(
                                "tendon '{}': geom at pos {i} not bracketed by sites",
                                t.name
                            )));
                        }
                        let in_chain = (i > 0 && is_geom(compiled_wraps[i - 1].kind))
                            || (i + 1 < sz && is_geom(compiled_wraps[i + 1].kind));
                        if in_chain
                            && compiled_wraps[i].kind != WrapType::Cylinder
                            && compiled_wraps[i].kind != WrapType::Spool
                        {
                            return Err(SpecError::new(format!(
                                "tendon '{}' (id = {ti}): geom at pos {i} is in a wrapping chain, which only supports cylinders",
                                t.name
                            )));
                        }
                    }
                    WrapType::Joint | WrapType::None => {
                        return Err(SpecError::new(format!(
                            "tendon '{}': joint wrap found in spatial path",
                            t.name
                        )));
                    }
                }
            }
        }

        check_auto_limited(spec.compiler.autolimits, "tendon", "", t.limited, t.range)?;
        let lim = is_limited(t.limited, t.range);
        if lim && t.range[0] >= t.range[1] {
            return Err(SpecError::new("invalid limits in tendon"));
        }
        check_auto_limited(
            spec.compiler.autolimits,
            "tendon",
            "actuatorfrc",
            t.actfrclimited,
            t.actfrcrange,
        )?;
        let actlim = is_limited(t.actfrclimited, t.actfrcrange);
        if actlim
            && (t.actfrcrange[0] >= t.actfrcrange[1]
                || t.actfrcrange[0] > 0.0
                || t.actfrcrange[1] < 0.0)
        {
            return Err(SpecError::new("invalid actuatorfrcrange in tendon"));
        }
        if t.springlength[0] > t.springlength[1] {
            return Err(SpecError::new("invalid springlength in tendon"));
        }
        if t.springyield < 0.0 {
            return Err(SpecError::new("springyield cannot be negative in tendon"));
        }

        check_unique(&mut out.tendon_map, "tendon", &t.name, ti)?;
        out.tendons.push(CompiledTendon {
            name: t.name.clone(),
            kind: tkind,
            matid,
            group: t.group,
            limited: lim,
            actfrclimited: actlim,
            width: t.width,
            solref_limit: t.solref_limit,
            solimp_limit: t.solimp_limit,
            solref_friction: t.solref_friction,
            solimp_friction: t.solimp_friction,
            range: t.range,
            actfrcrange: t.actfrcrange,
            margin: t.margin,
            stiffness: t.stiffness,
            damping: t.damping,
            armature: t.armature,
            frictionloss: t.frictionloss,
            springlength: t.springlength,
            springyield: t.springyield,
            rgba: t.rgba,
            userdata,
            path: compiled_wraps,
        });
    }

    // 4. Equalities.
    let flex_map = &flexes.flex_map;
    for (ei, eq) in spec.equalities.iter().enumerate() {
        let objtype = match eq.kind {
            EqualityType::Connect | EqualityType::Weld => match eq.objtype {
                ObjType::Site => ObjType::Site,
                ObjType::Body | ObjType::Unknown => ObjType::Body,
                _ => {
                    return Err(SpecError::new(
                        "connect/weld constraint supports only sites and bodies",
                    ));
                }
            },
            EqualityType::Joint => ObjType::Joint,
            EqualityType::Tendon => ObjType::Tendon,
            EqualityType::Flex | EqualityType::FlexStrain => ObjType::Flex,
            #[cfg(feature = "extensions")]
            EqualityType::Distance => ObjType::Geom,
            _ => {
                return Err(SpecError::new(format!(
                    "unsupported equality constraint type {:?}",
                    eq.kind
                )));
            }
        };

        let find_eq_obj = |name: &str| -> Result<usize, SpecError> {
            match objtype {
                ObjType::Body => tree.body_map.get(name).copied(),
                ObjType::Site => tree.site_map.get(name).copied(),
                ObjType::Joint => tree.joint_map.get(name).copied(),
                ObjType::Tendon => out.tendon_map.get(name).copied(),
                ObjType::Flex => flex_map.get(name).copied(),
                ObjType::Geom => tree.geom_map.get(name).copied(),
                _ => None,
            }
            .ok_or_else(|| {
                SpecError::new(format!(
                    "unknown element '{name}' in equality constraint {ei}"
                ))
            })
        };

        let obj1id = find_eq_obj(&eq.name1)? as i32;
        let obj2id = if eq.name2.is_empty() {
            if objtype == ObjType::Body {
                0
            } else if objtype == ObjType::Site
                && matches!(eq.kind, EqualityType::Connect | EqualityType::Weld)
            {
                // `D-SITE-EQ-EMPTY-SITE2`: C leaves `obj2id = -1` and reads `site_xpos[-3..0]` /
                // `site_bodyid[-1]` out of bounds. Reject empty `site2` cleanly.
                return Err(SpecError::new(format!(
                    "site2 is required in site equality constraint {ei}"
                )));
            } else {
                -1
            }
        } else {
            find_eq_obj(&eq.name2)? as i32
        };
        if obj1id == obj2id {
            return Err(SpecError::new(format!(
                "element '{}' is repeated in equality constraint {ei}",
                eq.name1
            )));
        }
        if eq.kind == EqualityType::Joint {
            let jt1 = tree.joints[obj1id as usize].kind;
            let jt2 = if obj2id >= 0 {
                tree.joints[obj2id as usize].kind
            } else {
                JointType::Hinge
            };
            if !matches!(jt1, JointType::Hinge | JointType::Slide)
                || !matches!(jt2, JointType::Hinge | JointType::Slide)
            {
                return Err(SpecError::new(
                    "only HINGE and SLIDE joint allowed in equality constraint",
                ));
            }
        }
        if matches!(eq.kind, EqualityType::Flex | EqualityType::FlexStrain) {
            let flex = &flexes.flexes[obj1id as usize];
            if flex.rigid {
                return Err(SpecError::new(format!(
                    "rigid flex '{}' in equality constraint {ei}",
                    eq.name1
                )));
            }
            if flex.dim > 1 && flex.elastic2d != 1 && flex.young > 0.0 {
                return Err(SpecError::new(
                    "flex constraints and elasticity (young) cannot both be present",
                ));
            }
            if flex.edgestiffness != 0.0 {
                return Err(SpecError::new(
                    "flex constraints and edge stiffness cannot both be present",
                ));
            }
            if eq.kind == EqualityType::FlexStrain {
                if !flex.interpolated {
                    return Err(SpecError::new(format!(
                        "flex strain equality requires an interpolated flex '{}'",
                        eq.name1
                    )));
                }
                if flex.elastic2d != 0 {
                    return Err(SpecError::new(format!(
                        "flex strain equality is not supported for interpolated shell flex '{}'; use elastic2d='both' instead",
                        eq.name1
                    )));
                }
                let cx = flex.cellcount[0];
                let cy = flex.cellcount[1];
                let cz = flex.cellcount[2];
                let d0 = eq.data[0] as i32;
                let d1 = eq.data[1] as i32;
                let d2 = eq.data[2] as i32;
                if d1 == -1 || d2 == -1 {
                    return Err(SpecError::new(format!(
                        "shell flex strain equality on volumetric flex '{}' (elastic2d == 0)",
                        eq.name1
                    )));
                }
                if d0 < 0 || d0 >= cx || d1 < 0 || d1 >= cy || d2 < 0 || d2 >= cz {
                    return Err(SpecError::new(format!(
                        "flex strain cell index out of range in equality constraint {ei}"
                    )));
                }
            }
        }

        let mut data = eq.data;
        if eq.kind == EqualityType::Connect && objtype == ObjType::Site {
            data = [0.0; MJ_NEQDATA];
        }
        if eq.kind == EqualityType::Weld {
            let is_body = objtype == ObjType::Body;
            let qzero = data[6] == 0.0 && data[7] == 0.0 && data[8] == 0.0 && data[9] == 0.0;
            data[11] = if is_body && qzero { 1.0 } else { 0.0 };
            if is_body && data[11] == 0.0 {
                let mut q = [data[6], data[7], data[8], data[9]];
                if norm_vec(&mut q) == 0.0 {
                    q = [1.0, 0.0, 0.0, 0.0];
                }
                data[6..10].copy_from_slice(&q);
            }
        }

        let stored_objtype = match eq.kind {
            EqualityType::Connect | EqualityType::Weld => objtype,
            _ => eq.objtype,
        };

        check_unique(&mut out.eq_map, "equality", &eq.name, ei)?;
        out.equalities.push(CompiledEquality {
            name: eq.name.clone(),
            kind: eq.kind,
            obj1id,
            obj2id,
            objtype: stored_objtype,
            active0: eq.active,
            solref: eq.solref,
            solimp: eq.solimp,
            data,
        });
    }

    // 5. Actuators.
    for (ai, a) in spec.actuators.iter().enumerate() {
        if a.plugin.active {
            return Err(SpecError::new(format!(
                "unsupported external actuator plugin '{}' on actuator '{}': dynamic C++ plugins are not supported in pure-Rust mode",
                a.plugin.plugin_name, a.name
            )));
        }
        if a.userdata.len() > tree.nuser.actuator {
            return Err(SpecError::new(format!(
                "user has more values than nuser_actuator in actuator '{}'",
                a.name
            )));
        }
        let mut userdata = a.userdata.clone();
        userdata.resize(tree.nuser.actuator, 0.0);

        if a.target.is_empty() {
            return Err(SpecError::new("missing transmission target for actuator"));
        }

        let mut trnid = [-1_i32; 2];
        match a.trntype {
            TrnType::Joint | TrnType::JointInParent => {
                let &jid = tree.joint_map.get(&a.target).ok_or_else(|| {
                    SpecError::new(format!(
                        "transmission target joint '{}' not found in actuator {ai}",
                        a.target
                    ))
                })?;
                trnid[0] = jid as i32;
            }
            TrnType::SliderCrank => {
                if a.slidersite.is_empty() {
                    return Err(SpecError::new(format!(
                        "missing base site for slider-crank '{}'",
                        a.name
                    )));
                }
                let &sid1 = tree.site_map.get(&a.slidersite).ok_or_else(|| {
                    SpecError::new(format!(
                        "base site '{}' not found for actuator {ai}",
                        a.slidersite
                    ))
                })?;
                if a.cranklength <= 0.0 {
                    return Err(SpecError::new("crank length must be positive in actuator"));
                }
                let &sid0 = tree.site_map.get(&a.target).ok_or_else(|| {
                    SpecError::new(format!(
                        "target site '{}' not found for slider-crank actuator {ai}",
                        a.target
                    ))
                })?;
                trnid = [sid0 as i32, sid1 as i32];
            }
            TrnType::Tendon => {
                let &tid = out.tendon_map.get(&a.target).ok_or_else(|| {
                    SpecError::new(format!(
                        "target tendon '{}' not found in actuator {ai}",
                        a.target
                    ))
                })?;
                trnid[0] = tid as i32;
            }
            TrnType::Site => {
                let &sid0 = tree.site_map.get(&a.target).ok_or_else(|| {
                    SpecError::new(format!(
                        "target site '{}' not found in actuator {ai}",
                        a.target
                    ))
                })?;
                trnid[0] = sid0 as i32;
                if !a.refsite.is_empty() {
                    let &sid1 = tree.site_map.get(&a.refsite).ok_or_else(|| {
                        SpecError::new(format!(
                            "reference site '{}' not found in actuator {ai}",
                            a.refsite
                        ))
                    })?;
                    trnid[1] = sid1 as i32;
                }
            }
            TrnType::Body => {
                let &bid = tree.body_map.get(&a.target).ok_or_else(|| {
                    SpecError::new(format!(
                        "target body '{}' not found in actuator {ai}",
                        a.target
                    ))
                })?;
                trnid[0] = bid as i32;
            }
            _ => {
                return Err(SpecError::new(format!(
                    "invalid transmission type {:?} in actuator '{}'",
                    a.trntype, a.name
                )));
            }
        }

        let mut ctrlnum = 1_usize;
        let mut ctrlspec = 0_i32;
        let mut outnum = 1_usize;
        let mut actdim = a.actdim;
        let mut actlimited = a.actlimited;
        let mut ctrlrange = a.ctrlrange;
        let mut actrange = a.actrange;
        let mut so3 = false;

        // SO3 geodesic servo.
        if a.gaintype == GainType::So3 || a.biastype == BiasType::So3 {
            if a.gaintype != GainType::So3 || a.biastype != BiasType::So3 {
                return Err(SpecError::new("gaintype and biastype must both be 'so3'"));
            }
            if !matches!(a.dyntype, DynType::None | DynType::Integrator) {
                return Err(SpecError::new(
                    "so3 requires dyntype 'none' or 'integrator'",
                ));
            }
            if (a.gainprm[0] + a.biasprm[1]).abs() > 0.0 {
                return Err(SpecError::new("so3 requires gainprm[0] == -biasprm[1]"));
            }
            match a.trntype {
                TrnType::Site => {
                    if a.refsite.is_empty() {
                        return Err(SpecError::new("so3 site transmission requires refsite"));
                    }
                }
                TrnType::Joint => {
                    if tree.joints[trnid[0] as usize].kind != JointType::Ball {
                        return Err(SpecError::new(
                            "so3 joint transmission requires a ball joint",
                        ));
                    }
                }
                _ => {
                    return Err(SpecError::new(
                        "so3 requires site or ball joint transmission",
                    ));
                }
            }
            if a.dyntype == DynType::Integrator {
                if actdim > 0 && actdim != 3 {
                    return Err(SpecError::new("so3 integrator requires actdim 3"));
                }
                actdim = 3;
                if actlimited == Limited::True && actrange[0] == 0.0 && actrange[1] == 0.0 {
                    actlimited = Limited::False;
                }
            }
            ctrlspec = if a.ctrlspec != 0 {
                a.ctrlspec
            } else {
                CtrlChart::ExpMap as i32
            };
            if ctrlspec == CtrlChart::Quat as i32 {
                if a.dyntype != DynType::None {
                    return Err(SpecError::new("so3 quat input requires dyntype 'none'"));
                }
                ctrlnum = 4;
            } else if ctrlspec == CtrlChart::ExpMap as i32 {
                ctrlnum = 3;
            } else {
                return Err(SpecError::new("so3 input must be expmap or quat"));
            }
            if is_limited(a.forcelimited, a.forcerange) && a.forcerange[0] != 0.0 {
                return Err(SpecError::new("so3 forcerange lower bound must be 0"));
            }
            outnum = 3;
            so3 = true;
        } else if a.gaintype == GainType::Pid {
            if a.biastype != BiasType::Affine {
                return Err(SpecError::new("pid requires biastype 'affine'"));
            }
            if !matches!(a.dyntype, DynType::None | DynType::Pid) {
                return Err(SpecError::new("pid requires dyntype 'none' or 'pid'"));
            }
            if a.dyntype == DynType::None && a.gainprm[0] != 0.0 {
                return Err(SpecError::new("ki requires dyntype 'pid'"));
            }
            if a.trntype == TrnType::Body {
                return Err(SpecError::new("pid cannot use body transmission"));
            }
            if a.dyntype == DynType::Pid {
                if a.dynprm[0] < 0.0 || a.dynprm[1] < 0.0 {
                    return Err(SpecError::new("pid imax and slewmax must be non-negative"));
                }
                let nslot = i32::from(a.dynprm[1] > 0.0) + i32::from(a.gainprm[0] > 0.0);
                if actdim > 0 && actdim != nslot {
                    return Err(SpecError::new(
                        "pid controller states require matching actdim",
                    ));
                }
                actdim = nslot;
            }
            ctrlspec = if a.ctrlspec != 0 {
                a.ctrlspec
            } else {
                ctrl_input::POS | ctrl_input::VEL
            };
            if (ctrlspec & !(ctrl_input::POS | ctrl_input::VEL | ctrl_input::FF)) != 0 {
                return Err(SpecError::new(
                    "pid inputs must be subset of [pos, vel, ff]",
                ));
            }
            if a.dyntype == DynType::Pid && (ctrlspec & ctrl_input::POS) == 0 {
                return Err(SpecError::new("pid controller states require pos input"));
            }
            ctrlnum = usize::from((ctrlspec & ctrl_input::POS) != 0)
                + usize::from((ctrlspec & ctrl_input::VEL) != 0)
                + usize::from((ctrlspec & ctrl_input::FF) != 0);
        } else if a.gaintype == GainType::DcMotor {
            ctrlspec = if a.ctrlspec != 0 {
                a.ctrlspec
            } else {
                ctrl_input::VOLTAGE
            };
            let allowed = ctrl_input::POS | ctrl_input::VEL | ctrl_input::FF | ctrl_input::VOLTAGE;
            if ctrlspec != ctrl_input::NONE && (ctrlspec & !allowed) != 0 {
                return Err(SpecError::new(
                    "dcmotor inputs must be 'none' or subset of [pos, vel, ff, voltage]",
                ));
            }
            let controller = if ctrlspec == ctrl_input::NONE {
                0
            } else {
                ctrlspec & (ctrl_input::POS | ctrl_input::VEL | ctrl_input::FF)
            };
            if controller != 0 && a.gainprm[1] <= 0.0 {
                return Err(SpecError::new(
                    "dcmotor controller inputs require positive motor constant",
                ));
            }
            if controller == 0
                && (a.gainprm[4] != 0.0 || a.gainprm[5] != 0.0 || a.gainprm[6] != 0.0)
            {
                return Err(SpecError::new(
                    "dcmotor controller gains require a controller input",
                ));
            }
            if a.gainprm[5] > 0.0 && (ctrlspec & ctrl_input::POS) == 0 {
                return Err(SpecError::new("dcmotor integral gain requires pos input"));
            }
            if controller == 0 && a.dynprm[7] > 0.0 {
                return Err(SpecError::new(
                    "dcmotor slew rate limiting requires a controller input",
                ));
            }
            ctrlnum = usize::from((ctrlspec & ctrl_input::POS) != 0)
                + usize::from((ctrlspec & ctrl_input::VEL) != 0)
                + usize::from((ctrlspec & ctrl_input::FF) != 0)
                + usize::from((ctrlspec & ctrl_input::VOLTAGE) != 0);
        } else if matches!(a.gaintype, GainType::Fixed | GainType::Affine) {
            if a.ctrlspec != 0
                && !matches!(
                    a.ctrlspec,
                    ctrl_input::POS | ctrl_input::VEL | ctrl_input::PRESSURE
                )
            {
                return Err(SpecError::new(
                    "fixed/affine gains take pos, vel, or pressure input",
                ));
            }
            ctrlspec = a.ctrlspec;
        }

        if a.dyntype == DynType::Pid && a.gaintype != GainType::Pid {
            return Err(SpecError::new("dyntype 'pid' requires gaintype 'pid'"));
        }

        // Damping & armature transmission restriction.
        let has_damp = a.damping.iter().any(|&v| v != 0.0);
        if (has_damp || a.armature != 0.0)
            && !matches!(
                a.trntype,
                TrnType::Joint | TrnType::JointInParent | TrnType::Tendon
            )
        {
            return Err(SpecError::new(
                "actuator damping/armature requires joint or tendon transmission",
            ));
        }
        if a.armature != 0.0 && a.trntype == TrnType::Tendon {
            let ten = &out.tendons[trnid[0] as usize];
            if ten.path.iter().any(|w| {
                matches!(
                    w.kind,
                    WrapType::Sphere | WrapType::Cylinder | WrapType::Spool
                )
            }) {
                return Err(SpecError::new(
                    "geom wrapping on tendon is not supported by actuator armature",
                ));
            }
        }

        // inheritrange.
        if ((a.gaintype == GainType::Fixed && (a.gainprm[0] + a.biasprm[1]).abs() == 0.0)
            || a.gaintype == GainType::Pid)
            && a.biastype == BiasType::Affine
            && a.inheritrange > 0.0
        {
            let target_range = match a.trntype {
                TrnType::Joint => {
                    let j = &tree.joints[trnid[0] as usize];
                    if !matches!(j.kind, JointType::Hinge | JointType::Slide) {
                        return Err(SpecError::new(
                            "inheritrange only works with hinge and slide joints",
                        ));
                    }
                    j.range
                }
                TrnType::Tendon => out.tendons[trnid[0] as usize].range,
                _ => {
                    return Err(SpecError::new(
                        "inheritrange only works with joint and tendon transmission",
                    ));
                }
            };
            if (target_range[0] - target_range[1]).abs() == 0.0 {
                return Err(SpecError::new(
                    "inheritrange used but target has no range defined",
                ));
            }
            let mean = f64::midpoint(target_range[0], target_range[1]);
            let radius = 0.5 * (target_range[1] - target_range[0]) * a.inheritrange;
            match a.dyntype {
                DynType::None | DynType::FilterExact | DynType::Pid => {
                    ctrlrange = [mean - radius, mean + radius];
                }
                DynType::Integrator => {
                    actrange = [mean - radius, mean + radius];
                }
                _ => {
                    return Err(SpecError::new(
                        "inheritrange only available for position, pid, and intvelocity actuators",
                    ));
                }
            }
        }

        // Limit checks.
        check_auto_limited(
            spec.compiler.autolimits,
            "actuator",
            "force",
            a.forcelimited,
            a.forcerange,
        )?;
        check_auto_limited(
            spec.compiler.autolimits,
            "actuator",
            "ctrl",
            a.ctrllimited,
            ctrlrange,
        )?;
        check_auto_limited(
            spec.compiler.autolimits,
            "actuator",
            "act",
            actlimited,
            actrange,
        )?;
        let forcelim = is_limited(a.forcelimited, a.forcerange);
        let ctrllim = is_limited(a.ctrllimited, ctrlrange);
        let actlim = is_limited(actlimited, actrange);
        if forcelim && a.forcerange[0] >= a.forcerange[1] {
            return Err(SpecError::new("invalid force range for actuator"));
        }
        if ctrllim && ctrlrange[0] >= ctrlrange[1] {
            return Err(SpecError::new("invalid control range for actuator"));
        }
        if actlim && actrange[0] >= actrange[1] {
            return Err(SpecError::new("invalid actrange for actuator"));
        }
        if actlim && a.dyntype == DynType::None {
            return Err(SpecError::new(
                "actrange specified but dyntype is 'none' in actuator",
            ));
        }

        // actdim resolution.
        if !a.plugin.active {
            if actdim > 1
                && !matches!(a.dyntype, DynType::User | DynType::DcMotor | DynType::Pid)
                && !so3
            {
                return Err(SpecError::new(
                    "actdim > 1 is only allowed for user, dcmotor, pid, or so3",
                ));
            }
            if actdim == 1 && a.dyntype == DynType::None {
                return Err(SpecError::new("invalid actdim 1 in stateless actuator"));
            }
            if actdim == 0 && !matches!(a.dyntype, DynType::None | DynType::DcMotor) {
                return Err(SpecError::new("invalid actdim 0 in stateful actuator"));
            }
        }
        let dcmotor_nslot = i32::from(a.dynprm[7] > 0.0)
            + i32::from(a.gainprm[5] > 0.0)
            + i32::from(a.dynprm[2] > 0.0)
            + i32::from(a.dynprm[5] > 0.0)
            + i32::from(a.dynprm[0] > 0.0);
        if a.dyntype == DynType::DcMotor && !a.plugin.active && actdim < 0 {
            actdim = dcmotor_nslot;
        }
        if actdim < 0 {
            actdim = i32::from(a.dyntype != DynType::None);
        }
        if a.dyntype == DynType::Integrator && (actdim as usize) < ctrlnum {
            return Err(SpecError::new(
                "integrator dynamics require one activation per input",
            ));
        }
        if matches!(
            a.dyntype,
            DynType::Filter | DynType::FilterExact | DynType::Muscle
        ) && ctrlnum < 1
        {
            return Err(SpecError::new(
                "filter and muscle dynamics require at least one input",
            ));
        }
        if (a.dyntype == DynType::DcMotor
            || a.gaintype == GainType::DcMotor
            || a.biastype == BiasType::DcMotor)
            && !a.plugin.active
            && actdim != dcmotor_nslot
        {
            return Err(SpecError::new(format!(
                "DC motor parameters require actdim {dcmotor_nslot}, got {actdim}"
            )));
        }
        if a.dyntype == DynType::DcMotor && !a.actearly {
            return Err(SpecError::new("actearly cannot be false for DC motor"));
        }

        // Muscle parameter checks.
        for prm in [
            (a.gaintype == GainType::Muscle).then_some(&a.gainprm),
            (a.biastype == BiasType::Muscle).then_some(&a.biasprm),
        ]
        .into_iter()
        .flatten()
        {
            if prm[0] >= prm[1] {
                return Err(SpecError::new("range[0] < range[1] required in muscle"));
            }
            if prm[4] >= 1.0 || prm[5] <= 1.0 {
                return Err(SpecError::new("lmin < 1 < lmax required in muscle"));
            }
            if prm[3] <= 0.0 || prm[6] <= 0.0 || prm[7] <= 0.0 || prm[8] <= 0.0 {
                return Err(SpecError::new(
                    "positive scale, vmax, fpmax, fvmax required in muscle",
                ));
            }
        }

        // History validation.
        if a.nsample < 0 {
            return Err(SpecError::new("negative nsample in actuator"));
        }
        if a.delay > 0.0 && a.nsample <= 0 {
            return Err(SpecError::new(
                "setting delay > 0 without a history buffer in actuator",
            ));
        }
        if a.nsample > MAX_HISTORY_SAMPLES {
            return Err(SpecError::new("at most 2^24 samples in actuator history"));
        }
        if !(0..=2).contains(&a.interp) {
            return Err(SpecError::new("interp must be 0, 1, or 2 in actuator"));
        }

        if (a.delay > 0.0 || a.nsample > 0) && ctrlnum == 0 {
            return Err(SpecError::new(
                "history and delay require an input in actuator",
            ));
        }

        let mut ctrllimiteds = [false; 4];
        let mut ctrlranges = [[0.0_f64; 2]; 4];
        for j in 0..ctrlnum.min(4) {
            ctrllimiteds[j] = ctrllim;
            ctrlranges[j] = ctrlrange;
        }
        if a.gaintype == GainType::Pid {
            let mut j = usize::from((ctrlspec & ctrl_input::POS) != 0);
            if (ctrlspec & ctrl_input::VEL) != 0 {
                ctrllimiteds[j] = a.velrange[0] < a.velrange[1];
                ctrlranges[j] = a.velrange;
                j += 1;
            }
            if (ctrlspec & ctrl_input::FF) != 0 {
                ctrllimiteds[j] = a.ffrange[0] < a.ffrange[1];
                ctrlranges[j] = a.ffrange;
            }
        }

        let compiled_trntype = if so3 { TrnType::So3 } else { a.trntype };

        check_unique(&mut out.actuator_map, "actuator", &a.name, ai)?;
        out.actuators.push(CompiledActuator {
            name: a.name.clone(),
            trntype: compiled_trntype,
            dyntype: a.dyntype,
            gaintype: a.gaintype,
            biastype: a.biastype,
            trnid,
            actdim,
            actearly: a.actearly,
            ctrlnum,
            ctrlspec,
            outnum,
            group: a.group,
            ctrllimiteds,
            ctrlranges,
            forcelimited: forcelim,
            actlimited: actlim,
            dynprm: a.dynprm,
            gainprm: a.gainprm,
            biasprm: a.biasprm,
            gear: a.gear,
            cranklength: a.cranklength,
            lengthrange: a.lengthrange,
            forcerange: a.forcerange,
            actrange,
            damping: a.damping,
            armature: a.armature,
            nsample: a.nsample,
            interp: a.interp,
            delay: a.delay,
            userdata,
            pending_act: a.pending_act.clone(),
            pending_ctrl: a.pending_ctrl.clone(),
        });
    }

    // 6. Sensors.
    for (si, s) in spec.sensors.iter().enumerate() {
        if s.plugin.active || s.kind == SensorType::Plugin {
            return Err(SpecError::new(format!(
                "unsupported external sensor plugin '{}' on sensor '{}': dynamic C++ plugins are not supported in pure-Rust mode",
                s.plugin.plugin_name, s.name
            )));
        }
        if s.userdata.len() > tree.nuser.sensor {
            return Err(SpecError::new(
                "user has more values than nuser_sensor in sensor",
            ));
        }
        let mut userdata = s.userdata.clone();
        userdata.resize(tree.nuser.sensor, 0.0);

        if s.noise < 0.0 {
            return Err(SpecError::new("negative noise in sensor"));
        }
        if s.cutoff < 0.0 {
            return Err(SpecError::new("negative cutoff in sensor"));
        }
        if s.interval[0] < 0.0 {
            return Err(SpecError::new("negative interval in sensor"));
        }
        if s.interval[1] > 0.0 {
            return Err(SpecError::new("positive phase in sensor"));
        }
        if s.interval[0] > 0.0 && s.interval[1] <= -s.interval[0] {
            return Err(SpecError::new(
                "phase must be greater than -period in sensor",
            ));
        }
        if s.nsample < 0 {
            return Err(SpecError::new("negative nsample in sensor"));
        }
        if s.delay > 0.0 && s.nsample <= 0 {
            return Err(SpecError::new(
                "setting delay > 0 without a history buffer in sensor",
            ));
        }
        if s.nsample > MAX_HISTORY_SAMPLES {
            return Err(SpecError::new("at most 2^24 samples in sensor history"));
        }
        if !(0..=2).contains(&s.interp) {
            return Err(SpecError::new("interp must be 0, 1, or 2 in sensor"));
        }

        let resolve_obj = |ot: ObjType, name: &str| -> Result<i32, SpecError> {
            if ot == ObjType::Unknown || name.is_empty() {
                return Ok(-1);
            }
            lookup_object_id(ot, name, tree, &out, flex_map).ok_or_else(|| {
                SpecError::new(format!(
                    "unknown object '{name}' (type {ot:?}) in sensor '{}'",
                    s.name
                ))
            })
        };

        let objid = if s.objname.is_empty() {
            -1
        } else {
            resolve_obj(s.objtype, &s.objname)?
        };
        let refid = if s.refname.is_empty() {
            -1
        } else {
            resolve_obj(s.reftype, &s.refname)?
        };

        let mut datatype = if s.kind == SensorType::User {
            s.datatype
        } else {
            sensor_datatype(s.kind)
        };
        let mut needstage = if matches!(s.kind, SensorType::User | SensorType::Plugin) {
            s.needstage
        } else {
            sensor_needstage(s.kind)
        };
        let is_spatial_obj = |ot: ObjType| {
            matches!(
                ot,
                ObjType::Body | ObjType::XBody | ObjType::Geom | ObjType::Site | ObjType::Camera
            )
        };

        // Sensor-specific checks & dim calculation.
        let dim: usize = match s.kind {
            SensorType::Touch
            | SensorType::Accelerometer
            | SensorType::Velocimeter
            | SensorType::Gyro
            | SensorType::Force
            | SensorType::Torque
            | SensorType::Magnetometer => {
                if s.objtype != ObjType::Site || objid < 0 {
                    return Err(SpecError::new("sensor must be attached to site"));
                }
                if s.kind == SensorType::Touch { 1 } else { 3 }
            }
            SensorType::CamProjection => {
                if s.objtype != ObjType::Site || objid < 0 {
                    return Err(SpecError::new(
                        "camprojection sensor must be attached to site",
                    ));
                }
                if s.reftype != ObjType::Camera || refid < 0 {
                    return Err(SpecError::new(
                        "camprojection sensor requires camera reference",
                    ));
                }
                let cam = &tree.cameras[refid as usize];
                if cam.resolution[0] <= 0 || cam.resolution[1] <= 0 {
                    return Err(SpecError::new(
                        "camprojection requires positive camera resolution",
                    ));
                }
                if cam.proj == ProjectionType::Fisheye {
                    return Err(SpecError::new(
                        "camprojection not supported for fisheye cameras",
                    ));
                }
                2
            }
            SensorType::Rangefinder => {
                if !matches!(s.objtype, ObjType::Site | ObjType::Camera) || objid < 0 {
                    return Err(SpecError::new(
                        "rangefinder must be attached to site or camera",
                    ));
                }
                let ds = s.intprm[0];
                let mask = (1_i32 << MJ_NRAYDATA) - 1;
                if ds <= 0 || (ds & mask) == 0 || (ds & !mask) != 0 {
                    return Err(SpecError::new(format!("invalid rangefinder dataspec {ds}")));
                }
                let num_rays = if s.objtype == ObjType::Camera {
                    let cam = &tree.cameras[objid as usize];
                    if cam.resolution[0] <= 0 || cam.resolution[1] <= 0 {
                        return Err(SpecError::new(
                            "rangefinder camera requires positive resolution",
                        ));
                    }
                    if cam.proj == ProjectionType::Fisheye {
                        return Err(SpecError::new(
                            "rangefinder not supported for fisheye cameras",
                        ));
                    }
                    (cam.resolution[0] as usize) * (cam.resolution[1] as usize)
                } else {
                    1
                };
                raydata_size(ds) * num_rays
            }
            SensorType::JointPos | SensorType::JointVel | SensorType::JointActFrc => {
                if s.objtype != ObjType::Joint || objid < 0 {
                    return Err(SpecError::new("sensor must be attached to joint"));
                }
                if !matches!(
                    tree.joints[objid as usize].kind,
                    JointType::Slide | JointType::Hinge
                ) {
                    return Err(SpecError::new("joint must be slide or hinge in sensor"));
                }
                1
            }
            SensorType::TendonPos | SensorType::TendonVel | SensorType::TendonActFrc => {
                if s.objtype != ObjType::Tendon || objid < 0 {
                    return Err(SpecError::new("sensor must be attached to tendon"));
                }
                1
            }
            SensorType::ActuatorPos | SensorType::ActuatorVel | SensorType::ActuatorFrc => {
                if s.objtype != ObjType::Actuator || objid < 0 {
                    return Err(SpecError::new("sensor must be attached to actuator"));
                }
                out.actuators[objid as usize].outnum
            }
            SensorType::BallQuat | SensorType::BallAngVel => {
                if s.objtype != ObjType::Joint || objid < 0 {
                    return Err(SpecError::new("sensor must be attached to joint"));
                }
                if tree.joints[objid as usize].kind != JointType::Ball {
                    return Err(SpecError::new("joint must be ball in sensor"));
                }
                if s.kind == SensorType::BallQuat { 4 } else { 3 }
            }
            SensorType::JointLimitPos | SensorType::JointLimitVel | SensorType::JointLimitFrc => {
                if s.objtype != ObjType::Joint || objid < 0 {
                    return Err(SpecError::new("sensor must be attached to joint"));
                }
                if !tree.joints[objid as usize].limited {
                    return Err(SpecError::new("joint must be limited in sensor"));
                }
                1
            }
            SensorType::TendonLimitPos
            | SensorType::TendonLimitVel
            | SensorType::TendonLimitFrc => {
                if s.objtype != ObjType::Tendon || objid < 0 {
                    return Err(SpecError::new("sensor must be attached to tendon"));
                }
                if !out.tendons[objid as usize].limited {
                    return Err(SpecError::new("tendon must be limited in sensor"));
                }
                1
            }
            SensorType::FramePos
            | SensorType::FrameXAxis
            | SensorType::FrameYAxis
            | SensorType::FrameZAxis
            | SensorType::FrameLinVel
            | SensorType::FrameAngVel
            | SensorType::FrameLinAcc
            | SensorType::FrameAngAcc => {
                if !is_spatial_obj(s.objtype) || objid < 0 {
                    return Err(SpecError::new(
                        "frame sensor must be attached to (x)body, geom, site, or camera",
                    ));
                }
                3
            }
            SensorType::FrameQuat => {
                if !is_spatial_obj(s.objtype) || objid < 0 {
                    return Err(SpecError::new(
                        "framequat sensor must be attached to (x)body, geom, site, or camera",
                    ));
                }
                4
            }
            SensorType::SubtreeCom | SensorType::SubtreeLinVel | SensorType::SubtreeAngMom => {
                if s.objtype != ObjType::Body || objid < 0 {
                    return Err(SpecError::new("subtree sensor must be attached to body"));
                }
                3
            }
            SensorType::InsideSite => {
                if !is_spatial_obj(s.objtype) || objid < 0 {
                    return Err(SpecError::new(
                        "insidesite must be attached to (x)body, geom, site, or camera",
                    ));
                }
                if s.reftype != ObjType::Site || refid < 0 {
                    return Err(SpecError::new("insidesite requires a site reference"));
                }
                if s.intprm[0] != 0 {
                    if s.objtype == ObjType::Camera {
                        return Err(SpecError::new(
                            "camera is not supported in enclosed insidesite sensor",
                        ));
                    }
                    datatype = DataType::Real;
                }
                1
            }
            SensorType::GeomDist | SensorType::GeomNormal | SensorType::GeomFromTo => {
                if !matches!(s.objtype, ObjType::Body | ObjType::Geom | ObjType::Site)
                    || !matches!(s.reftype, ObjType::Body | ObjType::Geom | ObjType::Site)
                    || objid < 0
                    || refid < 0
                {
                    return Err(SpecError::new(
                        "geom distance sensor must reference body, geom, or site",
                    ));
                }
                if s.objtype == s.reftype && objid == refid {
                    return Err(SpecError::new(
                        "1st object must differ from 2nd object in geom distance sensor",
                    ));
                }
                if (s.objtype == ObjType::Geom
                    && tree.geoms[objid as usize].kind == GeomType::Hfield)
                    || (s.reftype == ObjType::Geom
                        && tree.geoms[refid as usize].kind == GeomType::Hfield)
                {
                    return Err(SpecError::new(
                        "height fields are not supported in geom distance sensors",
                    ));
                }
                if s.objtype == ObjType::Site || s.reftype == ObjType::Site {
                    let has_geom_kind = |ot: ObjType, oid: i32, kind: GeomType| -> bool {
                        if ot == ObjType::Geom {
                            return tree.geoms[oid as usize].kind == kind;
                        }
                        if ot == ObjType::Body {
                            let bid = oid as usize;
                            return tree.geoms.iter().any(|g| g.bodyid == bid && g.kind == kind);
                        }
                        false
                    };
                    if has_geom_kind(s.objtype, objid, GeomType::Hfield)
                        || has_geom_kind(s.reftype, refid, GeomType::Hfield)
                    {
                        return Err(SpecError::new(
                            "height fields are not supported in geom distance sensors",
                        ));
                    }
                    if has_geom_kind(s.objtype, objid, GeomType::Sdf)
                        || has_geom_kind(s.reftype, refid, GeomType::Sdf)
                    {
                        return Err(SpecError::new(
                            "SDF geoms are not supported with sites in geom distance sensors",
                        ));
                    }
                }
                match s.kind {
                    SensorType::GeomDist => 1,
                    SensorType::GeomNormal => 3,
                    SensorType::GeomFromTo => 6,
                    _ => unreachable!(),
                }
            }
            SensorType::Contact => {
                let ds = s.intprm[0];
                let mask = (1_i32 << MJ_NCONDATA) - 1;
                if ds <= 0 || (ds & mask) == 0 || (ds & !mask) != 0 {
                    return Err(SpecError::new(format!("invalid contact dataspec {ds}")));
                }
                let reduce = s.intprm[1];
                if !(0..=3).contains(&reduce) {
                    return Err(SpecError::new(format!(
                        "invalid contact sensor reduce mode {reduce}"
                    )));
                }
                if s.intprm[2] <= 0 {
                    return Err(SpecError::new("contact sensor num must be positive"));
                }
                let need_acc = (ds & (1 << (ConDataField::Force as i32))) != 0
                    || (ds & (1 << (ConDataField::Torque as i32))) != 0
                    || reduce == 2
                    || reduce == 3;
                let need_vel = (ds & (1 << (ConDataField::LinVel as i32))) != 0
                    || (ds & (1 << (ConDataField::AngVel as i32))) != 0;
                if reduce == 3 && need_vel {
                    return Err(SpecError::new(
                        "netforce reduction is incompatible with linvel or angvel",
                    ));
                }
                needstage = if need_acc {
                    Stage::Acc
                } else if need_vel {
                    Stage::Vel
                } else {
                    Stage::Pos
                };
                (s.intprm[2] as usize) * condata_size(ds)
            }
            SensorType::EPotential | SensorType::EKinetic | SensorType::Clock => 1,
            SensorType::Tactile => {
                if s.objtype != ObjType::Mesh || objid < 0 {
                    return Err(SpecError::new("tactile sensor requires mesh"));
                }
                if s.reftype != ObjType::Geom || refid < 0 {
                    return Err(SpecError::new("tactile sensor requires geom"));
                }
                3 * (tree.assets.meshes[objid as usize].vert.len() / 3)
            }
            SensorType::User => {
                if s.dim < 0 {
                    return Err(SpecError::new("sensor dim must be non-negative"));
                }
                if datatype == DataType::Axis && s.dim != 3 {
                    return Err(SpecError::new("datatype AXIS requires dim=3"));
                }
                if datatype == DataType::Quaternion && s.dim != 4 {
                    return Err(SpecError::new("datatype QUATERNION requires dim=4"));
                }
                s.dim as usize
            }
            SensorType::Plugin => 0,
        };

        if s.cutoff > 0.0
            && (datatype == DataType::Quaternion
                || (datatype == DataType::Axis && s.kind != SensorType::GeomNormal))
        {
            return Err(SpecError::new(
                "cutoff applied to axis or quaternion datatype in sensor",
            ));
        }

        check_unique(&mut out.sensor_map, "sensor", &s.name, si)?;
        out.sensors.push(CompiledSensor {
            name: s.name.clone(),
            kind: s.kind,
            datatype,
            needstage,
            objtype: s.objtype,
            objid,
            reftype: s.reftype,
            refid,
            intprm: s.intprm,
            dim,
            cutoff: s.cutoff,
            noise: s.noise,
            nsample: s.nsample,
            interp: s.interp,
            delay: s.delay,
            interval: s.interval,
            userdata,
        });
    }

    // 7. Numerics.
    for (ni, n) in spec.numerics.iter().enumerate() {
        let target_len = if n.size > 0 {
            n.size as usize
        } else {
            n.data.len()
        };
        if n.data.len() > target_len {
            return Err(SpecError::new(format!(
                "numeric '{}' has more data than size",
                n.name
            )));
        }
        let mut data = n.data.clone();
        data.resize(target_len, 0.0);
        check_unique(&mut out.numeric_map, "numeric", &n.name, ni)?;
        out.numerics.push(CompiledNumeric {
            name: n.name.clone(),
            data,
        });
    }

    // 8. Texts.
    for (ti, t) in spec.texts.iter().enumerate() {
        check_unique(&mut out.text_map, "text", &t.name, ti)?;
        out.texts.push(CompiledText {
            name: t.name.clone(),
            data: t.data.clone(),
        });
    }

    // 9. Tuples (pre-register tuple & key names so self-, forward-tuple, and key references resolve).
    for (ki, key) in spec.keys.iter().enumerate() {
        check_unique(&mut out.key_map, "key", &key.name, ki)?;
    }
    for (ti, tup) in spec.tuples.iter().enumerate() {
        check_unique(&mut out.tuple_map, "tuple", &tup.name, ti)?;
    }
    for (ti, tup) in spec.tuples.iter().enumerate() {
        if tup.objtype.len() != tup.objname.len()
            || (!tup.objprm.is_empty() && tup.objprm.len() != tup.objtype.len())
        {
            return Err(SpecError::new(format!(
                "tuple '{}' (id = {ti}) has object arrays with different sizes",
                tup.name
            )));
        }
        if tup.objtype.is_empty() {
            return Err(SpecError::new(format!(
                "tuple '{}' (id = {ti}) is empty",
                tup.name
            )));
        }
        let n = tup.objtype.len();
        let mut objid = Vec::with_capacity(n);
        let mut objprm = Vec::with_capacity(n);
        for i in 0..n {
            let id = lookup_object_id(tup.objtype[i], &tup.objname[i], tree, &out, flex_map)
                .ok_or_else(|| {
                    SpecError::new(format!(
                        "unknown tuple element '{}' in tuple '{}'",
                        tup.objname[i], tup.name
                    ))
                })?;
            objid.push(id);
            objprm.push(tup.objprm.get(i).copied().unwrap_or(0.0));
        }
        out.tuples.push(CompiledTuple {
            name: tup.name.clone(),
            objtype: tup.objtype.clone(),
            objid,
            objprm,
        });
    }

    Ok(out)
}

fn lookup_object_id(
    objtype: ObjType,
    name: &str,
    tree: &CompiledTree,
    objs: &CompiledObjects,
    flex_map: &HashMap<String, usize>,
) -> Option<i32> {
    let idx = match objtype {
        ObjType::Body | ObjType::XBody => tree.body_map.get(name).copied(),
        ObjType::Joint => tree.joint_map.get(name).copied(),
        ObjType::Geom => tree.geom_map.get(name).copied(),
        ObjType::Site => tree.site_map.get(name).copied(),
        ObjType::Camera => tree.cam_map.get(name).copied(),
        ObjType::Light => tree.light_map.get(name).copied(),
        ObjType::Flex => flex_map.get(name).copied(),
        ObjType::Mesh => tree.assets.mesh_map.get(name).copied(),
        ObjType::Skin => tree.assets.skin_map.get(name).copied(),
        ObjType::Hfield => tree.assets.hfield_map.get(name).copied(),
        ObjType::Texture => tree.assets.texture_map.get(name).copied(),
        ObjType::Material => tree.assets.material_map.get(name).copied(),
        ObjType::Pair => objs.pair_map.get(name).copied(),
        ObjType::Exclude => objs.exclude_map.get(name).copied(),
        ObjType::Equality => objs.eq_map.get(name).copied(),
        ObjType::Tendon => objs.tendon_map.get(name).copied(),
        ObjType::Actuator => objs.actuator_map.get(name).copied(),
        ObjType::Sensor => objs.sensor_map.get(name).copied(),
        ObjType::Numeric => objs.numeric_map.get(name).copied(),
        ObjType::Text => objs.text_map.get(name).copied(),
        ObjType::Tuple => objs.tuple_map.get(name).copied(),
        ObjType::Key => objs.key_map.get(name).copied(),
        _ => None,
    }?;
    Some(idx as i32)
}

const fn sensor_datatype(kind: SensorType) -> DataType {
    match kind {
        SensorType::Touch | SensorType::InsideSite => DataType::Positive,
        SensorType::FrameXAxis
        | SensorType::FrameYAxis
        | SensorType::FrameZAxis
        | SensorType::GeomNormal => DataType::Axis,
        SensorType::BallQuat | SensorType::FrameQuat => DataType::Quaternion,
        _ => DataType::Real,
    }
}

const fn sensor_needstage(kind: SensorType) -> Stage {
    match kind {
        SensorType::Touch
        | SensorType::Accelerometer
        | SensorType::Force
        | SensorType::Torque
        | SensorType::ActuatorFrc
        | SensorType::JointActFrc
        | SensorType::TendonActFrc
        | SensorType::JointLimitFrc
        | SensorType::TendonLimitFrc
        | SensorType::FrameLinAcc
        | SensorType::FrameAngAcc
        | SensorType::Contact => Stage::Acc,
        SensorType::Velocimeter
        | SensorType::Gyro
        | SensorType::JointVel
        | SensorType::TendonVel
        | SensorType::ActuatorVel
        | SensorType::BallAngVel
        | SensorType::JointLimitVel
        | SensorType::TendonLimitVel
        | SensorType::FrameLinVel
        | SensorType::FrameAngVel
        | SensorType::SubtreeLinVel
        | SensorType::SubtreeAngMom
        | SensorType::Tactile => Stage::Vel,
        _ => Stage::Pos,
    }
}

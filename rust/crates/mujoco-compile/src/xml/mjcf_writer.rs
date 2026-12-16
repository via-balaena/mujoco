// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust MuJoCo 4.1.1 MJCF XML writer (`src/xml/xml_native_writer.cc` port).
//!
//! Serializes any [`MjSpec`] into canonical, schema-valid, 2-space-indented MJCF 4.1.1 XML that
//! round-trips cleanly through [`crate::xml::parse_mjcf_str`].

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::fs;
use std::path::Path;

#[cfg(not(feature = "extensions"))]
use mujoco_types::MJ_MAX_POLYCOEF;
use mujoco_types::{
    ConeType, DataType, EqualityType, FricMix, GainType, Integrator, JacobianType, JointType,
    LrMode, MJ_NBIAS, MJ_NDYN, MJ_NGAIN, MjLROpt, MjOption, MjVisual, ObjType, Real, SensorType,
    SolMix, SolverType, Stage, TextureRole, TrnType, WrapType, ctrl_input, real_to_f64,
};

use crate::defaults::DefaultClass;
use crate::spec::{
    ActuatorKind, ActuatorSpec, AlignFree, BodySpec, CameraSpec, EqualitySpec, FlexSpec, FrameSpec,
    GeomInertia, GeomSpec, HFieldSpec, JointSpec, KeySpec, LightSpec, MJ_CAMOUT_RGB, MaterialSpec,
    MeshSpec, MjSpec, Orientation, OrientationType, PairSpec, PluginSpec, SensorSpec, SiteSpec,
    SkinSpec, TendonSpec, TextureSpec, is_defined,
};
use crate::xml::dom::{XmlElement, XmlError};
use crate::xml::schema::{
    ADHESIONSIDE_MAP, ALIGNFREE_MAP, BIAS_MAP, BODYSLEEP_MAP, BUILTIN_MAP, CAMLIGHT_MAP,
    CAMOUT_MAP, COLORSPACE_MAP, CONDATA_MAP, CONE_MAP, CONFLICT_MAP, CUBE_FILE_ATTRS, DATATYPE_MAP,
    DISABLE_FLAGS, DYN_MAP, ELASTIC2D_MAP, EMBED_MAP, ENABLE_FLAGS, FLEXSECTION_MAP, FLEXSELF_MAP,
    FRAMEOBJ_MAP, FRICMIX_MAP, GAIN_MAP, GEOMTYPE_MAP, INERTIAFROMGEOM_MAP, INPUTBIT_MAP,
    INPUTCHART_MAP, INTEGRATOR_MAP, INTERP_MAP, JACOBIAN_MAP, JOINTTYPE_MAP, LIGHTTYPE_MAP,
    LIMITED_MAP, LRMODE_MAP, MARK_MAP, MESHBUILTIN_MAP, MESHINERTIA_MAP, PASSTHROUGH_MAP,
    PROJECTION_MAP, RAYDATA_MAP, REDUCE_MAP, SCALING_MAP, SOLMIX_MAP, SOLVER_MAP, STAGE_MAP,
    TEXROLE_MAP, TEXTURE_MAP, find_static_value, objtype_to_str,
};

/// Serialize an [`MjSpec`] into a canonical MJCF 4.1.1 XML string (`mj_saveXMLString`).
pub fn save_xml_string(spec: &MjSpec) -> Result<String, XmlError> {
    let root = build_mjcf_tree(spec)?;
    Ok(root.to_xml_string(true))
}

/// Serialize an [`MjSpec`] directly to an MJCF XML file on disk (`mj_saveXML`).
pub fn save_xml_file(spec: &MjSpec, path: impl AsRef<Path>) -> Result<(), XmlError> {
    let xml = save_xml_string(spec)?;
    fs::write(path.as_ref(), xml).map_err(|e| {
        XmlError::new(format!(
            "Error writing XML file '{}': {e}",
            path.as_ref().display()
        ))
    })
}

/// Build the root `<mujoco>` DOM element for `spec`.
pub(crate) fn build_mjcf_tree(spec: &MjSpec) -> Result<XmlElement, XmlError> {
    let mut root = XmlElement::new("mujoco");
    if !spec.modelname.is_empty() && spec.modelname != "MuJoCo Model" {
        root.set_attr("model", &spec.modelname);
    }
    if !spec.comment.is_empty() {
        root.push_comment(&spec.comment);
    }

    write_compiler(&mut root, spec);
    write_option(&mut root, spec);
    write_size(&mut root, spec);
    write_statistic(&mut root, spec);
    write_visual(&mut root, spec);
    write_defaults(&mut root, spec);
    write_extension(&mut root, spec);
    write_custom(&mut root, spec);
    write_asset(&mut root, spec);
    write_worldbody(&mut root, spec);
    write_deformable(&mut root, spec)?;
    write_contact(&mut root, spec);
    write_equality(&mut root, spec)?;
    write_tendon(&mut root, spec);
    write_actuator(&mut root, spec);
    write_sensor(&mut root, spec);
    write_keyframe(&mut root, spec);

    Ok(root)
}

// ------------------------------------ Formatting Helpers -----------------------------------------

fn fmt_f64(v: f64) -> String {
    if v == 0.0 {
        return "0".to_owned();
    }
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if v.is_nan() {
        return "nan".to_owned();
    }
    // Preserve clean integer look when exact.
    if v.fract() == 0.0 && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    format!("{v}")
}

fn fmt_f32(v: f32) -> String {
    if v == 0.0 {
        return "0".to_owned();
    }
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if v.is_nan() {
        return "nan".to_owned();
    }
    if v.fract() == 0.0 && v.abs() < 1e7 {
        return format!("{}", v as i64);
    }
    format!("{v}")
}

fn fmt_f64_slice(vals: &[f64]) -> String {
    vals.iter()
        .map(|&v| fmt_f64(v))
        .collect::<Vec<_>>()
        .join(" ")
}

fn fmt_real_slice(vals: &[Real]) -> String {
    vals.iter()
        .map(|&v| fmt_f64(real_to_f64(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

fn fmt_f32_slice(vals: &[f32]) -> String {
    vals.iter()
        .map(|&v| fmt_f32(v))
        .collect::<Vec<_>>()
        .join(" ")
}

fn fmt_i32_slice(vals: &[i32]) -> String {
    vals.iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

fn set_str(elem: &mut XmlElement, name: &str, val: &str) {
    if !val.is_empty() {
        elem.set_attr(name, val);
    }
}

fn set_str_if_diff(elem: &mut XmlElement, name: &str, val: &str, def: &str) {
    if val != def && !val.is_empty() {
        elem.set_attr(name, val);
    }
}

fn set_bool(elem: &mut XmlElement, name: &str, val: bool, def: bool) {
    if val != def {
        elem.set_attr(name, if val { "true" } else { "false" });
    }
}

fn set_i32(elem: &mut XmlElement, name: &str, val: i32, def: i32) {
    if val != def {
        elem.set_attr(name, val.to_string());
    }
}

fn set_f64(elem: &mut XmlElement, name: &str, val: f64, def: f64) {
    if is_defined(val) && (val != def || !is_defined(def)) {
        elem.set_attr(name, fmt_f64(val));
    }
}

fn set_real(elem: &mut XmlElement, name: &str, val: Real, def: Real) {
    set_f64(elem, name, real_to_f64(val), real_to_f64(def));
}

fn set_f32(elem: &mut XmlElement, name: &str, val: f32, def: f32) {
    if !val.is_nan() && (val != def || def.is_nan()) {
        elem.set_attr(name, fmt_f32(val));
    }
}

fn set_f64_arr(elem: &mut XmlElement, name: &str, vals: &[f64], def: &[f64], trim: bool) {
    if vals.iter().any(|v| v.is_nan()) {
        return;
    }
    if vals == def {
        return;
    }
    let mut n = vals.len();
    if trim {
        while n > 1 && vals[n - 1] == def[n - 1] {
            n -= 1;
        }
    }
    elem.set_attr(name, fmt_f64_slice(&vals[..n]));
}

fn set_real_arr(elem: &mut XmlElement, name: &str, vals: &[Real], def: &[Real], trim: bool) {
    if vals.iter().any(|v| real_to_f64(*v).is_nan()) {
        return;
    }
    if vals == def {
        return;
    }
    let mut n = vals.len();
    if trim {
        while n > 1 && vals[n - 1] == def[n - 1] {
            n -= 1;
        }
    }
    elem.set_attr(name, fmt_real_slice(&vals[..n]));
}

fn set_f32_arr(elem: &mut XmlElement, name: &str, vals: &[f32], def: &[f32], trim: bool) {
    if vals.iter().any(|v| v.is_nan()) {
        return;
    }
    if vals == def {
        return;
    }
    let mut n = vals.len();
    if trim {
        while n > 1 && vals[n - 1] == def[n - 1] {
            n -= 1;
        }
    }
    elem.set_attr(name, fmt_f32_slice(&vals[..n]));
}

fn set_i32_arr(elem: &mut XmlElement, name: &str, vals: &[i32], def: &[i32]) {
    if vals != def {
        elem.set_attr(name, fmt_i32_slice(vals));
    }
}

fn set_enum<T: PartialEq + 'static>(
    elem: &mut XmlElement,
    name: &str,
    map: &'static [(&'static str, T)],
    val: &T,
    def: &T,
) {
    if val != def
        && let Some(kw) = find_static_value(map, val)
    {
        elem.set_attr(name, kw);
    }
}

fn set_vec_f64(elem: &mut XmlElement, name: &str, vals: &[f64], def: &[f64]) {
    if vals.is_empty() || vals == def {
        return;
    }
    elem.set_attr(name, fmt_f64_slice(vals));
}

fn write_pose_orientation(
    elem: &mut XmlElement,
    quat: &[f64; 4],
    alt: &Orientation,
    def_quat: &[f64; 4],
    def_alt: &Orientation,
) {
    if alt.kind != OrientationType::Quat {
        if alt != def_alt {
            match alt.kind {
                OrientationType::AxisAngle => {
                    elem.set_attr("axisangle", fmt_f64_slice(&alt.axisangle));
                }
                OrientationType::XyAxes => {
                    elem.set_attr("xyaxes", fmt_f64_slice(&alt.xyaxes));
                }
                OrientationType::ZAxis => {
                    elem.set_attr("zaxis", fmt_f64_slice(&alt.zaxis));
                }
                OrientationType::Euler => {
                    elem.set_attr("euler", fmt_f64_slice(&alt.euler));
                }
                OrientationType::Quat => {}
            }
        }
    } else if quat != def_quat || def_alt.kind != OrientationType::Quat {
        elem.set_attr("quat", fmt_f64_slice(quat));
    }
}

fn write_plugin(parent: &mut XmlElement, plugin: &PluginSpec) {
    if !plugin.active {
        return;
    }
    let mut pel = XmlElement::new("plugin");
    set_str(&mut pel, "plugin", &plugin.plugin_name);
    set_str(&mut pel, "instance", &plugin.name);
    if plugin.name.is_empty() {
        for (k, v) in &plugin.config {
            let mut c = XmlElement::new("config");
            c.set_attr("key", k);
            c.set_attr("value", v);
            pel.push_child(c);
        }
    }
    parent.push_child(pel);
}

// ------------------------------------ Global Sections --------------------------------------------

fn write_compiler(root: &mut XmlElement, spec: &MjSpec) {
    let c = &spec.compiler;
    let d = crate::spec::CompilerSpec::default();
    let mut elem = XmlElement::new("compiler");

    set_bool(&mut elem, "autolimits", c.autolimits, d.autolimits);
    set_f64(&mut elem, "boundmass", c.boundmass, d.boundmass);
    set_f64(&mut elem, "boundinertia", c.boundinertia, d.boundinertia);
    set_f64(&mut elem, "settotalmass", c.settotalmass, d.settotalmass);
    set_bool(
        &mut elem,
        "balanceinertia",
        c.balanceinertia,
        d.balanceinertia,
    );
    set_bool(&mut elem, "strippath", spec.strippath, false);
    if c.degree != d.degree {
        elem.set_attr("angle", if c.degree { "degree" } else { "radian" });
    }
    set_bool(&mut elem, "fitaabb", c.fitaabb, d.fitaabb);
    if c.eulerseq != d.eulerseq {
        elem.set_attr("eulerseq", String::from_utf8_lossy(&c.eulerseq).as_ref());
    }
    set_str(&mut elem, "meshdir", &c.meshdir);
    set_str(&mut elem, "texturedir", &c.texturedir);
    set_bool(&mut elem, "discardvisual", c.discardvisual, d.discardvisual);
    set_bool(&mut elem, "usethread", c.usethread, d.usethread);
    set_bool(&mut elem, "fusestatic", c.fusestatic, d.fusestatic);
    set_enum(
        &mut elem,
        "inertiafromgeom",
        INERTIAFROMGEOM_MAP,
        &c.inertiafromgeom,
        &d.inertiafromgeom,
    );
    set_i32_arr(
        &mut elem,
        "inertiagrouprange",
        &c.inertiagrouprange,
        &d.inertiagrouprange,
    );
    set_bool(&mut elem, "saveinertial", c.saveinertial, d.saveinertial);
    set_bool(&mut elem, "savecompiled", c.savecompiled, d.savecompiled);
    set_bool(&mut elem, "savecanonical", c.savecanonical, d.savecanonical);
    set_bool(&mut elem, "alignfree", c.alignfree, d.alignfree);
    set_enum(
        &mut elem,
        "conflict",
        CONFLICT_MAP,
        &c.conflict,
        &d.conflict,
    );
    set_enum(
        &mut elem,
        "passthrough",
        PASSTHROUGH_MAP,
        &c.passthrough,
        &d.passthrough,
    );

    let lr = &c.lr_opt;
    let lrd = MjLROpt::default();
    let mut lrel = XmlElement::new("lengthrange");
    if lr.mode != lrd.mode
        && let Ok(m) = LrMode::try_from(lr.mode)
    {
        set_enum(&mut lrel, "mode", LRMODE_MAP, &m, &LrMode::Muscle);
    }
    set_bool(
        &mut lrel,
        "useexisting",
        lr.useexisting != 0,
        lrd.useexisting != 0,
    );
    set_bool(&mut lrel, "uselimit", lr.uselimit != 0, lrd.uselimit != 0);
    set_real(&mut lrel, "accel", lr.accel, lrd.accel);
    set_real(&mut lrel, "maxforce", lr.maxforce, lrd.maxforce);
    set_real(&mut lrel, "timeconst", lr.timeconst, lrd.timeconst);
    set_real(&mut lrel, "timestep", lr.timestep, lrd.timestep);
    set_real(&mut lrel, "inttotal", lr.inttotal, lrd.inttotal);
    set_real(&mut lrel, "interval", lr.interval, lrd.interval);
    set_real(&mut lrel, "tolrange", lr.tolrange, lrd.tolrange);
    if !lrel.is_empty_element() {
        elem.push_child(lrel);
    }

    if !elem.is_empty_element() {
        root.push_child(elem);
    }
}

fn write_option(root: &mut XmlElement, spec: &MjSpec) {
    let o = &spec.option;
    let d = MjOption::default();
    let mut elem = XmlElement::new("option");

    set_real(&mut elem, "timestep", o.timestep, d.timestep);
    set_real(&mut elem, "impratio", o.impratio, d.impratio);
    set_real(&mut elem, "tolerance", o.tolerance, d.tolerance);
    set_real(&mut elem, "ls_tolerance", o.ls_tolerance, d.ls_tolerance);
    set_real(
        &mut elem,
        "noslip_tolerance",
        o.noslip_tolerance,
        d.noslip_tolerance,
    );
    set_real(&mut elem, "ccd_tolerance", o.ccd_tolerance, d.ccd_tolerance);
    set_real(
        &mut elem,
        "sleep_tolerance",
        o.sleep_tolerance,
        d.sleep_tolerance,
    );
    set_real_arr(&mut elem, "gravity", &o.gravity, &d.gravity, false);
    set_real_arr(&mut elem, "wind", &o.wind, &d.wind, false);
    set_real_arr(&mut elem, "magnetic", &o.magnetic, &d.magnetic, false);
    set_real(&mut elem, "density", o.density, d.density);
    set_real(&mut elem, "viscosity", o.viscosity, d.viscosity);
    set_real(&mut elem, "o_margin", o.o_margin, d.o_margin);
    set_real_arr(&mut elem, "o_solref", &o.o_solref, &d.o_solref, true);
    set_real_arr(&mut elem, "o_solimp", &o.o_solimp, &d.o_solimp, true);
    set_real_arr(&mut elem, "o_friction", &o.o_friction, &d.o_friction, true);
    if let Ok(v) = Integrator::try_from(o.integrator) {
        set_enum(
            &mut elem,
            "integrator",
            INTEGRATOR_MAP,
            &v,
            &Integrator::Euler,
        );
    }
    if let Ok(v) = ConeType::try_from(o.cone) {
        set_enum(&mut elem, "cone", CONE_MAP, &v, &ConeType::Pyramidal);
    }
    if let Ok(v) = JacobianType::try_from(o.jacobian) {
        set_enum(&mut elem, "jacobian", JACOBIAN_MAP, &v, &JacobianType::Auto);
    }
    if let Ok(v) = SolverType::try_from(o.solver) {
        set_enum(&mut elem, "solver", SOLVER_MAP, &v, &SolverType::Newton);
    }
    set_i32(&mut elem, "iterations", o.iterations, d.iterations);
    set_i32(&mut elem, "ls_iterations", o.ls_iterations, d.ls_iterations);
    set_i32(
        &mut elem,
        "noslip_iterations",
        o.noslip_iterations,
        d.noslip_iterations,
    );
    set_i32(
        &mut elem,
        "ccd_iterations",
        o.ccd_iterations,
        d.ccd_iterations,
    );
    set_i32(
        &mut elem,
        "sdf_iterations",
        o.sdf_iterations,
        d.sdf_iterations,
    );
    set_i32(
        &mut elem,
        "sdf_initpoints",
        o.sdf_initpoints,
        d.sdf_initpoints,
    );
    if let Ok(v) = FricMix::try_from(o.fricmix) {
        set_enum(&mut elem, "fricmix", FRICMIX_MAP, &v, &FricMix::Max);
    }
    if let Ok(v) = SolMix::try_from(o.solmix) {
        set_enum(&mut elem, "solmix", SOLMIX_MAP, &v, &SolMix::Average);
    }

    if o.disableactuator != 0 {
        let groups: Vec<i32> = (0..31)
            .filter(|&g| (o.disableactuator & (1 << g)) != 0)
            .collect();
        elem.set_attr("actuatorgroupdisable", fmt_i32_slice(&groups));
    }

    let mut flag = XmlElement::new("flag");
    for &(key, bit) in DISABLE_FLAGS {
        if (o.disableflags & bit) != 0 {
            flag.set_attr(key, "disable");
        }
    }
    for &(key, bit) in ENABLE_FLAGS {
        if (o.enableflags & bit) != 0 {
            flag.set_attr(key, "enable");
        }
    }
    if !flag.is_empty_element() {
        elem.push_child(flag);
    }

    if !elem.is_empty_element() {
        root.push_child(elem);
    }
}

fn write_size(root: &mut XmlElement, spec: &MjSpec) {
    let mut elem = XmlElement::new("size");
    if spec.memory >= 0 {
        elem.set_attr("memory", spec.memory.to_string());
    } else {
        if spec.njmax >= 0 {
            elem.set_attr("njmax", spec.njmax.to_string());
        }
        if spec.nstack >= 0 {
            elem.set_attr("nstack", spec.nstack.to_string());
        }
    }
    set_i32(&mut elem, "nconmax", spec.nconmax, -1);
    set_i32(&mut elem, "nuserdata", spec.nuserdata, 0);
    set_i32(&mut elem, "nkey", spec.nkey, 0);
    set_i32(&mut elem, "nuser_body", spec.nuser_body, -1);
    set_i32(&mut elem, "nuser_jnt", spec.nuser_jnt, -1);
    set_i32(&mut elem, "nuser_geom", spec.nuser_geom, -1);
    set_i32(&mut elem, "nuser_site", spec.nuser_site, -1);
    set_i32(&mut elem, "nuser_cam", spec.nuser_cam, -1);
    set_i32(&mut elem, "nuser_tendon", spec.nuser_tendon, -1);
    set_i32(&mut elem, "nuser_actuator", spec.nuser_actuator, -1);
    set_i32(&mut elem, "nuser_sensor", spec.nuser_sensor, -1);
    if !elem.is_empty_element() {
        root.push_child(elem);
    }
}

fn write_statistic(root: &mut XmlElement, spec: &MjSpec) {
    let s = &spec.stat;
    let mut elem = XmlElement::new("statistic");
    if is_defined(real_to_f64(s.meaninertia)) {
        elem.set_attr("meaninertia", fmt_f64(real_to_f64(s.meaninertia)));
    }
    if is_defined(real_to_f64(s.meanmass)) {
        elem.set_attr("meanmass", fmt_f64(real_to_f64(s.meanmass)));
    }
    if is_defined(real_to_f64(s.meansize)) {
        elem.set_attr("meansize", fmt_f64(real_to_f64(s.meansize)));
    }
    if is_defined(real_to_f64(s.extent)) {
        elem.set_attr("extent", fmt_f64(real_to_f64(s.extent)));
    }
    if is_defined(real_to_f64(s.center[0])) {
        elem.set_attr("center", fmt_real_slice(&s.center));
    }
    if !elem.is_empty_element() {
        root.push_child(elem);
    }
}

fn write_visual(root: &mut XmlElement, spec: &MjSpec) {
    let v = &spec.visual;
    let d = MjVisual::default();
    let mut vis = XmlElement::new("visual");

    let mut g = XmlElement::new("global");
    set_i32(&mut g, "cameraid", v.global.cameraid, d.global.cameraid);
    set_bool(
        &mut g,
        "orthographic",
        v.global.orthographic != 0,
        d.global.orthographic != 0,
    );
    set_f32(&mut g, "fovy", v.global.fovy, d.global.fovy);
    set_f32(&mut g, "ipd", v.global.ipd, d.global.ipd);
    set_f32(&mut g, "azimuth", v.global.azimuth, d.global.azimuth);
    set_f32(&mut g, "elevation", v.global.elevation, d.global.elevation);
    set_f32(&mut g, "linewidth", v.global.linewidth, d.global.linewidth);
    set_f32(&mut g, "glow", v.global.glow, d.global.glow);
    set_i32(&mut g, "offwidth", v.global.offwidth, d.global.offwidth);
    set_i32(&mut g, "offheight", v.global.offheight, d.global.offheight);
    set_f32(&mut g, "realtime", v.global.realtime, d.global.realtime);
    set_bool(
        &mut g,
        "ellipsoidinertia",
        v.global.ellipsoidinertia != 0,
        d.global.ellipsoidinertia != 0,
    );
    set_bool(
        &mut g,
        "bvactive",
        v.global.bvactive != 0,
        d.global.bvactive != 0,
    );
    if !g.is_empty_element() {
        vis.push_child(g);
    }

    let mut q = XmlElement::new("quality");
    set_i32(
        &mut q,
        "shadowsize",
        v.quality.shadowsize,
        d.quality.shadowsize,
    );
    set_i32(
        &mut q,
        "offsamples",
        v.quality.offsamples,
        d.quality.offsamples,
    );
    set_i32(
        &mut q,
        "numslices",
        v.quality.numslices,
        d.quality.numslices,
    );
    set_i32(
        &mut q,
        "numstacks",
        v.quality.numstacks,
        d.quality.numstacks,
    );
    set_i32(&mut q, "numquads", v.quality.numquads, d.quality.numquads);
    if !q.is_empty_element() {
        vis.push_child(q);
    }

    let mut h = XmlElement::new("headlight");
    set_f32_arr(
        &mut h,
        "ambient",
        &v.headlight.ambient,
        &d.headlight.ambient,
        false,
    );
    set_f32_arr(
        &mut h,
        "diffuse",
        &v.headlight.diffuse,
        &d.headlight.diffuse,
        false,
    );
    set_f32_arr(
        &mut h,
        "specular",
        &v.headlight.specular,
        &d.headlight.specular,
        false,
    );
    if v.headlight.active != d.headlight.active {
        let kw = match v.headlight.active {
            0 => "false",
            1 => "true",
            _ => "auto",
        };
        h.set_attr("active", kw);
    }
    if !h.is_empty_element() {
        vis.push_child(h);
    }

    let mut m = XmlElement::new("map");
    set_f32(&mut m, "stiffness", v.map.stiffness, d.map.stiffness);
    set_f32(
        &mut m,
        "stiffnessrot",
        v.map.stiffnessrot,
        d.map.stiffnessrot,
    );
    set_f32(&mut m, "force", v.map.force, d.map.force);
    set_f32(&mut m, "torque", v.map.torque, d.map.torque);
    set_f32(&mut m, "alpha", v.map.alpha, d.map.alpha);
    set_f32(&mut m, "fogstart", v.map.fogstart, d.map.fogstart);
    set_f32(&mut m, "fogend", v.map.fogend, d.map.fogend);
    set_f32(&mut m, "znear", v.map.znear, d.map.znear);
    set_f32(&mut m, "zfar", v.map.zfar, d.map.zfar);
    set_f32(&mut m, "haze", v.map.haze, d.map.haze);
    set_f32(&mut m, "shadowclip", v.map.shadowclip, d.map.shadowclip);
    set_f32(&mut m, "shadowscale", v.map.shadowscale, d.map.shadowscale);
    set_f32(
        &mut m,
        "actuatortendon",
        v.map.actuatortendon,
        d.map.actuatortendon,
    );
    if !m.is_empty_element() {
        vis.push_child(m);
    }

    let mut sc = XmlElement::new("scale");
    set_f32(
        &mut sc,
        "forcewidth",
        v.scale.forcewidth,
        d.scale.forcewidth,
    );
    set_f32(
        &mut sc,
        "contactwidth",
        v.scale.contactwidth,
        d.scale.contactwidth,
    );
    set_f32(
        &mut sc,
        "contactheight",
        v.scale.contactheight,
        d.scale.contactheight,
    );
    set_f32(&mut sc, "connect", v.scale.connect, d.scale.connect);
    set_f32(&mut sc, "com", v.scale.com, d.scale.com);
    set_f32(&mut sc, "camera", v.scale.camera, d.scale.camera);
    set_f32(&mut sc, "light", v.scale.light, d.scale.light);
    set_f32(
        &mut sc,
        "selectpoint",
        v.scale.selectpoint,
        d.scale.selectpoint,
    );
    set_f32(
        &mut sc,
        "jointlength",
        v.scale.jointlength,
        d.scale.jointlength,
    );
    set_f32(
        &mut sc,
        "jointwidth",
        v.scale.jointwidth,
        d.scale.jointwidth,
    );
    set_f32(
        &mut sc,
        "actuatorlength",
        v.scale.actuatorlength,
        d.scale.actuatorlength,
    );
    set_f32(
        &mut sc,
        "actuatorwidth",
        v.scale.actuatorwidth,
        d.scale.actuatorwidth,
    );
    set_f32(
        &mut sc,
        "framelength",
        v.scale.framelength,
        d.scale.framelength,
    );
    set_f32(
        &mut sc,
        "framewidth",
        v.scale.framewidth,
        d.scale.framewidth,
    );
    set_f32(
        &mut sc,
        "constraint",
        v.scale.constraint,
        d.scale.constraint,
    );
    set_f32(
        &mut sc,
        "slidercrank",
        v.scale.slidercrank,
        d.scale.slidercrank,
    );
    set_f32(&mut sc, "frustum", v.scale.frustum, d.scale.frustum);
    if !sc.is_empty_element() {
        vis.push_child(sc);
    }

    let mut rg = XmlElement::new("rgba");
    set_f32_arr(&mut rg, "fog", &v.rgba.fog, &d.rgba.fog, false);
    set_f32_arr(&mut rg, "haze", &v.rgba.haze, &d.rgba.haze, false);
    set_f32_arr(&mut rg, "force", &v.rgba.force, &d.rgba.force, false);
    set_f32_arr(&mut rg, "inertia", &v.rgba.inertia, &d.rgba.inertia, false);
    set_f32_arr(&mut rg, "joint", &v.rgba.joint, &d.rgba.joint, false);
    set_f32_arr(
        &mut rg,
        "actuator",
        &v.rgba.actuator,
        &d.rgba.actuator,
        false,
    );
    set_f32_arr(
        &mut rg,
        "actuatornegative",
        &v.rgba.actuatornegative,
        &d.rgba.actuatornegative,
        false,
    );
    set_f32_arr(
        &mut rg,
        "actuatorpositive",
        &v.rgba.actuatorpositive,
        &d.rgba.actuatorpositive,
        false,
    );
    set_f32_arr(&mut rg, "com", &v.rgba.com, &d.rgba.com, false);
    set_f32_arr(&mut rg, "camera", &v.rgba.camera, &d.rgba.camera, false);
    set_f32_arr(&mut rg, "light", &v.rgba.light, &d.rgba.light, false);
    set_f32_arr(
        &mut rg,
        "selectpoint",
        &v.rgba.selectpoint,
        &d.rgba.selectpoint,
        false,
    );
    set_f32_arr(&mut rg, "connect", &v.rgba.connect, &d.rgba.connect, false);
    set_f32_arr(
        &mut rg,
        "contactpoint",
        &v.rgba.contactpoint,
        &d.rgba.contactpoint,
        false,
    );
    set_f32_arr(
        &mut rg,
        "contactforce",
        &v.rgba.contactforce,
        &d.rgba.contactforce,
        false,
    );
    set_f32_arr(
        &mut rg,
        "contactfriction",
        &v.rgba.contactfriction,
        &d.rgba.contactfriction,
        false,
    );
    set_f32_arr(
        &mut rg,
        "contacttorque",
        &v.rgba.contacttorque,
        &d.rgba.contacttorque,
        false,
    );
    set_f32_arr(
        &mut rg,
        "contactgap",
        &v.rgba.contactgap,
        &d.rgba.contactgap,
        false,
    );
    set_f32_arr(
        &mut rg,
        "rangefinder",
        &v.rgba.rangefinder,
        &d.rgba.rangefinder,
        false,
    );
    set_f32_arr(
        &mut rg,
        "constraint",
        &v.rgba.constraint,
        &d.rgba.constraint,
        false,
    );
    set_f32_arr(
        &mut rg,
        "slidercrank",
        &v.rgba.slidercrank,
        &d.rgba.slidercrank,
        false,
    );
    set_f32_arr(
        &mut rg,
        "crankbroken",
        &v.rgba.crankbroken,
        &d.rgba.crankbroken,
        false,
    );
    set_f32_arr(&mut rg, "frustum", &v.rgba.frustum, &d.rgba.frustum, false);
    set_f32_arr(&mut rg, "bv", &v.rgba.bv, &d.rgba.bv, false);
    set_f32_arr(
        &mut rg,
        "bvactive",
        &v.rgba.bvactive,
        &d.rgba.bvactive,
        false,
    );
    if !rg.is_empty_element() {
        vis.push_child(rg);
    }

    if !vis.is_empty_element() {
        root.push_child(vis);
    }
}

// ------------------------------------ Defaults ---------------------------------------------------

fn write_defaults(root: &mut XmlElement, spec: &MjSpec) {
    let baseline = DefaultClass::root_main();
    let main_def = spec.defaults.main();
    let mut elem = build_default_node(spec, main_def, &baseline, true);
    if !elem.is_empty_element() {
        // Ensure top-level `<default>` doesn't carry a redundant class="main" attribute.
        elem.attrs.retain(|(k, _)| k != "class");
        root.push_child(elem);
    }
}

fn build_default_node(
    spec: &MjSpec,
    def: &DefaultClass,
    parent_def: &DefaultClass,
    is_root: bool,
) -> XmlElement {
    let mut elem = XmlElement::new("default");
    if !is_root {
        elem.set_attr("class", &def.name);
    }

    let m = build_mesh_elem(&def.mesh, &parent_def.mesh, true);
    if !m.is_empty_element() {
        elem.push_child(m);
    }
    let t = build_texture_elem(&def.texture, &parent_def.texture, true);
    if !t.is_empty_element() {
        elem.push_child(t);
    }
    let mat = build_material_elem(&def.material, &parent_def.material, true);
    if !mat.is_empty_element() {
        elem.push_child(mat);
    }
    let j = build_joint_elem(&def.joint, &parent_def.joint, true);
    if !j.is_empty_element() {
        elem.push_child(j);
    }
    let g = build_geom_elem(&def.geom, &parent_def.geom, true);
    if !g.is_empty_element() {
        elem.push_child(g);
    }
    let s = build_site_elem(&def.site, &parent_def.site, true);
    if !s.is_empty_element() {
        elem.push_child(s);
    }
    let c = build_camera_elem(&def.camera, &parent_def.camera, true);
    if !c.is_empty_element() {
        elem.push_child(c);
    }
    let l = build_light_elem(&def.light, &parent_def.light, true);
    if !l.is_empty_element() {
        elem.push_child(l);
    }
    let p = build_pair_elem(&def.pair, &parent_def.pair, true);
    if !p.is_empty_element() {
        elem.push_child(p);
    }
    let eq = build_default_equality_elem(&def.equality, &parent_def.equality);
    if !eq.is_empty_element() {
        elem.push_child(eq);
    }
    let td = build_tendon_elem("tendon", &def.tendon, &parent_def.tendon, true);
    if !td.is_empty_element() {
        elem.push_child(td);
    }
    let act = build_actuator_elem(&def.actuator, &parent_def.actuator, true);
    if !act.is_empty_element() {
        elem.push_child(act);
    }

    // Nested child classes whose parent is `def.name`.
    for child in spec.defaults.classes() {
        if child.parent.as_deref() == Some(def.name.as_str()) {
            let child_el = build_default_node(spec, child, def, false);
            elem.push_child(child_el);
        }
    }

    elem
}

// ------------------------------------ Extension & Custom -----------------------------------------

fn write_extension(root: &mut XmlElement, spec: &MjSpec) {
    let explicit: Vec<&PluginSpec> = spec
        .plugins
        .iter()
        .filter(|p| !p.name.is_empty() && !p.plugin_name.is_empty())
        .collect();
    if explicit.is_empty() {
        return;
    }
    let mut ext = XmlElement::new("extension");
    let mut grouped: Vec<(&str, Vec<&PluginSpec>)> = Vec::new();
    for p in explicit {
        if let Some((_, list)) = grouped.iter_mut().find(|(pn, _)| *pn == p.plugin_name) {
            list.push(p);
        } else {
            grouped.push((p.plugin_name.as_str(), vec![p]));
        }
    }
    for (pname, instances) in grouped {
        let mut pel = XmlElement::new("plugin");
        pel.set_attr("plugin", pname);
        for inst in instances {
            let mut iel = XmlElement::new("instance");
            iel.set_attr("name", &inst.name);
            for (k, v) in &inst.config {
                let mut cfg = XmlElement::new("config");
                cfg.set_attr("key", k);
                cfg.set_attr("value", v);
                iel.push_child(cfg);
            }
            pel.push_child(iel);
        }
        ext.push_child(pel);
    }
    root.push_child(ext);
}

fn write_custom(root: &mut XmlElement, spec: &MjSpec) {
    if spec.numerics.is_empty() && spec.texts.is_empty() && spec.tuples.is_empty() {
        return;
    }
    let mut custom = XmlElement::new("custom");
    for n in &spec.numerics {
        let mut el = XmlElement::new("numeric");
        el.set_attr("name", &n.name);
        if n.size > 0 && n.size as usize != n.data.len() {
            el.set_attr("size", n.size.to_string());
        }
        if !n.data.is_empty() {
            el.set_attr("data", fmt_f64_slice(&n.data));
        } else if n.size > 0 {
            el.set_attr("size", n.size.to_string());
        }
        custom.push_child(el);
    }
    for t in &spec.texts {
        let mut el = XmlElement::new("text");
        el.set_attr("name", &t.name);
        if t.data.contains('\n') || t.data.contains('<') || t.data.contains('"') {
            el.push_cdata(&t.data);
        } else {
            el.set_attr("data", &t.data);
        }
        custom.push_child(el);
    }
    for tup in &spec.tuples {
        let mut el = XmlElement::new("tuple");
        el.set_attr("name", &tup.name);
        let n = tup.objtype.len().min(tup.objname.len());
        for i in 0..n {
            let mut sub = XmlElement::new("element");
            sub.set_attr("objtype", objtype_to_str(tup.objtype[i]));
            sub.set_attr("objname", &tup.objname[i]);
            if let Some(&prm) = tup.objprm.get(i)
                && prm != 0.0
            {
                sub.set_attr("prm", fmt_f64(prm));
            }
            el.push_child(sub);
        }
        custom.push_child(el);
    }
    root.push_child(custom);
}

// ------------------------------------ Assets -----------------------------------------------------

fn build_mesh_elem(m: &MeshSpec, def: &MeshSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new("mesh");
    if !is_default {
        set_str(&mut el, "name", &m.name);
        if !m.classname.is_empty() && m.classname != "main" {
            el.set_attr("class", &m.classname);
        }
        set_str(&mut el, "content_type", &m.content_type);
        set_str(&mut el, "file", &m.file);
        if let Some((builtin, ref params)) = m.builtin {
            if let Some(kw) = find_static_value(MESHBUILTIN_MAP, &Some(builtin)) {
                el.set_attr("builtin", kw);
            }
            el.set_attr("params", fmt_f64_slice(params));
        }
        if !m.uservert.is_empty() {
            el.set_attr("vertex", fmt_f32_slice(&m.uservert));
        }
        if !m.usernormal.is_empty() {
            el.set_attr("normal", fmt_f32_slice(&m.usernormal));
        }
        if !m.usertexcoord.is_empty() {
            el.set_attr("texcoord", fmt_f32_slice(&m.usertexcoord));
        }
        if !m.userface.is_empty() {
            el.set_attr("face", fmt_i32_slice(&m.userface));
        }
        if !m.userfacetexcoord.is_empty() {
            el.set_attr("facetexcoord", fmt_i32_slice(&m.userfacetexcoord));
        }
        set_f64_arr(&mut el, "refpos", &m.refpos, &[0.0; 3], false);
        set_f64_arr(&mut el, "refquat", &m.refquat, &[1.0, 0.0, 0.0, 0.0], false);
        set_bool(&mut el, "smoothnormal", m.smoothnormal, false);
        set_str(&mut el, "material", &m.material);
        write_plugin(&mut el, &m.plugin);
    }
    set_f64_arr(&mut el, "scale", &m.scale, &def.scale, false);
    set_i32(&mut el, "maxhullvert", m.maxhullvert, def.maxhullvert);
    set_enum(
        &mut el,
        "inertia",
        MESHINERTIA_MAP,
        &m.inertia,
        &def.inertia,
    );
    el
}

fn build_texture_elem(t: &TextureSpec, def: &TextureSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new("texture");
    if !is_default {
        set_str(&mut el, "name", &t.name);
        if !t.classname.is_empty() && t.classname != "main" {
            el.set_attr("class", &t.classname);
        }
        set_str(&mut el, "content_type", &t.content_type);
        set_str(&mut el, "file", &t.file);
        for (i, f) in t.cubefiles.iter().enumerate().take(6) {
            set_str(&mut el, CUBE_FILE_ATTRS[i], f);
        }
    }
    set_enum(&mut el, "type", TEXTURE_MAP, &t.kind, &def.kind);
    set_enum(
        &mut el,
        "colorspace",
        COLORSPACE_MAP,
        &t.colorspace,
        &def.colorspace,
    );
    set_i32_arr(&mut el, "gridsize", &t.gridsize, &def.gridsize);
    if t.gridlayout != def.gridlayout {
        let len = (t.gridsize[0] * t.gridsize[1]).clamp(0, 12) as usize;
        if len > 0 {
            let s = String::from_utf8_lossy(&t.gridlayout[..len]);
            el.set_attr("gridlayout", s.as_ref());
        }
    }
    set_enum(&mut el, "builtin", BUILTIN_MAP, &t.builtin, &def.builtin);
    set_f64_arr(&mut el, "rgb1", &t.rgb1, &def.rgb1, false);
    set_f64_arr(&mut el, "rgb2", &t.rgb2, &def.rgb2, false);
    set_enum(&mut el, "mark", MARK_MAP, &t.mark, &def.mark);
    set_f64_arr(&mut el, "markrgb", &t.markrgb, &def.markrgb, false);
    set_f64(&mut el, "random", t.random, def.random);
    set_i32(&mut el, "width", t.width, def.width);
    set_i32(&mut el, "height", t.height, def.height);
    set_bool(&mut el, "hflip", t.hflip, def.hflip);
    set_bool(&mut el, "vflip", t.vflip, def.vflip);
    set_i32(&mut el, "nchannel", t.nchannel, def.nchannel);
    set_enum(&mut el, "embed", EMBED_MAP, &t.embed, &def.embed);
    el
}

fn build_material_elem(m: &MaterialSpec, def: &MaterialSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new("material");
    if !is_default {
        set_str(&mut el, "name", &m.name);
        if !m.classname.is_empty() && m.classname != "main" {
            el.set_attr("class", &m.classname);
        }
    }
    let non_rgb_layers = m
        .textures
        .iter()
        .enumerate()
        .any(|(i, s)| i != TextureRole::Rgb as usize && !s.is_empty());
    if non_rgb_layers {
        for &(role_kw, role) in TEXROLE_MAP {
            let idx = role as usize;
            if !m.textures[idx].is_empty() && m.textures[idx] != def.textures[idx] {
                let mut lay = XmlElement::new("layer");
                lay.set_attr("role", role_kw);
                lay.set_attr("texture", &m.textures[idx]);
                el.push_child(lay);
            }
        }
    } else {
        set_str_if_diff(
            &mut el,
            "texture",
            &m.textures[TextureRole::Rgb as usize],
            &def.textures[TextureRole::Rgb as usize],
        );
    }
    set_f32_arr(&mut el, "texrepeat", &m.texrepeat, &def.texrepeat, false);
    set_bool(&mut el, "texuniform", m.texuniform, def.texuniform);
    set_f32(&mut el, "emission", m.emission, def.emission);
    set_f32(&mut el, "specular", m.specular, def.specular);
    set_f32(&mut el, "shininess", m.shininess, def.shininess);
    set_f32(&mut el, "reflectance", m.reflectance, def.reflectance);
    set_f32(&mut el, "metallic", m.metallic, def.metallic);
    set_f32(&mut el, "roughness", m.roughness, def.roughness);
    set_f32_arr(&mut el, "rgba", &m.rgba, &def.rgba, false);
    el
}

fn build_hfield_elem(hf: &HFieldSpec) -> XmlElement {
    let mut el = XmlElement::new("hfield");
    set_str(&mut el, "name", &hf.name);
    set_str(&mut el, "content_type", &hf.content_type);
    set_str(&mut el, "file", &hf.file);
    set_i32(&mut el, "nrow", hf.nrow, 0);
    set_i32(&mut el, "ncol", hf.ncol, 0);
    el.set_attr("size", fmt_f64_slice(&hf.size));
    if hf.file.is_empty() && !hf.userdata.is_empty() && hf.nrow > 0 && hf.ncol > 0 {
        let nrow = hf.nrow as usize;
        let ncol = hf.ncol as usize;
        if hf.userdata.len() == nrow * ncol {
            // Unflip rows back to top-to-bottom XML order.
            let mut unflipped = vec![0.0_f32; nrow * ncol];
            for i in 0..nrow {
                let flip = nrow - 1 - i;
                unflipped[flip * ncol..(flip + 1) * ncol]
                    .copy_from_slice(&hf.userdata[i * ncol..(i + 1) * ncol]);
            }
            el.set_attr("elevation", fmt_f32_slice(&unflipped));
        }
    }
    el
}

fn build_skin_elem(sk: &SkinSpec) -> XmlElement {
    let d = SkinSpec::default();
    let mut el = XmlElement::new("skin");
    set_str(&mut el, "name", &sk.name);
    set_str(&mut el, "file", &sk.file);
    set_str(&mut el, "material", &sk.material);
    set_f32_arr(&mut el, "rgba", &sk.rgba, &d.rgba, false);
    set_f32(&mut el, "inflate", sk.inflate, d.inflate);
    set_i32(&mut el, "group", sk.group, d.group);
    if !sk.vert.is_empty() {
        el.set_attr("vertex", fmt_f32_slice(&sk.vert));
    }
    if !sk.texcoord.is_empty() {
        el.set_attr("texcoord", fmt_f32_slice(&sk.texcoord));
    }
    if !sk.face.is_empty() {
        el.set_attr("face", fmt_i32_slice(&sk.face));
    }
    for i in 0..sk.bodyname.len() {
        let mut b = XmlElement::new("bone");
        b.set_attr("body", &sk.bodyname[i]);
        if 3 * i + 3 <= sk.bindpos.len() {
            b.set_attr("bindpos", fmt_f32_slice(&sk.bindpos[3 * i..3 * i + 3]));
        }
        if 4 * i + 4 <= sk.bindquat.len() {
            b.set_attr("bindquat", fmt_f32_slice(&sk.bindquat[4 * i..4 * i + 4]));
        }
        if let Some(vid) = sk.vertid.get(i) {
            b.set_attr("vertid", fmt_i32_slice(vid));
        }
        if let Some(vw) = sk.vertweight.get(i) {
            b.set_attr("vertweight", fmt_f32_slice(vw));
        }
        el.push_child(b);
    }
    el
}

fn write_asset(root: &mut XmlElement, spec: &MjSpec) {
    if spec.textures.is_empty()
        && spec.materials.is_empty()
        && spec.meshes.is_empty()
        && spec.hfields.is_empty()
    {
        return;
    }
    let mut asset = XmlElement::new("asset");
    for t in &spec.textures {
        let def = &spec.defaults.resolve_or_main(&t.classname).texture;
        asset.push_child(build_texture_elem(t, def, false));
    }
    for m in &spec.materials {
        let def = &spec.defaults.resolve_or_main(&m.classname).material;
        asset.push_child(build_material_elem(m, def, false));
    }
    for m in &spec.meshes {
        let def = &spec.defaults.resolve_or_main(&m.classname).mesh;
        asset.push_child(build_mesh_elem(m, def, false));
    }
    for hf in &spec.hfields {
        asset.push_child(build_hfield_elem(hf));
    }
    root.push_child(asset);
}

// ------------------------------------ Worldbody & Tree Elements ----------------------------------

fn build_joint_elem(j: &JointSpec, def: &JointSpec, is_default: bool) -> XmlElement {
    if !is_default
        && j.kind == JointType::Free
        && j.classname.is_empty()
        && j.stiffness == def.stiffness
        && j.damping == def.damping
        && j.armature == def.armature
        && j.frictionloss == def.frictionloss
        && j.userdata.is_empty()
    {
        let mut el = XmlElement::new("freejoint");
        set_str(&mut el, "name", &j.name);
        set_i32(&mut el, "group", j.group, 0);
        set_enum(&mut el, "align", ALIGNFREE_MAP, &j.align, &AlignFree::Auto);
        return el;
    }

    let mut el = XmlElement::new("joint");
    if !is_default {
        set_str(&mut el, "name", &j.name);
        if !j.classname.is_empty() && j.classname != "main" {
            el.set_attr("class", &j.classname);
        }
    }
    set_enum(&mut el, "type", JOINTTYPE_MAP, &j.kind, &def.kind);
    set_i32(&mut el, "group", j.group, def.group);
    set_f64_arr(&mut el, "pos", &j.pos, &def.pos, false);
    set_f64_arr(&mut el, "axis", &j.axis, &def.axis, false);
    set_f64_arr(
        &mut el,
        "springdamper",
        &j.springdamper,
        &def.springdamper,
        false,
    );
    set_enum(&mut el, "limited", LIMITED_MAP, &j.limited, &def.limited);
    set_enum(
        &mut el,
        "actuatorfrclimited",
        LIMITED_MAP,
        &j.actfrclimited,
        &def.actfrclimited,
    );
    set_real_arr(
        &mut el,
        "solreflimit",
        &j.solref_limit,
        &def.solref_limit,
        true,
    );
    set_real_arr(
        &mut el,
        "solimplimit",
        &j.solimp_limit,
        &def.solimp_limit,
        true,
    );
    set_real_arr(
        &mut el,
        "solreffriction",
        &j.solref_friction,
        &def.solref_friction,
        true,
    );
    set_real_arr(
        &mut el,
        "solimpfriction",
        &j.solimp_friction,
        &def.solimp_friction,
        true,
    );
    set_f64_arr(&mut el, "stiffness", &j.stiffness, &def.stiffness, true);
    set_f64_arr(&mut el, "range", &j.range, &def.range, false);
    set_f64_arr(
        &mut el,
        "actuatorfrcrange",
        &j.actfrcrange,
        &def.actfrcrange,
        false,
    );
    set_bool(&mut el, "actuatorgravcomp", j.actgravcomp, def.actgravcomp);
    set_f64(&mut el, "margin", j.margin, def.margin);
    set_f64(&mut el, "ref", j.ref_val, def.ref_val);
    set_f64(&mut el, "springref", j.springref, def.springref);
    set_f64(&mut el, "springyield", j.springyield, def.springyield);
    set_f64(&mut el, "armature", j.armature, def.armature);
    set_f64_arr(&mut el, "damping", &j.damping, &def.damping, true);
    set_f64(&mut el, "frictionloss", j.frictionloss, def.frictionloss);
    set_vec_f64(&mut el, "user", &j.userdata, &def.userdata);
    el
}

fn build_geom_elem(g: &GeomSpec, def: &GeomSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new("geom");
    if !is_default {
        set_str(&mut el, "name", &g.name);
        if !g.classname.is_empty() && g.classname != "main" {
            el.set_attr("class", &g.classname);
        }
    }
    set_enum(&mut el, "type", GEOMTYPE_MAP, &g.kind, &def.kind);
    set_i32(&mut el, "contype", g.contype, def.contype);
    set_i32(&mut el, "conaffinity", g.conaffinity, def.conaffinity);
    set_i32(&mut el, "condim", g.condim, def.condim);
    set_i32(&mut el, "group", g.group, def.group);
    set_i32(&mut el, "priority", g.priority, def.priority);
    set_f64_arr(&mut el, "size", &g.size, &def.size, true);
    set_str_if_diff(&mut el, "material", &g.material, &def.material);
    set_f64_arr(&mut el, "friction", &g.friction, &def.friction, true);
    if is_defined(g.mass) && (!is_defined(def.mass) || g.mass != def.mass) {
        el.set_attr("mass", fmt_f64(g.mass));
    }
    set_f64(&mut el, "density", g.density, def.density);
    if g.typeinertia != def.typeinertia {
        el.set_attr(
            "shellinertia",
            if g.typeinertia == GeomInertia::Shell {
                "true"
            } else {
                "false"
            },
        );
    }
    set_real_arr(&mut el, "solref", &g.solref, &def.solref, true);
    set_real_arr(&mut el, "solimp", &g.solimp, &def.solimp, true);
    set_f64(&mut el, "margin", g.margin, def.margin);
    set_f64(&mut el, "gap", g.gap, def.gap);
    set_f64_arr(&mut el, "surfacevel", &g.surfacevel, &def.surfacevel, true);
    set_f64(&mut el, "adhesion", g.adhesion, def.adhesion);
    if is_defined(g.fromto[0]) {
        if !is_defined(def.fromto[0]) || g.fromto != def.fromto {
            el.set_attr("fromto", fmt_f64_slice(&g.fromto));
        }
    } else {
        set_f64_arr(&mut el, "pos", &g.pos, &def.pos, false);
        write_pose_orientation(&mut el, &g.quat, &g.alt, &def.quat, &def.alt);
    }
    set_str_if_diff(&mut el, "hfield", &g.hfieldname, &def.hfieldname);
    set_str_if_diff(&mut el, "mesh", &g.meshname, &def.meshname);
    set_f64(&mut el, "fitscale", g.fitscale, def.fitscale);
    set_f32_arr(&mut el, "rgba", &g.rgba, &def.rgba, false);
    set_bool(&mut el, "castshadow", g.castshadow, def.castshadow);
    let ellip = g.fluid_ellipsoid > 0.0 as Real;
    let def_ellip = def.fluid_ellipsoid > 0.0 as Real;
    if ellip != def_ellip {
        el.set_attr("fluidshape", if ellip { "ellipsoid" } else { "none" });
    }
    set_real_arr(&mut el, "fluidcoef", &g.fluid_coefs, &def.fluid_coefs, true);
    set_vec_f64(&mut el, "user", &g.userdata, &def.userdata);
    if !is_default {
        write_plugin(&mut el, &g.plugin);
    }
    el
}

fn build_site_elem(s: &SiteSpec, def: &SiteSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new("site");
    if !is_default {
        set_str(&mut el, "name", &s.name);
        if !s.classname.is_empty() && s.classname != "main" {
            el.set_attr("class", &s.classname);
        }
    }
    set_enum(&mut el, "type", GEOMTYPE_MAP, &s.kind, &def.kind);
    set_i32(&mut el, "group", s.group, def.group);
    set_str_if_diff(&mut el, "material", &s.material, &def.material);
    set_str_if_diff(&mut el, "mesh", &s.meshname, &def.meshname);
    set_f64_arr(&mut el, "size", &s.size, &def.size, true);
    if is_defined(s.fromto[0]) {
        if !is_defined(def.fromto[0]) || s.fromto != def.fromto {
            el.set_attr("fromto", fmt_f64_slice(&s.fromto));
        }
    } else {
        set_f64_arr(&mut el, "pos", &s.pos, &def.pos, false);
        write_pose_orientation(&mut el, &s.quat, &s.alt, &def.quat, &def.alt);
    }
    set_f32_arr(&mut el, "rgba", &s.rgba, &def.rgba, false);
    set_vec_f64(&mut el, "user", &s.userdata, &def.userdata);
    el
}

fn build_camera_elem(c: &CameraSpec, def: &CameraSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new("camera");
    if !is_default {
        set_str(&mut el, "name", &c.name);
        if !c.classname.is_empty() && c.classname != "main" {
            el.set_attr("class", &c.classname);
        }
        set_str(&mut el, "target", &c.targetbody);
    }
    set_enum(&mut el, "projection", PROJECTION_MAP, &c.proj, &def.proj);
    let has_sensor = c.sensor_size[0] != 0.0 || c.sensor_size[1] != 0.0;
    if has_sensor {
        set_f32_arr(
            &mut el,
            "sensorsize",
            &c.sensor_size,
            &def.sensor_size,
            false,
        );
    } else {
        set_f64(&mut el, "fovy", c.fovy, def.fovy);
    }
    set_f64(&mut el, "ipd", c.ipd, def.ipd);
    set_i32_arr(&mut el, "resolution", &c.resolution, &def.resolution);
    if c.output != def.output && c.output != MJ_CAMOUT_RGB {
        let kws: Vec<&str> = CAMOUT_MAP
            .iter()
            .filter_map(|&(kw, bit)| ((c.output & bit) != 0).then_some(kw))
            .collect();
        if !kws.is_empty() {
            el.set_attr("output", kws.join(" "));
        }
    }
    set_f64_arr(&mut el, "pos", &c.pos, &def.pos, false);
    write_pose_orientation(&mut el, &c.quat, &c.alt, &def.quat, &def.alt);
    set_enum(&mut el, "mode", CAMLIGHT_MAP, &c.mode, &def.mode);
    set_f32_arr(&mut el, "focal", &c.focal_length, &def.focal_length, false);
    set_f32_arr(
        &mut el,
        "focalpixel",
        &c.focal_pixel,
        &def.focal_pixel,
        false,
    );
    set_f32_arr(
        &mut el,
        "principal",
        &c.principal_length,
        &def.principal_length,
        false,
    );
    set_f32_arr(
        &mut el,
        "principalpixel",
        &c.principal_pixel,
        &def.principal_pixel,
        false,
    );
    set_f32_arr(&mut el, "distortion", &c.distortion, &def.distortion, true);
    set_vec_f64(&mut el, "user", &c.userdata, &def.userdata);
    el
}

fn build_light_elem(l: &LightSpec, def: &LightSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new("light");
    if !is_default {
        set_str(&mut el, "name", &l.name);
        if !l.classname.is_empty() && l.classname != "main" {
            el.set_attr("class", &l.classname);
        }
        set_str(&mut el, "target", &l.targetbody);
        set_str(&mut el, "texture", &l.texture);
    }
    set_enum(&mut el, "type", LIGHTTYPE_MAP, &l.kind, &def.kind);
    set_bool(&mut el, "castshadow", l.castshadow, def.castshadow);
    set_bool(&mut el, "active", l.active, def.active);
    set_f64_arr(&mut el, "pos", &l.pos, &def.pos, false);
    set_f64_arr(&mut el, "dir", &l.dir, &def.dir, false);
    set_f32(&mut el, "bulbradius", l.bulbradius, def.bulbradius);
    set_f32(&mut el, "intensity", l.intensity, def.intensity);
    set_f32(&mut el, "range", l.range, def.range);
    set_f32_arr(
        &mut el,
        "attenuation",
        &l.attenuation,
        &def.attenuation,
        false,
    );
    set_f32(&mut el, "cutoff", l.cutoff, def.cutoff);
    set_f32(&mut el, "softness", l.softness, def.softness);
    set_f32(&mut el, "exponent", l.exponent, def.exponent);
    set_f32_arr(&mut el, "ambient", &l.ambient, &def.ambient, false);
    set_f32_arr(&mut el, "diffuse", &l.diffuse, &def.diffuse, false);
    set_f32_arr(&mut el, "specular", &l.specular, &def.specular, false);
    set_enum(&mut el, "mode", CAMLIGHT_MAP, &l.mode, &def.mode);
    el
}

fn build_inertial_elem(body: &BodySpec) -> XmlElement {
    let mut el = XmlElement::new("inertial");
    el.set_attr("pos", fmt_f64_slice(&body.ipos));
    el.set_attr("mass", fmt_f64(body.mass));
    if is_defined(body.fullinertia[0]) {
        el.set_attr("fullinertia", fmt_f64_slice(&body.fullinertia));
    } else {
        write_pose_orientation(
            &mut el,
            &body.iquat,
            &body.ialt,
            &[1.0, 0.0, 0.0, 0.0],
            &Orientation::default(),
        );
        if body.inertia != [0.0; 3] {
            el.set_attr("diaginertia", fmt_f64_slice(&body.inertia));
        }
    }
    el
}

fn write_worldbody(root: &mut XmlElement, spec: &MjSpec) {
    let mut wb = XmlElement::new("worldbody");
    populate_body_children(&mut wb, spec, &spec.world, None);
    root.push_child(wb);
}

fn populate_body_children(
    parent_el: &mut XmlElement,
    spec: &MjSpec,
    body: &BodySpec,
    active_frame: Option<usize>,
) {
    if body.explicitinertial && body.iframe == active_frame {
        parent_el.push_child(build_inertial_elem(body));
    }

    for j in &body.joints {
        if j.frame == active_frame {
            let def = &spec.defaults.resolve_or_main(&j.classname).joint;
            parent_el.push_child(build_joint_elem(j, def, false));
        }
    }
    for g in &body.geoms {
        if g.frame == active_frame {
            let def = &spec.defaults.resolve_or_main(&g.classname).geom;
            parent_el.push_child(build_geom_elem(g, def, false));
        }
    }
    for s in &body.sites {
        if s.frame == active_frame {
            let def = &spec.defaults.resolve_or_main(&s.classname).site;
            parent_el.push_child(build_site_elem(s, def, false));
        }
    }
    for c in &body.cameras {
        if c.frame == active_frame {
            let def = &spec.defaults.resolve_or_main(&c.classname).camera;
            parent_el.push_child(build_camera_elem(c, def, false));
        }
    }
    for l in &body.lights {
        if l.frame == active_frame {
            let def = &spec.defaults.resolve_or_main(&l.classname).light;
            parent_el.push_child(build_light_elem(l, def, false));
        }
    }
    if active_frame.is_none() {
        write_plugin(parent_el, &body.plugin);
    }

    // Nested frames directly inside `active_frame`.
    for (fidx, f) in body.frames.iter().enumerate() {
        if f.parent_frame == active_frame {
            let mut fel = XmlElement::new("frame");
            let fd = FrameSpec::default();
            set_str(&mut fel, "name", &f.name);
            if !f.childclass.is_empty() && f.childclass != "main" && f.childclass != body.classname
            {
                fel.set_attr("childclass", &f.childclass);
            }
            set_f64_arr(&mut fel, "pos", &f.pos, &fd.pos, false);
            write_pose_orientation(&mut fel, &f.quat, &f.alt, &fd.quat, &fd.alt);
            set_f64_arr(&mut fel, "scale", &f.scale, &fd.scale, false);
            set_enum(&mut fel, "scaling", SCALING_MAP, &f.scaling, &fd.scaling);
            set_f64(&mut fel, "massscale", f.massscale, fd.massscale);
            populate_body_children(&mut fel, spec, body, Some(fidx));
            parent_el.push_child(fel);
        }
    }

    // Child bodies directly inside `active_frame`.
    for child in &body.bodies {
        if child.frame == active_frame {
            let bd = BodySpec::default();
            let mut bel = XmlElement::new("body");
            set_str(&mut bel, "name", &child.name);
            if !child.childclass.is_empty() && child.childclass != "main" {
                bel.set_attr("childclass", &child.childclass);
            }
            set_f64_arr(&mut bel, "pos", &child.pos, &bd.pos, false);
            write_pose_orientation(&mut bel, &child.quat, &child.alt, &bd.quat, &bd.alt);
            set_bool(&mut bel, "mocap", child.mocap, bd.mocap);
            set_f64(&mut bel, "gravcomp", child.gravcomp, bd.gravcomp);
            set_enum(&mut bel, "sleep", BODYSLEEP_MAP, &child.sleep, &bd.sleep);
            if child.simple != bd.simple {
                bel.set_attr("simple", if child.simple == 0 { "false" } else { "auto" });
            }
            if child.fuse != bd.fuse {
                bel.set_attr("fuse", if child.fuse == 0 { "false" } else { "auto" });
            }
            set_vec_f64(&mut bel, "user", &child.userdata, &[]);
            populate_body_children(&mut bel, spec, child, None);
            parent_el.push_child(bel);
        }
    }
}

// ------------------------------------ Deformable, Contact, Equality, Tendon ----------------------

fn write_deformable(root: &mut XmlElement, spec: &MjSpec) -> Result<(), XmlError> {
    if spec.flexes.is_empty() && spec.skins.is_empty() {
        return Ok(());
    }
    let mut def_sec = XmlElement::new("deformable");
    let fd = FlexSpec::default();
    for f in &spec.flexes {
        if f.elastic3d != 0 {
            return Err(XmlError::new(
                "elastic3d != 0 cannot be serialized to MJCF 4.1.1 XML",
            ));
        }
        let mut el = XmlElement::new("flex");
        set_str(&mut el, "name", &f.name);
        set_i32(&mut el, "group", f.group, fd.group);
        set_i32(&mut el, "dim", f.dim, fd.dim);
        set_f64(&mut el, "radius", f.radius, fd.radius);
        if !f.material.is_empty() {
            el.set_attr("material", f.material.join(" "));
        }
        set_f32_arr(&mut el, "rgba", &f.rgba, &fd.rgba, false);
        set_bool(&mut el, "flatskin", f.flatskin, fd.flatskin);
        if !f.vertbody.is_empty() {
            el.set_attr("body", f.vertbody.join(" "));
        }
        if !f.vert.is_empty() {
            el.set_attr("vertex", fmt_f64_slice(&f.vert));
        }
        if !f.elem.is_empty() {
            el.set_attr("element", fmt_i32_slice(&f.elem));
        }
        if !f.texcoord.is_empty() {
            el.set_attr("texcoord", fmt_f32_slice(&f.texcoord));
        }
        if !f.elemtexcoord.is_empty() {
            el.set_attr("elemtexcoord", fmt_i32_slice(&f.elemtexcoord));
        }
        if !f.nodebody.is_empty() {
            el.set_attr("node", f.nodebody.join(" "));
        }
        if !f.node.is_empty() {
            el.set_attr("nodecoord", fmt_f64_slice(&f.node));
        }
        set_i32_arr(&mut el, "cellcount", &f.cellcount, &fd.cellcount);
        if f.order == 1 {
            el.set_attr("dof", "trilinear");
        } else if f.order == 2 {
            el.set_attr("dof", "quadratic");
        }

        let mut cont = XmlElement::new("contact");
        set_i32(&mut cont, "contype", f.contype, fd.contype);
        set_i32(&mut cont, "conaffinity", f.conaffinity, fd.conaffinity);
        set_i32(&mut cont, "condim", f.condim, fd.condim);
        set_i32(&mut cont, "priority", f.priority, fd.priority);
        set_f64_arr(&mut cont, "friction", &f.friction, &fd.friction, true);
        set_real_arr(&mut cont, "solref", &f.solref, &fd.solref, true);
        set_real_arr(&mut cont, "solimp", &f.solimp, &fd.solimp, true);
        set_f64(&mut cont, "margin", f.margin, fd.margin);
        set_f64(&mut cont, "gap", f.gap, fd.gap);
        set_enum(
            &mut cont,
            "selfcollide",
            FLEXSELF_MAP,
            &f.selfcollide,
            &fd.selfcollide,
        );
        set_i32(&mut cont, "activelayers", f.activelayers, fd.activelayers);
        set_bool(&mut cont, "passive", f.passive != 0, fd.passive != 0);
        set_f64(&mut cont, "adhesion", f.adhesion, fd.adhesion);
        set_enum(
            &mut cont,
            "adhesionside",
            ADHESIONSIDE_MAP,
            &f.adhesionside,
            &fd.adhesionside,
        );
        if !cont.is_empty_element() {
            el.push_child(cont);
        }

        let mut edge = XmlElement::new("edge");
        set_f64(&mut edge, "stiffness", f.edgestiffness, fd.edgestiffness);
        set_f64(&mut edge, "damping", f.edgedamping, fd.edgedamping);
        if !edge.is_empty_element() {
            el.push_child(edge);
        }

        let mut elas = XmlElement::new("elasticity");
        set_f64(&mut elas, "young", f.young, fd.young);
        set_f64(&mut elas, "poisson", f.poisson, fd.poisson);
        set_f64(&mut elas, "shear", f.shear, fd.shear);
        set_f64(&mut elas, "damping", f.damping, fd.damping);
        set_f64(&mut elas, "thickness", f.thickness, fd.thickness);
        if f.stressyield != [0.0, 0.0] {
            elas.set_attr("yield", fmt_f64_slice(&f.stressyield));
        }
        set_enum(
            &mut elas,
            "elastic2d",
            ELASTIC2D_MAP,
            &f.elastic2d,
            &fd.elastic2d,
        );
        set_enum(
            &mut elas,
            "section",
            FLEXSECTION_MAP,
            &f.section,
            &fd.section,
        );
        set_f64_arr(
            &mut elas,
            "sectionsize",
            &f.sectionsize,
            &fd.sectionsize,
            false,
        );
        if !elas.is_empty_element() {
            el.push_child(elas);
        }

        def_sec.push_child(el);
    }
    for sk in &spec.skins {
        def_sec.push_child(build_skin_elem(sk));
    }
    root.push_child(def_sec);
    Ok(())
}

fn build_pair_elem(p: &PairSpec, def: &PairSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new("pair");
    if !is_default {
        set_str(&mut el, "name", &p.name);
        if !p.classname.is_empty() && p.classname != "main" {
            el.set_attr("class", &p.classname);
        }
        set_str(&mut el, "geom1", &p.geomname1);
        set_str(&mut el, "geom2", &p.geomname2);
    }
    set_i32(&mut el, "condim", p.condim, def.condim);
    set_f64_arr(&mut el, "friction", &p.friction, &def.friction, true);
    set_real_arr(&mut el, "solref", &p.solref, &def.solref, true);
    set_real_arr(
        &mut el,
        "solreffriction",
        &p.solreffriction,
        &def.solreffriction,
        true,
    );
    set_real_arr(&mut el, "solimp", &p.solimp, &def.solimp, true);
    set_f64(&mut el, "gap", p.gap, def.gap);
    set_f64(&mut el, "margin", p.margin, def.margin);
    set_f64(&mut el, "adhesion", p.adhesion, def.adhesion);
    el
}

fn write_contact(root: &mut XmlElement, spec: &MjSpec) {
    if spec.pairs.is_empty() && spec.excludes.is_empty() {
        return;
    }
    let mut contact = XmlElement::new("contact");
    for p in &spec.pairs {
        let def = &spec.defaults.resolve_or_main(&p.classname).pair;
        contact.push_child(build_pair_elem(p, def, false));
    }
    for ex in &spec.excludes {
        let mut el = XmlElement::new("exclude");
        set_str(&mut el, "name", &ex.name);
        el.set_attr("body1", &ex.bodyname1);
        el.set_attr("body2", &ex.bodyname2);
        contact.push_child(el);
    }
    root.push_child(contact);
}

fn build_default_equality_elem(eq: &EqualitySpec, def: &EqualitySpec) -> XmlElement {
    let mut el = XmlElement::new("equality");
    set_bool(&mut el, "active", eq.active, def.active);
    set_real_arr(&mut el, "solref", &eq.solref, &def.solref, true);
    set_real_arr(&mut el, "solimp", &eq.solimp, &def.solimp, true);
    el
}

fn write_equality(root: &mut XmlElement, spec: &MjSpec) -> Result<(), XmlError> {
    if spec.equalities.is_empty() {
        return Ok(());
    }
    let mut sec = XmlElement::new("equality");
    for eq in &spec.equalities {
        let def = &spec.defaults.resolve_or_main(&eq.classname).equality;
        let tag = match eq.kind {
            EqualityType::Connect => "connect",
            EqualityType::Weld => "weld",
            EqualityType::Joint => "joint",
            EqualityType::Tendon => "tendon",
            EqualityType::Flex => "flex",
            EqualityType::FlexStrain => "flexstrain",
            #[cfg(feature = "extensions")]
            EqualityType::Distance => "distance",
            _ => {
                return Err(XmlError::new(format!(
                    "unsupported equality type {:?} in XML writer",
                    eq.kind
                )));
            }
        };
        let mut el = XmlElement::new(tag);
        set_str(&mut el, "name", &eq.name);
        if !eq.classname.is_empty() && eq.classname != "main" {
            el.set_attr("class", &eq.classname);
        }
        set_bool(&mut el, "active", eq.active, def.active);
        set_real_arr(&mut el, "solref", &eq.solref, &def.solref, true);
        set_real_arr(&mut el, "solimp", &eq.solimp, &def.solimp, true);

        match eq.kind {
            EqualityType::Connect => {
                if eq.objtype == ObjType::Site {
                    el.set_attr("site1", &eq.name1);
                    el.set_attr("site2", &eq.name2);
                } else {
                    el.set_attr("body1", &eq.name1);
                    set_str(&mut el, "body2", &eq.name2);
                    el.set_attr("anchor", fmt_f64_slice(&eq.data[..3]));
                }
            }
            EqualityType::Weld => {
                if eq.objtype == ObjType::Site {
                    el.set_attr("site1", &eq.name1);
                    el.set_attr("site2", &eq.name2);
                } else {
                    el.set_attr("body1", &eq.name1);
                    set_str(&mut el, "body2", &eq.name2);
                    if eq.data[..3] != [0.0, 0.0, 0.0] {
                        el.set_attr("anchor", fmt_f64_slice(&eq.data[..3]));
                    }
                    if eq.data[3..10] != [0.0; 7] {
                        el.set_attr("relpose", fmt_f64_slice(&eq.data[3..10]));
                    }
                }
                set_f64(&mut el, "torquescale", eq.data[10], 1.0);
            }
            EqualityType::Joint => {
                el.set_attr("joint1", &eq.name1);
                set_str(&mut el, "joint2", &eq.name2);
                #[cfg(feature = "extensions")]
                let max_poly = if eq.data[11] == 0.0 {
                    mujoco_types::MJ_MAX_POLYCOEF
                } else {
                    mujoco_types::MJ_EXT_MAX_POLYCOEF
                };
                #[cfg(not(feature = "extensions"))]
                let max_poly = MJ_MAX_POLYCOEF;
                let mut def_poly = [0.0_f64; 11];
                def_poly[1] = 1.0;
                set_f64_arr(
                    &mut el,
                    "polycoef",
                    &eq.data[..max_poly],
                    &def_poly[..max_poly],
                    true,
                );
            }
            EqualityType::Tendon => {
                el.set_attr("tendon1", &eq.name1);
                set_str(&mut el, "tendon2", &eq.name2);
                #[cfg(feature = "extensions")]
                let max_poly = if eq.data[11] == 0.0 {
                    mujoco_types::MJ_MAX_POLYCOEF
                } else {
                    mujoco_types::MJ_EXT_MAX_POLYCOEF
                };
                #[cfg(not(feature = "extensions"))]
                let max_poly = MJ_MAX_POLYCOEF;
                let mut def_poly = [0.0_f64; 11];
                def_poly[1] = 1.0;
                set_f64_arr(
                    &mut el,
                    "polycoef",
                    &eq.data[..max_poly],
                    &def_poly[..max_poly],
                    true,
                );
            }
            EqualityType::Flex => {
                el.set_attr("flex", &eq.name1);
            }
            EqualityType::FlexStrain => {
                el.set_attr("flex", &eq.name1);
                el.set_attr("cell", fmt_f64_slice(&eq.data[..3]));
            }
            #[cfg(feature = "extensions")]
            EqualityType::Distance => {
                el.set_attr("geom1", &eq.name1);
                set_str(&mut el, "geom2", &eq.name2);
                set_f64(&mut el, "distance", eq.data[0], 0.0);
            }
            _ => {}
        }
        sec.push_child(el);
    }
    root.push_child(sec);
    Ok(())
}

fn build_tendon_elem(tag: &str, td: &TendonSpec, def: &TendonSpec, is_default: bool) -> XmlElement {
    let mut el = XmlElement::new(tag);
    if !is_default {
        set_str(&mut el, "name", &td.name);
        if !td.classname.is_empty() && td.classname != "main" {
            el.set_attr("class", &td.classname);
        }
    }
    set_i32(&mut el, "group", td.group, def.group);
    set_enum(&mut el, "limited", LIMITED_MAP, &td.limited, &def.limited);
    set_enum(
        &mut el,
        "actuatorfrclimited",
        LIMITED_MAP,
        &td.actfrclimited,
        &def.actfrclimited,
    );
    set_f64_arr(&mut el, "range", &td.range, &def.range, false);
    set_f64_arr(
        &mut el,
        "actuatorfrcrange",
        &td.actfrcrange,
        &def.actfrcrange,
        false,
    );
    set_real_arr(
        &mut el,
        "solreflimit",
        &td.solref_limit,
        &def.solref_limit,
        true,
    );
    set_real_arr(
        &mut el,
        "solimplimit",
        &td.solimp_limit,
        &def.solimp_limit,
        true,
    );
    set_real_arr(
        &mut el,
        "solreffriction",
        &td.solref_friction,
        &def.solref_friction,
        true,
    );
    set_real_arr(
        &mut el,
        "solimpfriction",
        &td.solimp_friction,
        &def.solimp_friction,
        true,
    );
    set_f64(&mut el, "frictionloss", td.frictionloss, def.frictionloss);
    if td.springlength != def.springlength {
        if td.springlength[0] == td.springlength[1] {
            el.set_attr("springlength", fmt_f64(td.springlength[0]));
        } else {
            el.set_attr("springlength", fmt_f64_slice(&td.springlength));
        }
    }
    set_f64(&mut el, "springyield", td.springyield, def.springyield);
    if tag != "fixed" {
        set_f64(&mut el, "width", td.width, def.width);
        set_str_if_diff(&mut el, "material", &td.material, &def.material);
        set_f32_arr(&mut el, "rgba", &td.rgba, &def.rgba, false);
    }
    set_f64(&mut el, "margin", td.margin, def.margin);
    set_f64_arr(&mut el, "stiffness", &td.stiffness, &def.stiffness, true);
    set_f64_arr(&mut el, "damping", &td.damping, &def.damping, true);
    set_f64(&mut el, "armature", td.armature, def.armature);
    set_vec_f64(&mut el, "user", &td.userdata, &def.userdata);
    el
}

fn write_tendon(root: &mut XmlElement, spec: &MjSpec) {
    if spec.tendons.is_empty() {
        return;
    }
    let mut sec = XmlElement::new("tendon");
    for td in &spec.tendons {
        let is_fixed = td.path.iter().any(|w| w.kind == WrapType::Joint);
        let tag = if is_fixed { "fixed" } else { "spatial" };
        let def = &spec.defaults.resolve_or_main(&td.classname).tendon;
        let mut el = build_tendon_elem(tag, td, def, false);
        for w in &td.path {
            match w.kind {
                WrapType::Joint => {
                    let mut sub = XmlElement::new("joint");
                    sub.set_attr("joint", &w.target);
                    sub.set_attr("coef", fmt_f64(w.prm));
                    el.push_child(sub);
                }
                WrapType::Site => {
                    let mut sub = XmlElement::new("site");
                    sub.set_attr("site", &w.target);
                    el.push_child(sub);
                }
                WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => {
                    let mut sub = XmlElement::new("geom");
                    sub.set_attr("geom", &w.target);
                    set_str(&mut sub, "sidesite", &w.sidesite);
                    if is_defined(w.turns) {
                        sub.set_attr("turns", fmt_f64(w.turns));
                    }
                    el.push_child(sub);
                }
                WrapType::Pulley => {
                    let mut sub = XmlElement::new("pulley");
                    sub.set_attr("divisor", fmt_f64(w.prm));
                    el.push_child(sub);
                }
                WrapType::None => {}
            }
        }
        sec.push_child(el);
    }
    root.push_child(sec);
}

// ------------------------------------ Actuators, Sensors, Keyframes ------------------------------

fn format_input_spec(gaintype: GainType, ctrlspec: i32) -> String {
    if gaintype == GainType::So3 {
        return find_static_value(INPUTCHART_MAP, &ctrlspec)
            .unwrap_or("")
            .to_owned();
    }
    if ctrlspec == ctrl_input::NONE {
        return "none".to_owned();
    }
    let parts: Vec<&str> = INPUTBIT_MAP
        .iter()
        .filter_map(|&(kw, bit)| ((ctrlspec & bit) != 0).then_some(kw))
        .collect();
    parts.join(" ")
}

fn build_actuator_elem(a: &ActuatorSpec, def: &ActuatorSpec, is_default: bool) -> XmlElement {
    let is_plugin = !is_default && a.plugin.active;
    let tag = if is_plugin { "plugin" } else { "general" };
    let mut el = XmlElement::new(tag);
    if !is_default {
        set_str(&mut el, "name", &a.name);
        if !a.classname.is_empty() && a.classname != "main" {
            el.set_attr("class", &a.classname);
        }
    }
    set_i32(&mut el, "group", a.group, def.group);
    set_i32(&mut el, "nsample", a.nsample, def.nsample);
    set_enum(&mut el, "interp", INTERP_MAP, &a.interp, &def.interp);
    set_f64(&mut el, "delay", a.delay, def.delay);
    set_enum(
        &mut el,
        "ctrllimited",
        LIMITED_MAP,
        &a.ctrllimited,
        &def.ctrllimited,
    );
    set_enum(
        &mut el,
        "forcelimited",
        LIMITED_MAP,
        &a.forcelimited,
        &def.forcelimited,
    );
    set_enum(
        &mut el,
        "actlimited",
        LIMITED_MAP,
        &a.actlimited,
        &def.actlimited,
    );
    set_f64_arr(&mut el, "ctrlrange", &a.ctrlrange, &def.ctrlrange, false);
    set_f64_arr(&mut el, "forcerange", &a.forcerange, &def.forcerange, false);
    set_f64_arr(&mut el, "actrange", &a.actrange, &def.actrange, false);
    if !is_default {
        set_f64_arr(
            &mut el,
            "lengthrange",
            &a.lengthrange,
            &def.lengthrange,
            false,
        );
    }
    set_f64_arr(&mut el, "gear", &a.gear, &def.gear, true);
    set_f64_arr(&mut el, "damping", &a.damping, &def.damping, true);
    set_f64(&mut el, "armature", a.armature, def.armature);
    set_f64(&mut el, "cranklength", a.cranklength, def.cranklength);
    set_i32(&mut el, "actdim", a.actdim, def.actdim);
    set_f64_arr(&mut el, "velrange", &a.velrange, &def.velrange, false);
    set_f64_arr(&mut el, "ffrange", &a.ffrange, &def.ffrange, false);
    set_f64(&mut el, "inheritrange", a.inheritrange, def.inheritrange);
    set_enum(&mut el, "dyntype", DYN_MAP, &a.dyntype, &def.dyntype);
    if !is_plugin {
        set_enum(&mut el, "gaintype", GAIN_MAP, &a.gaintype, &def.gaintype);
        set_enum(&mut el, "biastype", BIAS_MAP, &a.biastype, &def.biastype);
        if a.ctrlspec != def.ctrlspec {
            let s = format_input_spec(a.gaintype, a.ctrlspec);
            set_str(&mut el, "input", &s);
        }
        set_f64_arr(
            &mut el,
            "gainprm",
            &a.gainprm[..MJ_NGAIN],
            &def.gainprm[..MJ_NGAIN],
            true,
        );
        set_f64_arr(
            &mut el,
            "biasprm",
            &a.biasprm[..MJ_NBIAS],
            &def.biasprm[..MJ_NBIAS],
            true,
        );
    }
    set_f64_arr(
        &mut el,
        "dynprm",
        &a.dynprm[..MJ_NDYN],
        &def.dynprm[..MJ_NDYN],
        true,
    );
    set_bool(&mut el, "actearly", a.actearly, def.actearly);
    set_vec_f64(&mut el, "user", &a.userdata, &def.userdata);

    if !is_default {
        match a.trntype {
            TrnType::Joint => set_str(&mut el, "joint", &a.target),
            TrnType::JointInParent => set_str(&mut el, "jointinparent", &a.target),
            TrnType::Tendon => set_str(&mut el, "tendon", &a.target),
            TrnType::SliderCrank => {
                set_str(&mut el, "cranksite", &a.target);
                set_str(&mut el, "slidersite", &a.slidersite);
            }
            TrnType::Site | TrnType::So3 => {
                set_str(&mut el, "site", &a.target);
                set_str(&mut el, "refsite", &a.refsite);
            }
            TrnType::Body => set_str(&mut el, "body", &a.target),
            TrnType::Undefined => {}
        }
        if is_plugin {
            set_str(&mut el, "plugin", &a.plugin.plugin_name);
            set_str(&mut el, "instance", &a.plugin.name);
            if a.plugin.name.is_empty() {
                for (k, v) in &a.plugin.config {
                    let mut c = XmlElement::new("config");
                    c.set_attr("key", k);
                    c.set_attr("value", v);
                    el.push_child(c);
                }
            }
        }
    }

    // Preserve explicit `<general>` emit even if fields match defaults when actuator is non-default.
    let _ = ActuatorKind::General;
    el
}

fn write_actuator(root: &mut XmlElement, spec: &MjSpec) {
    if spec.actuators.is_empty() {
        return;
    }
    let mut sec = XmlElement::new("actuator");
    for a in &spec.actuators {
        let def = &spec.defaults.resolve_or_main(&a.classname).actuator;
        sec.push_child(build_actuator_elem(a, def, false));
    }
    root.push_child(sec);
}

fn write_sensor(root: &mut XmlElement, spec: &MjSpec) {
    if spec.sensors.is_empty() {
        return;
    }
    let sd = SensorSpec::default();
    let mut sec = XmlElement::new("sensor");
    for s in &spec.sensors {
        let tag = match s.kind {
            SensorType::Touch => "touch",
            SensorType::Accelerometer => "accelerometer",
            SensorType::Velocimeter => "velocimeter",
            SensorType::Gyro => "gyro",
            SensorType::Force => "force",
            SensorType::Torque => "torque",
            SensorType::Magnetometer => "magnetometer",
            SensorType::Rangefinder => "rangefinder",
            SensorType::CamProjection => "camprojection",
            SensorType::JointPos => "jointpos",
            SensorType::JointVel => "jointvel",
            SensorType::TendonPos => "tendonpos",
            SensorType::TendonVel => "tendonvel",
            SensorType::ActuatorPos => "actuatorpos",
            SensorType::ActuatorVel => "actuatorvel",
            SensorType::ActuatorFrc => "actuatorfrc",
            SensorType::JointActFrc => "jointactuatorfrc",
            SensorType::TendonActFrc => "tendonactuatorfrc",
            SensorType::BallQuat => "ballquat",
            SensorType::BallAngVel => "ballangvel",
            SensorType::JointLimitPos => "jointlimitpos",
            SensorType::JointLimitVel => "jointlimitvel",
            SensorType::JointLimitFrc => "jointlimitfrc",
            SensorType::TendonLimitPos => "tendonlimitpos",
            SensorType::TendonLimitVel => "tendonlimitvel",
            SensorType::TendonLimitFrc => "tendonlimitfrc",
            SensorType::FramePos => "framepos",
            SensorType::FrameQuat => "framequat",
            SensorType::FrameXAxis => "framexaxis",
            SensorType::FrameYAxis => "frameyaxis",
            SensorType::FrameZAxis => "framezaxis",
            SensorType::FrameLinVel => "framelinvel",
            SensorType::FrameAngVel => "frameangvel",
            SensorType::FrameLinAcc => "framelinacc",
            SensorType::FrameAngAcc => "frameangacc",
            SensorType::SubtreeCom => "subtreecom",
            SensorType::SubtreeLinVel => "subtreelinvel",
            SensorType::SubtreeAngMom => "subtreeangmom",
            SensorType::InsideSite => "insidesite",
            SensorType::GeomDist => "distance",
            SensorType::GeomNormal => "normal",
            SensorType::GeomFromTo => "fromto",
            SensorType::Contact => "contact",
            SensorType::EPotential => "e_potential",
            SensorType::EKinetic => "e_kinetic",
            SensorType::Clock => "clock",
            SensorType::Tactile => "tactile",
            SensorType::Plugin => "plugin",
            SensorType::User => "user",
        };
        let mut el = XmlElement::new(tag);
        set_str(&mut el, "name", &s.name);
        if !matches!(s.kind, SensorType::User | SensorType::Plugin) {
            set_i32(&mut el, "nsample", s.nsample, sd.nsample);
            set_enum(&mut el, "interp", INTERP_MAP, &s.interp, &sd.interp);
            set_f64(&mut el, "delay", s.delay, sd.delay);
            set_f64_arr(&mut el, "interval", &s.interval, &sd.interval, true);
        }
        set_f64(&mut el, "cutoff", s.cutoff, sd.cutoff);
        if !matches!(s.kind, SensorType::Tactile | SensorType::Plugin) {
            set_f64(&mut el, "noise", s.noise, sd.noise);
        }
        set_vec_f64(&mut el, "user", &s.userdata, &[]);

        match s.kind {
            SensorType::Touch
            | SensorType::Accelerometer
            | SensorType::Velocimeter
            | SensorType::Gyro
            | SensorType::Force
            | SensorType::Torque
            | SensorType::Magnetometer => el.set_attr("site", &s.objname),
            SensorType::CamProjection => {
                el.set_attr("site", &s.objname);
                el.set_attr("camera", &s.refname);
            }
            SensorType::Rangefinder => {
                if s.objtype == ObjType::Camera {
                    el.set_attr("camera", &s.objname);
                } else {
                    el.set_attr("site", &s.objname);
                }
                if s.intprm[0] != 0 && s.intprm[0] != 1 {
                    let kws: Vec<&str> = RAYDATA_MAP
                        .iter()
                        .filter_map(|&(kw, bit)| ((s.intprm[0] & (1 << bit)) != 0).then_some(kw))
                        .collect();
                    if !kws.is_empty() {
                        el.set_attr("data", kws.join(" "));
                    }
                }
            }
            SensorType::JointPos
            | SensorType::JointVel
            | SensorType::JointActFrc
            | SensorType::BallQuat
            | SensorType::BallAngVel
            | SensorType::JointLimitPos
            | SensorType::JointLimitVel
            | SensorType::JointLimitFrc => el.set_attr("joint", &s.objname),
            SensorType::TendonPos
            | SensorType::TendonVel
            | SensorType::TendonActFrc
            | SensorType::TendonLimitPos
            | SensorType::TendonLimitVel
            | SensorType::TendonLimitFrc => el.set_attr("tendon", &s.objname),
            SensorType::ActuatorPos | SensorType::ActuatorVel | SensorType::ActuatorFrc => {
                el.set_attr("actuator", &s.objname);
            }
            SensorType::FramePos
            | SensorType::FrameQuat
            | SensorType::FrameXAxis
            | SensorType::FrameYAxis
            | SensorType::FrameZAxis
            | SensorType::FrameLinVel
            | SensorType::FrameAngVel => {
                if let Some(kw) = find_static_value(FRAMEOBJ_MAP, &s.objtype) {
                    el.set_attr("objtype", kw);
                }
                el.set_attr("objname", &s.objname);
                if s.reftype != ObjType::Unknown && !s.refname.is_empty() {
                    if let Some(kw) = find_static_value(FRAMEOBJ_MAP, &s.reftype) {
                        el.set_attr("reftype", kw);
                    }
                    el.set_attr("refname", &s.refname);
                }
            }
            SensorType::FrameLinAcc | SensorType::FrameAngAcc => {
                if let Some(kw) = find_static_value(FRAMEOBJ_MAP, &s.objtype) {
                    el.set_attr("objtype", kw);
                }
                el.set_attr("objname", &s.objname);
            }
            SensorType::SubtreeCom | SensorType::SubtreeLinVel | SensorType::SubtreeAngMom => {
                el.set_attr("body", &s.objname);
            }
            SensorType::InsideSite => {
                el.set_attr("site", &s.refname);
                if let Some(kw) = find_static_value(FRAMEOBJ_MAP, &s.objtype) {
                    el.set_attr("objtype", kw);
                }
                el.set_attr("objname", &s.objname);
                set_bool(&mut el, "enclosed", s.intprm[0] != 0, false);
            }
            SensorType::GeomDist | SensorType::GeomNormal | SensorType::GeomFromTo => {
                let k1 = match s.objtype {
                    ObjType::Body => "body1",
                    ObjType::Site => "site1",
                    _ => "geom1",
                };
                let k2 = match s.reftype {
                    ObjType::Body => "body2",
                    ObjType::Site => "site2",
                    _ => "geom2",
                };
                el.set_attr(k1, &s.objname);
                el.set_attr(k2, &s.refname);
            }
            SensorType::Contact => {
                match s.objtype {
                    ObjType::Site => el.set_attr("site", &s.objname),
                    ObjType::Body => el.set_attr("body1", &s.objname),
                    ObjType::XBody => el.set_attr("subtree1", &s.objname),
                    ObjType::Geom => el.set_attr("geom1", &s.objname),
                    _ => {}
                }
                match s.reftype {
                    ObjType::Body => el.set_attr("body2", &s.refname),
                    ObjType::XBody => el.set_attr("subtree2", &s.refname),
                    ObjType::Geom => el.set_attr("geom2", &s.refname),
                    _ => {}
                }
                if s.intprm[0] != 0 && s.intprm[0] != 1 {
                    let kws: Vec<&str> = CONDATA_MAP
                        .iter()
                        .filter_map(|&(kw, bit)| ((s.intprm[0] & (1 << bit)) != 0).then_some(kw))
                        .collect();
                    if !kws.is_empty() {
                        el.set_attr("data", kws.join(" "));
                    }
                }
                set_enum(&mut el, "reduce", REDUCE_MAP, &s.intprm[1], &0);
                set_i32(&mut el, "num", s.intprm[2], 1);
            }
            SensorType::Tactile => {
                el.set_attr("geom", &s.refname);
                el.set_attr("mesh", &s.objname);
            }
            SensorType::User => {
                if s.objtype != ObjType::Unknown && !s.objname.is_empty() {
                    el.set_attr("objtype", objtype_to_str(s.objtype));
                    el.set_attr("objname", &s.objname);
                }
                el.set_attr("dim", s.dim.to_string());
                set_enum(&mut el, "needstage", STAGE_MAP, &s.needstage, &Stage::Acc);
                set_enum(
                    &mut el,
                    "datatype",
                    DATATYPE_MAP,
                    &s.datatype,
                    &DataType::Real,
                );
            }
            SensorType::Plugin => {
                set_str(&mut el, "plugin", &s.plugin.plugin_name);
                set_str(&mut el, "instance", &s.plugin.name);
                if s.objtype != ObjType::Unknown && !s.objname.is_empty() {
                    el.set_attr("objtype", objtype_to_str(s.objtype));
                    el.set_attr("objname", &s.objname);
                }
                if s.reftype != ObjType::Unknown && !s.refname.is_empty() {
                    el.set_attr("reftype", objtype_to_str(s.reftype));
                    el.set_attr("refname", &s.refname);
                }
                if s.plugin.name.is_empty() {
                    for (k, v) in &s.plugin.config {
                        let mut c = XmlElement::new("config");
                        c.set_attr("key", k);
                        c.set_attr("value", v);
                        el.push_child(c);
                    }
                }
            }
            SensorType::EPotential | SensorType::EKinetic | SensorType::Clock => {}
        }
        sec.push_child(el);
    }
    root.push_child(sec);
}

fn write_keyframe(root: &mut XmlElement, spec: &MjSpec) {
    if spec.keys.is_empty() {
        return;
    }
    let kd = KeySpec::default();
    let mut sec = XmlElement::new("keyframe");
    for k in &spec.keys {
        let mut el = XmlElement::new("key");
        set_str(&mut el, "name", &k.name);
        set_f64(&mut el, "time", k.time, kd.time);
        if !k.qpos.is_empty() {
            el.set_attr("qpos", fmt_f64_slice(&k.qpos));
        }
        if !k.qvel.is_empty() {
            el.set_attr("qvel", fmt_f64_slice(&k.qvel));
        }
        if !k.act.is_empty() {
            el.set_attr("act", fmt_f64_slice(&k.act));
        }
        if !k.mpos.is_empty() {
            el.set_attr("mpos", fmt_f64_slice(&k.mpos));
        }
        if !k.mquat.is_empty() {
            el.set_attr("mquat", fmt_f64_slice(&k.mquat));
        }
        if !k.ctrl.is_empty() {
            el.set_attr("ctrl", fmt_f64_slice(&k.ctrl));
        }
        if !k.plastic.is_empty() {
            el.set_attr("plastic", fmt_f64_slice(&k.plastic));
        }
        sec.push_child(el);
    }
    root.push_child(sec);
}

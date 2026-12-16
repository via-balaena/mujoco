// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust MuJoCo 4.1.1 MJCF XML reader (`src/xml/xml_native_reader.cc`,
//! `src/xml/xml_shortcut.cc`, and `src/xml/xml.cc` port).
//!
//! Includes:
//! - `D-INCLUDE-CYCLE`: canonicalized symlink cycle detection and recursion depth cap via
//!   [`IncludeGuard`].
//! - `D-USER-SENSOR-OBJTYPE`: rejects unknown `objtype`/`reftype` keywords on `<user>` and
//!   `<plugin>` sensors with [`XmlError`] instead of silently mapping to `ObjType::Unknown`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::missing_errors_doc,
    clippy::needless_range_loop,
    clippy::struct_excessive_bools,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

#[cfg(not(feature = "extensions"))]
use mujoco_types::MJ_MAX_POLYCOEF;
use mujoco_types::{
    DynType, EqualityType, GainType, JointType, LightType, MjOption, MjSize, ObjType, Real,
    SensorType, TextureRole, TrnType, WrapType, real_to_f64,
};

use crate::defaults::{
    DefaultClass, ReplicateOptions, attach_spec, namespace_body_tree, replicate_into_body,
    replicate_suffix, save_keyframes_to_elements,
};
use crate::flex::{FlexcompDof, FlexcompSpec, FlexcompType, make_flexcomp};
use crate::spec::{
    ActuatorKind, ActuatorSpec, BodySpec, CameraSpec, DcMotorParams, EqualitySpec, ExcludeSpec,
    FlexSpec, FrameSpec, GeomInertia, GeomSpec, HFieldSpec, JointSpec, KeySpec, LightSpec,
    MJ_NGROUP, MaterialSpec, MeshSpec, MjSpec, MuscleParams, NumericSpec, PairSpec, PluginSpec,
    SensorSpec, SiteSpec, SkinSpec, TendonSpec, TextSpec, TextureSpec, TupleSpec, is_defined,
};
use crate::vfs::{FilePath, IncludeGuard, MjVfs, load_resource_optional};
use crate::xml::dom::{XmlDoc, XmlElement, XmlError, XmlNode};
use crate::xml::schema::{
    ACTUATORTYPE_MAP, ADHESIONSIDE_MAP, ALIGNFREE_MAP, ANGLE_MAP, BIAS_MAP, BODYSLEEP_MAP,
    BOOL_MAP, BUILTIN_MAP, CAMLIGHT_MAP, CAMOUT_MAP, COLORSPACE_MAP, CONDATA_MAP, CONE_MAP,
    CONFLICT_MAP, COORDINATE_MAP, CUBE_FILE_ATTRS, DATATYPE_MAP, DISABLE_FLAGS, DYN_MAP,
    ELASTIC2D_MAP, EMBED_MAP, ENABLE_FLAGS, ENABLE_MAP, EQUALITY_MAP, FALSE_AUTO_MAP,
    FALSE_TRUE_AUTO_MAP, FCOMP_MAP, FDOF_MAP, FLEXEQ_MAP, FLEXSECTION_MAP, FLEXSELF_MAP,
    FLUIDSHAPE_MAP, FRAMEOBJ_MAP, FRICMIX_MAP, GAIN_MAP, GEOMTYPE_MAP, INERTIAFROMGEOM_MAP,
    INPUTBIT_MAP, INPUTCHART_MAP, INPUTKEYWORD_MAP, INTEGRATOR_MAP, INTERP_MAP, JACOBIAN_MAP,
    JOINTTYPE_MAP, LIGHTTYPE_MAP, LIMITED_MAP, LRMODE_MAP, MARK_MAP, MESHBUILTIN_MAP,
    MESHINERTIA_MAP, MjcfSchema, PASSTHROUGH_MAP, PROJECTION_MAP, RAYDATA_MAP, REDUCE_MAP,
    SCALING_MAP, SIMPLE_SENSORS, SOLMIX_MAP, SOLVER_MAP, STAGE_MAP, TEXROLE_MAP, TEXTURE_MAP,
    find_key, map_value, map_values, objtype_from_str, objtype_to_str, read_alternative,
    read_attr_str, read_attr_string_vec, read_f32, read_f32_slice, read_f64, read_f64_slice,
    read_i32, read_i32_slice, read_quat, read_real, read_real_slice, read_vec_f32, read_vec_f64,
    read_vec_i32,
};

const K_NUM_ACTUATOR_GROUPS: usize = 31;
const K_MAX_NUMERIC_SIZE: i32 = 10_000_000;

/// Parse an MJCF `<mujoco>` XML string into an [`MjSpec`].
pub fn parse_mjcf_str(xml: &str, vfs: Option<&MjVfs>) -> Result<MjSpec, XmlError> {
    parse_mjcf_with_context(xml, "", "", vfs)
}

/// Parse an MJCF `<mujoco>` XML file from `vfs` or disk into an [`MjSpec`].
pub fn parse_mjcf_file(path: impl AsRef<Path>, vfs: Option<&MjVfs>) -> Result<MjSpec, XmlError> {
    let raw_path = path.as_ref().to_string_lossy();
    let reduced = FilePath::new(&raw_path);
    let bytes = load_resource_optional(vfs, reduced.as_str())
        .map_err(|e| XmlError::new(format!("ParseXML: {e}")))?;
    if bytes.is_empty() {
        return Err(XmlError::new(format!(
            "ParseXML: empty file '{}'",
            reduced.as_str()
        )));
    }
    let xml = String::from_utf8(bytes).map_err(|e| {
        XmlError::new(format!(
            "ParseXML: invalid UTF-8 in '{}': {e}",
            reduced.as_str()
        ))
    })?;
    parse_mjcf_with_context(&xml, &reduced.dir(), reduced.as_str(), vfs)
}

/// Parse an already-parsed `<mujoco>` [`XmlElement`] with explicit directory and filename context.
pub(crate) fn parse_mjcf_root(
    mut root: XmlElement,
    modelfiledir: &str,
    filename: &str,
    vfs: Option<&MjVfs>,
) -> Result<MjSpec, XmlError> {
    let mut spec = MjSpec::default();
    modelfiledir.clone_into(&mut spec.modelfiledir);

    let mut reader = MjcfReader::new(spec, modelfiledir, vfs);

    // Step 1: Expand `<include>` tags recursively with cycle + repeat + depth guards (`D-INCLUDE-CYCLE`).
    let mut included = HashSet::new();
    let mut guard = IncludeGuard::default();
    if !filename.is_empty() {
        included.insert(filename.to_owned());
        let canon = IncludeGuard::canonical_key(filename);
        included.insert(canon);
        let _ = guard.enter(filename);
    }
    reader.expand_includes(&mut root, "", &mut included, &mut guard)?;

    // Step 2: Validate against the MJCF 4.1.1 schema.
    MjcfSchema::global().validate(&root)?;

    // Step 3: Parse all sections in MuJoCo's exact order (`xml_native_reader.cc:145-196`).
    reader.parse_root(&root)?;
    Ok(reader.spec)
}

pub(crate) fn parse_mjcf_with_context(
    xml: &str,
    modelfiledir: &str,
    filename: &str,
    vfs: Option<&MjVfs>,
) -> Result<MjSpec, XmlError> {
    let doc = XmlDoc::parse(xml)?;
    if !doc.root.tag.eq_ignore_ascii_case("mujoco") {
        return Err(XmlError::at_elem(
            &doc.root,
            format!("expected <mujoco> root element, got <{}>", doc.root.tag),
        ));
    }
    parse_mjcf_root(doc.root, modelfiledir, filename, vfs)
}

// ------------------------------------ Reader State -----------------------------------------------

struct MjcfReader<'a> {
    spec: MjSpec,
    vfs: Option<&'a MjVfs>,
    modelfiledir: FilePath,
    assetdir: FilePath,
    meshdir: FilePath,
    texturedir: FilePath,
    reading_defaults: bool,
    has_implicit_plugin_elem: bool,
    child_specs: HashMap<String, MjSpec>,
    seen_frame_names: std::collections::HashSet<String>,
    temp_body_counter: usize,
}

impl<'a> MjcfReader<'a> {
    fn new(spec: MjSpec, modelfiledir: &str, vfs: Option<&'a MjVfs>) -> Self {
        Self {
            spec,
            vfs,
            modelfiledir: FilePath::new(modelfiledir),
            assetdir: FilePath::new(""),
            meshdir: FilePath::new(""),
            texturedir: FilePath::new(""),
            reading_defaults: false,
            has_implicit_plugin_elem: false,
            child_specs: HashMap::new(),
            seen_frame_names: std::collections::HashSet::new(),
            temp_body_counter: 0,
        }
    }

    fn asset_dir(&self) -> FilePath {
        FilePath::combine(self.modelfiledir.as_str(), self.assetdir.as_str())
    }

    fn mesh_dir(&self) -> FilePath {
        if self.meshdir.as_str().is_empty() {
            self.asset_dir()
        } else {
            FilePath::combine(self.modelfiledir.as_str(), self.meshdir.as_str())
        }
    }

    fn texture_dir(&self) -> FilePath {
        if self.texturedir.as_str().is_empty() {
            self.asset_dir()
        } else {
            FilePath::combine(self.modelfiledir.as_str(), self.texturedir.as_str())
        }
    }

    fn resource_exists(&self, path: &str) -> bool {
        if let Some(vfs) = self.vfs
            && vfs.get(path).is_some()
        {
            return true;
        }
        Path::new(path).is_file()
    }

    /// Resolve a file attribute matching `ResolveFilePath` in `src/xml/xml_util.cc:89-114`.
    fn read_attr_file(
        &self,
        elem: &XmlElement,
        attr: &str,
        dir: &FilePath,
        include_dir: Option<&str>,
        required: bool,
    ) -> Result<Option<FilePath>, XmlError> {
        let Some(raw) = read_attr_str(elem, attr, required)? else {
            return Ok(None);
        };
        let filename = FilePath::new(raw);
        if filename.is_abs() {
            return Ok(Some(filename));
        }
        let fullname = FilePath::combine(dir.as_str(), filename.as_str());
        if self.resource_exists(fullname.as_str()) {
            return Ok(Some(filename));
        }
        if let Some(inc_dir) = include_dir
            && !inc_dir.is_empty()
        {
            return Ok(Some(FilePath::combine(inc_dir, filename.as_str())));
        }
        Ok(Some(filename))
    }

    // -------------------------------- Include Expansion (`xml.cc`) -------------------------------

    fn expand_includes(
        &mut self,
        elem: &mut XmlElement,
        dir: &str,
        included: &mut HashSet<String>,
        guard: &mut IncludeGuard,
    ) -> Result<(), XmlError> {
        if elem.tag.eq_ignore_ascii_case("compiler") {
            if let Some(v) = elem.attr("assetdir") {
                self.assetdir = FilePath::new(v);
            }
            if let Some(v) = elem.attr("texturedir") {
                self.texturedir = FilePath::new(v);
            }
            if let Some(v) = elem.attr("meshdir") {
                self.meshdir = FilePath::new(v);
            }
        }

        if !elem.tag.eq_ignore_ascii_case("include") {
            for node in &mut elem.children {
                if let XmlNode::Element(child) = node {
                    self.expand_includes(child, dir, included, guard)?;
                }
            }
            return Ok(());
        }

        if elem.has_any_children() {
            return Err(XmlError::at_elem(
                elem,
                "Include element cannot have children",
            ));
        }

        let file_raw = read_attr_str(elem, "file", true)?.expect("required");
        let mut filename = FilePath::new(file_raw);

        if included.contains(filename.as_str()) {
            return Err(XmlError::at_elem(
                elem,
                format!("File '{}' already included", filename.as_str()),
            ));
        }

        // Legacy search: relative to top-level modelfiledir first, then current dir (`xml.cc:128-143`).
        let mut resolved = FilePath::combine(self.modelfiledir.as_str(), filename.as_str());
        let mut bytes_res = load_resource_optional(self.vfs, resolved.as_str());
        if bytes_res.is_err() && !filename.is_abs() && !dir.is_empty() {
            let fullname = FilePath::combine(dir, filename.as_str());
            if included.contains(fullname.as_str()) {
                return Err(XmlError::at_elem(
                    elem,
                    format!("File '{}' already included", fullname.as_str()),
                ));
            }
            if let Ok(b) = load_resource_optional(self.vfs, fullname.as_str()) {
                filename = fullname.clone();
                resolved = fullname;
                bytes_res = Ok(b);
            }
        }

        let bytes = bytes_res.map_err(|e| XmlError::at_elem(elem, e.to_string()))?;
        if bytes.is_empty() {
            return Err(XmlError::at_elem(
                elem,
                format!("Empty file '{}'", filename.as_str()),
            ));
        }

        // Canonical symlink cycle + recursion depth guard (`D-INCLUDE-CYCLE`).
        guard
            .enter(resolved.as_str())
            .map_err(|e| XmlError::at_elem(elem, e.to_string()))?;

        let canonical = IncludeGuard::canonical_key(resolved.as_str());
        if included.contains(&canonical) {
            guard.exit();
            return Err(XmlError::at_elem(
                elem,
                format!("File '{}' already included", filename.as_str()),
            ));
        }

        let xml_text = String::from_utf8(bytes).map_err(|e| {
            guard.exit();
            XmlError::at_elem(
                elem,
                format!("Invalid UTF-8 in '{}': {e}", filename.as_str()),
            )
        })?;
        let inc_doc = XmlDoc::parse(&xml_text).map_err(|e| {
            guard.exit();
            XmlError::at_elem(elem, format!("Include error: '{e}'"))
        })?;

        included.insert(filename.as_str().to_owned());
        included.insert(canonical);

        let next_dir = resolved.dir();
        elem.include_dir = Some(next_dir.clone());

        let has_elem = inc_doc
            .root
            .children
            .iter()
            .any(|n| matches!(n, XmlNode::Element(_)));
        if !has_elem {
            guard.exit();
            return Err(XmlError::at_elem(
                elem,
                format!("Empty include file '{}'", filename.as_str()),
            ));
        }

        elem.children = inc_doc.root.children;
        for node in &mut elem.children {
            if let XmlNode::Element(child) = node {
                let res = self.expand_includes(child, &next_dir, included, guard);
                if res.is_err() {
                    guard.exit();
                    return res;
                }
            }
        }

        guard.exit();
        Ok(())
    }

    // -------------------------------- Root & Section Dispatch ------------------------------------

    fn parse_root(&mut self, root: &XmlElement) -> Result<(), XmlError> {
        if let Some(name) = root.attr("model") {
            name.clone_into(&mut self.spec.modelname);
        }
        if let Some(comment) = root.leading_comment() {
            comment.clone_into(&mut self.spec.comment);
        } else {
            self.spec.comment.clear();
        }

        let children = root.child_elements_with_dir(None);

        // Sections shared across all XML formats (`xml_native_reader.cc:164-166`).
        for &(el, _) in &children {
            if el.tag == "compiler" {
                parse_compiler(el, &mut self.spec)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "option" {
                let mut opt = self.spec.option;
                parse_option(el, &mut self.spec, &mut opt)?;
                self.spec.option = opt;
            }
        }
        for &(el, _) in &children {
            if el.tag == "size" {
                parse_size(el, &mut self.spec)?;
            }
        }

        // MJCF-specific sections (`xml_native_reader.cc:169-195`).
        for &(el, _) in &children {
            if el.tag == "visual" {
                self.parse_visual(el)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "statistic" {
                self.parse_statistic(el)?;
            }
        }

        self.reading_defaults = true;
        for &(el, inc_dir) in &children {
            if el.tag == "default" {
                self.parse_default(el, None, inc_dir)?;
            }
        }
        self.reading_defaults = false;

        for &(el, _) in &children {
            if el.tag == "extension" {
                self.parse_extension(el)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "custom" {
                self.parse_custom(el)?;
            }
        }
        for &(el, inc_dir) in &children {
            if el.tag == "asset" {
                self.parse_asset(el, inc_dir)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "contact" {
                self.parse_contact(el)?;
            }
        }
        for &(el, inc_dir) in &children {
            if el.tag == "deformable" {
                self.parse_deformable(el, inc_dir)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "equality" {
                self.parse_equality(el)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "tendon" {
                self.parse_tendon(el)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "actuator" {
                self.parse_actuator(el)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "sensor" {
                self.parse_sensor(el)?;
            }
        }
        for &(el, inc_dir) in &children {
            if el.tag == "worldbody" {
                self.parse_body(el, &[], None, false, inc_dir)?;
            }
        }
        for &(el, _) in &children {
            if el.tag == "keyframe" {
                self.parse_keyframe(el)?;
            }
        }

        Ok(())
    }

    // -------------------------------- Statistic & Visual -----------------------------------------

    fn parse_statistic(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        read_real(
            section,
            "meaninertia",
            &mut self.spec.stat.meaninertia,
            false,
        )?;
        read_real(section, "meanmass", &mut self.spec.stat.meanmass, false)?;
        read_real(section, "meansize", &mut self.spec.stat.meansize, false)?;
        read_real(section, "extent", &mut self.spec.stat.extent, false)?;
        read_real_slice(section, "center", &mut self.spec.stat.center, false, true)?;
        if is_defined(real_to_f64(self.spec.stat.extent)) && self.spec.stat.extent <= 0.0 as Real {
            return Err(XmlError::at_elem(
                section,
                "extent must be strictly positive",
            ));
        }
        Ok(())
    }

    fn parse_visual(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        let vis = &mut self.spec.visual;
        for elem in section.child_elements() {
            match elem.tag.as_str() {
                "global" => {
                    read_i32(elem, "cameraid", &mut vis.global.cameraid, false)?;
                    if let Some(b) = map_value(elem, "orthographic", BOOL_MAP, false)? {
                        vis.global.orthographic = i32::from(b);
                    }
                    read_f32(elem, "fovy", &mut vis.global.fovy, false)?;
                    read_f32(elem, "ipd", &mut vis.global.ipd, false)?;
                    read_f32(elem, "azimuth", &mut vis.global.azimuth, false)?;
                    read_f32(elem, "elevation", &mut vis.global.elevation, false)?;
                    read_f32(elem, "linewidth", &mut vis.global.linewidth, false)?;
                    read_f32(elem, "glow", &mut vis.global.glow, false)?;
                    read_i32(elem, "offwidth", &mut vis.global.offwidth, false)?;
                    read_i32(elem, "offheight", &mut vis.global.offheight, false)?;
                    read_f32(elem, "realtime", &mut vis.global.realtime, false)?;
                    if elem.has_attr("realtime") {
                        self.spec.authored_fields.insert("realtime".to_owned());
                    }
                    if let Some(b) = map_value(elem, "ellipsoidinertia", BOOL_MAP, false)? {
                        vis.global.ellipsoidinertia = i32::from(b);
                    }
                    if let Some(b) = map_value(elem, "bvactive", BOOL_MAP, false)? {
                        vis.global.bvactive = i32::from(b);
                    }
                    if vis.global.realtime <= 0.0 {
                        return Err(XmlError::at_elem(elem, "realtime must be greater than 0"));
                    }
                }
                "quality" => {
                    read_i32(elem, "shadowsize", &mut vis.quality.shadowsize, false)?;
                    read_i32(elem, "offsamples", &mut vis.quality.offsamples, false)?;
                    read_i32(elem, "numslices", &mut vis.quality.numslices, false)?;
                    read_i32(elem, "numstacks", &mut vis.quality.numstacks, false)?;
                    read_i32(elem, "numquads", &mut vis.quality.numquads, false)?;
                }
                "headlight" => {
                    read_f32_slice(elem, "ambient", &mut vis.headlight.ambient, false, true)?;
                    read_f32_slice(elem, "diffuse", &mut vis.headlight.diffuse, false, true)?;
                    read_f32_slice(elem, "specular", &mut vis.headlight.specular, false, true)?;
                    if let Some(raw) = elem.attr("active") {
                        if let Some(v) = find_key(FALSE_TRUE_AUTO_MAP, raw) {
                            vis.headlight.active = v;
                        } else if let Ok(v) = raw.trim().parse::<i32>()
                            && (0..=2).contains(&v)
                        {
                            vis.headlight.active = v;
                        } else {
                            return Err(XmlError::at_elem(
                                elem,
                                format!("invalid keyword: '{raw}'"),
                            ));
                        }
                    }
                }
                "map" => {
                    read_f32(elem, "stiffness", &mut vis.map.stiffness, false)?;
                    read_f32(elem, "stiffnessrot", &mut vis.map.stiffnessrot, false)?;
                    read_f32(elem, "force", &mut vis.map.force, false)?;
                    read_f32(elem, "torque", &mut vis.map.torque, false)?;
                    read_f32(elem, "alpha", &mut vis.map.alpha, false)?;
                    read_f32(elem, "fogstart", &mut vis.map.fogstart, false)?;
                    read_f32(elem, "fogend", &mut vis.map.fogend, false)?;
                    read_f32(elem, "znear", &mut vis.map.znear, false)?;
                    read_f32(elem, "zfar", &mut vis.map.zfar, false)?;
                    if elem.has_attr("znear") {
                        self.spec.authored_fields.insert("znear".to_owned());
                    }
                    if elem.has_attr("zfar") {
                        self.spec.authored_fields.insert("zfar".to_owned());
                    }
                    read_f32(elem, "haze", &mut vis.map.haze, false)?;
                    read_f32(elem, "shadowclip", &mut vis.map.shadowclip, false)?;
                    read_f32(elem, "shadowscale", &mut vis.map.shadowscale, false)?;
                    read_f32(elem, "actuatortendon", &mut vis.map.actuatortendon, false)?;
                    if vis.map.znear <= 0.0 {
                        return Err(XmlError::at_elem(elem, "znear must be strictly positive"));
                    }
                }
                "scale" => {
                    read_f32(elem, "forcewidth", &mut vis.scale.forcewidth, false)?;
                    read_f32(elem, "contactwidth", &mut vis.scale.contactwidth, false)?;
                    read_f32(elem, "contactheight", &mut vis.scale.contactheight, false)?;
                    read_f32(elem, "connect", &mut vis.scale.connect, false)?;
                    read_f32(elem, "com", &mut vis.scale.com, false)?;
                    read_f32(elem, "camera", &mut vis.scale.camera, false)?;
                    read_f32(elem, "light", &mut vis.scale.light, false)?;
                    read_f32(elem, "selectpoint", &mut vis.scale.selectpoint, false)?;
                    read_f32(elem, "jointlength", &mut vis.scale.jointlength, false)?;
                    read_f32(elem, "jointwidth", &mut vis.scale.jointwidth, false)?;
                    read_f32(elem, "actuatorlength", &mut vis.scale.actuatorlength, false)?;
                    read_f32(elem, "actuatorwidth", &mut vis.scale.actuatorwidth, false)?;
                    read_f32(elem, "framelength", &mut vis.scale.framelength, false)?;
                    read_f32(elem, "framewidth", &mut vis.scale.framewidth, false)?;
                    read_f32(elem, "constraint", &mut vis.scale.constraint, false)?;
                    read_f32(elem, "slidercrank", &mut vis.scale.slidercrank, false)?;
                    read_f32(elem, "frustum", &mut vis.scale.frustum, false)?;
                }
                "rgba" => {
                    read_f32_slice(elem, "fog", &mut vis.rgba.fog, false, true)?;
                    read_f32_slice(elem, "haze", &mut vis.rgba.haze, false, true)?;
                    read_f32_slice(elem, "force", &mut vis.rgba.force, false, true)?;
                    read_f32_slice(elem, "inertia", &mut vis.rgba.inertia, false, true)?;
                    read_f32_slice(elem, "joint", &mut vis.rgba.joint, false, true)?;
                    read_f32_slice(elem, "actuator", &mut vis.rgba.actuator, false, true)?;
                    read_f32_slice(
                        elem,
                        "actuatornegative",
                        &mut vis.rgba.actuatornegative,
                        false,
                        true,
                    )?;
                    read_f32_slice(
                        elem,
                        "actuatorpositive",
                        &mut vis.rgba.actuatorpositive,
                        false,
                        true,
                    )?;
                    read_f32_slice(elem, "com", &mut vis.rgba.com, false, true)?;
                    read_f32_slice(elem, "camera", &mut vis.rgba.camera, false, true)?;
                    read_f32_slice(elem, "light", &mut vis.rgba.light, false, true)?;
                    read_f32_slice(elem, "selectpoint", &mut vis.rgba.selectpoint, false, true)?;
                    read_f32_slice(elem, "connect", &mut vis.rgba.connect, false, true)?;
                    read_f32_slice(
                        elem,
                        "contactpoint",
                        &mut vis.rgba.contactpoint,
                        false,
                        true,
                    )?;
                    read_f32_slice(
                        elem,
                        "contactforce",
                        &mut vis.rgba.contactforce,
                        false,
                        true,
                    )?;
                    read_f32_slice(
                        elem,
                        "contactfriction",
                        &mut vis.rgba.contactfriction,
                        false,
                        true,
                    )?;
                    read_f32_slice(
                        elem,
                        "contacttorque",
                        &mut vis.rgba.contacttorque,
                        false,
                        true,
                    )?;
                    read_f32_slice(elem, "contactgap", &mut vis.rgba.contactgap, false, true)?;
                    read_f32_slice(elem, "rangefinder", &mut vis.rgba.rangefinder, false, true)?;
                    read_f32_slice(elem, "constraint", &mut vis.rgba.constraint, false, true)?;
                    read_f32_slice(elem, "slidercrank", &mut vis.rgba.slidercrank, false, true)?;
                    read_f32_slice(elem, "crankbroken", &mut vis.rgba.crankbroken, false, true)?;
                    read_f32_slice(elem, "frustum", &mut vis.rgba.frustum, false, true)?;
                    read_f32_slice(elem, "bv", &mut vis.rgba.bv, false, true)?;
                    read_f32_slice(elem, "bvactive", &mut vis.rgba.bvactive, false, true)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    // -------------------------------- Defaults (`xml_native_reader.cc:1389`) ---------------------

    fn parse_default(
        &mut self,
        section: &XmlElement,
        parent_class: Option<&str>,
        inc_dir: Option<&str>,
    ) -> Result<(), XmlError> {
        let class_attr = section.attr("class").unwrap_or("");
        let class_name: String = if let Some(parent) = parent_class {
            if class_attr.is_empty() {
                return Err(XmlError::at_elem(section, "empty class name"));
            }
            self.spec
                .defaults
                .add_default(class_attr, Some(parent))
                .map_err(|e| XmlError::at_elem(section, e.message))?;
            class_attr.to_owned()
        } else {
            if !class_attr.is_empty() && class_attr != "main" {
                return Err(XmlError::at_elem(
                    section,
                    "top-level default class 'main' cannot be renamed",
                ));
            }
            "main".to_owned()
        };

        let children = section.child_elements_with_dir(inc_dir);

        // Pass 1: parse all defaultable elements before nested defaults (`xml_native_reader.cc:1410`).
        for &(elem, child_dir) in &children {
            match elem.tag.as_str() {
                "default" => {}
                "mesh" => {
                    let mut m = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .mesh
                        .clone();
                    self.one_mesh(elem, &mut m, child_dir)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .mesh = m;
                }
                "texture" => {
                    let mut t = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .texture
                        .clone();
                    self.one_texture(elem, &mut t, child_dir)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .texture = t;
                }
                "material" => {
                    let mut m = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .material
                        .clone();
                    self.one_material(elem, &mut m)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .material = m;
                }
                "joint" => {
                    let mut j = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .joint
                        .clone();
                    self.one_joint(elem, &mut j)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .joint = j;
                }
                "geom" => {
                    let mut g = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .geom
                        .clone();
                    self.one_geom(elem, &mut g)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .geom = g;
                }
                "site" => {
                    let mut s = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .site
                        .clone();
                    self.one_site(elem, &mut s)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .site = s;
                }
                "camera" => {
                    let mut c = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .camera
                        .clone();
                    self.one_camera(elem, &mut c)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .camera = c;
                }
                "light" => {
                    let mut l = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .light
                        .clone();
                    self.one_light(elem, &mut l)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .light = l;
                }
                "pair" => {
                    let mut p = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .pair
                        .clone();
                    self.one_pair(elem, &mut p)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .pair = p;
                }
                "equality" => {
                    let mut eq = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .equality
                        .clone();
                    self.one_equality(elem, &mut eq)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .equality = eq;
                }
                "tendon" => {
                    let mut td = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .tendon
                        .clone();
                    self.one_tendon(elem, &mut td)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .tendon = td;
                }
                tag if find_key(ACTUATORTYPE_MAP, tag).is_some() => {
                    let mut act = self
                        .spec
                        .defaults
                        .find(&class_name)
                        .expect("class exists")
                        .actuator
                        .clone();
                    self.one_actuator(elem, &mut act, &class_name)?;
                    self.spec
                        .defaults
                        .find_mut(&class_name)
                        .expect("class")
                        .actuator = act;
                }
                _ => {}
            }
        }

        // Pass 2: nested `<default>` children (`xml_native_reader.cc:1468`).
        for &(elem, child_dir) in &children {
            if elem.tag == "default" {
                self.parse_default(elem, Some(&class_name), child_dir)?;
            }
        }

        Ok(())
    }

    fn get_class(&self, elem: &XmlElement) -> Result<Option<String>, XmlError> {
        let Some(name) = elem.attr("class") else {
            return Ok(None);
        };
        if self.spec.defaults.find(name).is_none() {
            return Err(XmlError::at_elem(
                elem,
                format!("unknown default class name '{name}'"),
            ));
        }
        Ok(Some(name.to_owned()))
    }

    fn get_childclass(&self, elem: &XmlElement) -> Result<Option<String>, XmlError> {
        let Some(name) = elem.attr("childclass") else {
            return Ok(None);
        };
        if self.spec.defaults.find(name).is_none() {
            return Err(XmlError::at_elem(elem, "unknown default childclass"));
        }
        Ok(Some(name.to_owned()))
    }

    // -------------------------------- Extension & Plugins ----------------------------------------

    fn read_plugin_configs(
        elem: &XmlElement,
        target: Option<&mut PluginSpec>,
    ) -> Result<(), XmlError> {
        let mut cfg = BTreeMap::new();
        for child in elem.child_elements() {
            if child.tag == "config" {
                let key = read_attr_str(child, "key", true)?
                    .expect("required")
                    .to_owned();
                if cfg.contains_key(&key) {
                    return Err(XmlError::at_elem(
                        child,
                        format!("duplicate config key: {key}"),
                    ));
                }
                let val = read_attr_str(child, "value", true)?
                    .expect("required")
                    .to_owned();
                cfg.insert(key, val);
            }
        }
        if target.is_none() && !cfg.is_empty() {
            return Err(XmlError::at_elem(
                elem,
                "plugin configuration attributes cannot be used in an element that references a predefined plugin instance",
            ));
        }
        if let Some(p) = target {
            p.config = cfg;
        }
        Ok(())
    }

    fn one_plugin(&mut self, elem: &XmlElement, plugin: &mut PluginSpec) -> Result<(), XmlError> {
        plugin.active = true;
        elem.attr("plugin")
            .unwrap_or("")
            .clone_into(&mut plugin.plugin_name);
        elem.attr("instance")
            .unwrap_or("")
            .clone_into(&mut plugin.name);
        plugin.info = format!("line {}", elem.line);
        if plugin.name.is_empty() {
            Self::read_plugin_configs(elem, Some(plugin))?;
            self.spec.plugins.push(plugin.clone());
        } else {
            Self::read_plugin_configs(elem, None)?;
            self.has_implicit_plugin_elem = true;
        }
        Ok(())
    }

    fn parse_extension(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        for elem in section.child_elements() {
            if elem.tag == "plugin" {
                let plugin_name = read_attr_str(elem, "plugin", true)?
                    .expect("required")
                    .to_owned();
                for child in elem.child_elements() {
                    if child.tag == "instance" {
                        if self.has_implicit_plugin_elem {
                            return Err(XmlError::at_elem(
                                child,
                                "explicit plugin instance must appear before implicit plugin elements",
                            ));
                        }
                        let inst_name = read_attr_str(child, "name", true)?
                            .expect("required")
                            .to_owned();
                        if inst_name.is_empty() {
                            return Err(XmlError::at_elem(
                                child,
                                "plugin instance must have a name",
                            ));
                        }
                        let mut p = PluginSpec {
                            name: inst_name,
                            plugin_name: plugin_name.clone(),
                            active: true,
                            config: BTreeMap::new(),
                            info: format!("line {}", elem.line),
                        };
                        Self::read_plugin_configs(child, Some(&mut p))?;
                        self.spec.plugins.push(p);
                    }
                }
            }
        }
        Ok(())
    }

    // -------------------------------- Custom -----------------------------------------------------

    fn parse_custom(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        for elem in section.child_elements() {
            match elem.tag.as_str() {
                "numeric" => {
                    let name = read_attr_str(elem, "name", true)?
                        .expect("required")
                        .to_owned();
                    let mut size = 0_i32;
                    let has_size = read_i32(elem, "size", &mut size, false)?;
                    if has_size && size < 1 {
                        return Err(XmlError::at_elem(
                            elem,
                            "custom field size must be positive",
                        ));
                    }
                    if has_size && size > K_MAX_NUMERIC_SIZE {
                        return Err(XmlError::at_elem(elem, "custom field size exceeds maximum"));
                    }
                    let maybe_data = read_vec_f64(elem, "data", false)?;
                    let len = maybe_data.as_ref().map_or(0, Vec::len) as i32;
                    if !has_size {
                        if len < 1 {
                            return Err(XmlError::at_elem(
                                elem,
                                "custom field size must be positive",
                            ));
                        }
                        if len > K_MAX_NUMERIC_SIZE {
                            return Err(XmlError::at_elem(
                                elem,
                                "custom field size exceeds maximum",
                            ));
                        }
                        size = len;
                    } else if len > size {
                        return Err(XmlError::at_elem(
                            elem,
                            "attribute 'data' has too much data",
                        ));
                    }
                    let mut data = vec![0.0_f64; size as usize];
                    if let Some(src) = maybe_data {
                        data[..src.len()].copy_from_slice(&src);
                    }
                    self.spec.numerics.push(NumericSpec {
                        name,
                        data,
                        size,
                        info: format!("line {}", elem.line),
                    });
                }
                "text" => {
                    let name = read_attr_str(elem, "name", true)?
                        .expect("required")
                        .to_owned();
                    let attr_val = elem.attr("data");
                    let cdatas = elem.cdata_sections();
                    if cdatas.len() > 1 {
                        return Err(XmlError::at_elem(
                            elem,
                            "text field cannot have multiple CDATA sections",
                        ));
                    }
                    if attr_val.is_some() && !cdatas.is_empty() {
                        return Err(XmlError::at_elem(
                            elem,
                            "text field data cannot be specified as both attribute and CDATA",
                        ));
                    }
                    let data = if let Some(v) = attr_val {
                        v.to_owned()
                    } else if let Some(&c) = cdatas.first() {
                        c.to_owned()
                    } else {
                        String::new()
                    };
                    if data.is_empty() {
                        return Err(XmlError::at_elem(elem, "text field cannot be empty"));
                    }
                    self.spec.texts.push(TextSpec {
                        name,
                        data,
                        info: format!("line {}", elem.line),
                    });
                }
                "tuple" => {
                    let name = read_attr_str(elem, "name", true)?
                        .expect("required")
                        .to_owned();
                    let mut objtype = Vec::new();
                    let mut objname_joined = String::new();
                    let mut objprm = Vec::new();
                    for child in elem.child_elements() {
                        if child.tag == "element" {
                            let obj_type_str =
                                read_attr_str(child, "objtype", true)?.expect("required");
                            let ot = objtype_from_str(obj_type_str);
                            if ot == ObjType::Unknown {
                                return Err(XmlError::at_elem(child, "unknown object type"));
                            }
                            let obj_name_str =
                                read_attr_str(child, "objname", true)?.expect("required");
                            let mut oprm = 0.0_f64;
                            read_f64(child, "prm", &mut oprm, false)?;
                            objtype.push(ot);
                            objname_joined.push(' ');
                            objname_joined.push_str(obj_name_str);
                            objprm.push(oprm);
                        }
                    }
                    // Match C++ `mjXReader::Custom` + `mjs_setStringVec`: split concatenated names
                    // on ASCII whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`, `'\x0b'`, `'\x0c'`).
                    let objname: Vec<String> = objname_joined
                        .split_ascii_whitespace()
                        .map(str::to_owned)
                        .collect();
                    self.spec.tuples.push(TupleSpec {
                        name,
                        objtype,
                        objname,
                        objprm,
                        info: format!("line {}", elem.line),
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }

    // -------------------------------- Asset Section ----------------------------------------------

    fn name_from_file(name: &mut String, file: &str) {
        if name.is_empty() && !file.is_empty() {
            let fp = FilePath::new(file);
            let stripped = FilePath::new(fp.strip_path()).strip_ext();
            *name = stripped;
        }
    }

    fn one_mesh(
        &mut self,
        elem: &XmlElement,
        mesh: &mut MeshSpec,
        inc_dir: Option<&str>,
    ) -> Result<(), XmlError> {
        if !self.reading_defaults {
            if let Some(v) = elem.attr("name") {
                v.clone_into(&mut mesh.name);
            }
            if let Some(v) = elem.attr("content_type") {
                v.clone_into(&mut mesh.content_type);
            }
            if let Some(v) = read_vec_f32(elem, "vertex", false)? {
                mesh.uservert = v;
            }
            if let Some(v) = read_vec_f32(elem, "normal", false)? {
                mesh.usernormal = v;
            }
            if let Some(v) = read_vec_f32(elem, "texcoord", false)? {
                mesh.usertexcoord = v;
            }
            if let Some(v) = read_vec_i32(elem, "face", false)? {
                mesh.userface = v;
            }
            if let Some(v) = read_vec_i32(elem, "facetexcoord", false)? {
                mesh.userfacetexcoord = v;
            }
            read_f64_slice(elem, "refpos", &mut mesh.refpos, false, true)?;
            read_f64_slice(elem, "refquat", &mut mesh.refquat, false, true)?;
            if let Some(b) = map_value(elem, "smoothnormal", BOOL_MAP, false)? {
                mesh.smoothnormal = b;
            }
            if let Some(v) = elem.attr("material") {
                v.clone_into(&mut mesh.material);
            }
            if let Some(file) =
                self.read_attr_file(elem, "file", &self.mesh_dir(), inc_dir, false)?
            {
                file.as_str().clone_into(&mut mesh.file);
            }
            Self::name_from_file(&mut mesh.name, &mesh.file);
        }

        read_f64_slice(elem, "scale", &mut mesh.scale, false, true)?;
        if let Some(inertia) = map_value(elem, "inertia", MESHINERTIA_MAP, false)? {
            mesh.inertia = inertia;
        }
        let mut mhv = mesh.maxhullvert;
        if read_i32(elem, "maxhullvert", &mut mhv, false)? {
            if mhv != -1 && mhv < 4 {
                return Err(XmlError::at_elem(elem, "maxhullvert must be larger than 3"));
            }
            mesh.maxhullvert = mhv;
        }

        if let Some(eplugin) = elem.first_child_named("plugin") {
            self.one_plugin(eplugin, &mut mesh.plugin)?;
        }

        if let Some(Some(builtin)) = map_value(elem, "builtin", MESHBUILTIN_MAP, false)? {
            let params = read_vec_f64(elem, "params", true)?.expect("required");
            mesh.builtin = Some((builtin, params));
        }

        mesh.info = format!("line {}", elem.line);
        Ok(())
    }

    fn one_skin(
        &self,
        elem: &XmlElement,
        skin: &mut SkinSpec,
        inc_dir: Option<&str>,
    ) -> Result<(), XmlError> {
        if !self.reading_defaults
            && let Some(v) = elem.attr("name")
        {
            v.clone_into(&mut skin.name);
        }
        if let Some(v) = elem.attr("material") {
            v.clone_into(&mut skin.material);
        }
        read_f32_slice(elem, "rgba", &mut skin.rgba, false, true)?;
        read_f32(elem, "inflate", &mut skin.inflate, false)?;
        if let Some(v) = read_vec_f32(elem, "vertex", false)? {
            skin.vert = v;
        }
        if let Some(v) = read_vec_f32(elem, "texcoord", false)? {
            skin.texcoord = v;
        }
        if let Some(v) = read_vec_i32(elem, "face", false)? {
            skin.face = v;
        }
        if let Some(file) = self.read_attr_file(elem, "file", &self.asset_dir(), inc_dir, false)? {
            file.as_str().clone_into(&mut skin.file);
        }
        Self::name_from_file(&mut skin.name, &skin.file);

        read_i32(elem, "group", &mut skin.group, false)?;
        if skin.group < 0 || skin.group >= MJ_NGROUP {
            return Err(XmlError::at_elem(
                elem,
                "skin group must be between 0 and 5",
            ));
        }

        for bone in elem.child_elements_named("bone") {
            let body = read_attr_str(bone, "body", true)?
                .expect("required")
                .to_owned();
            skin.bodyname.push(body);
            let mut bpos = [0.0_f32; 3];
            read_f32_slice(bone, "bindpos", &mut bpos, true, true)?;
            skin.bindpos.extend_from_slice(&bpos);
            let mut bquat = [0.0_f32; 4];
            read_f32_slice(bone, "bindquat", &mut bquat, true, true)?;
            skin.bindquat.extend_from_slice(&bquat);
            let vid = read_vec_i32(bone, "vertid", true)?.expect("required");
            let vw = read_vec_f32(bone, "vertweight", true)?.expect("required");
            skin.vertid.push(vid);
            skin.vertweight.push(vw);
        }
        skin.info = format!("line {}", elem.line);
        Ok(())
    }

    fn one_texture(
        &self,
        elem: &XmlElement,
        tex: &mut TextureSpec,
        inc_dir: Option<&str>,
    ) -> Result<(), XmlError> {
        let inherited_gridsize = tex.gridsize;
        if !self.reading_defaults {
            if let Some(v) = elem.attr("name") {
                v.clone_into(&mut tex.name);
            }
            if let Some(v) = elem.attr("content_type") {
                v.clone_into(&mut tex.content_type);
            }
        }
        if let Some(t) = map_value(elem, "type", TEXTURE_MAP, false)? {
            tex.kind = t;
        }
        if let Some(cs) = map_value(elem, "colorspace", COLORSPACE_MAP, false)? {
            tex.colorspace = cs;
        }
        read_i32_slice(elem, "gridsize", &mut tex.gridsize, false, true)?;
        if let Some(gl) = elem.attr("gridlayout") {
            if gl.len() > 12 {
                return Err(XmlError::at_elem(
                    elem,
                    "attribute 'gridlayout' may have at most 12 characters",
                ));
            }
            if gl.len() as i32 != tex.gridsize[0] * tex.gridsize[1] {
                return Err(XmlError::at_elem(
                    elem,
                    "gridlayout length must match gridsize",
                ));
            }
            tex.gridlayout = [0_u8; 12];
            tex.gridlayout[..gl.len()].copy_from_slice(gl.as_bytes());
        } else if elem.has_attr("gridsize") && tex.gridsize != inherited_gridsize {
            tex.gridlayout = *b"............";
        }
        if let Some(b) = map_value(elem, "builtin", BUILTIN_MAP, false)? {
            tex.builtin = b;
        }
        read_f64_slice(elem, "rgb1", &mut tex.rgb1, false, true)?;
        read_f64_slice(elem, "rgb2", &mut tex.rgb2, false, true)?;
        if let Some(m) = map_value(elem, "mark", MARK_MAP, false)? {
            tex.mark = m;
        }
        read_f64_slice(elem, "markrgb", &mut tex.markrgb, false, true)?;
        read_f64(elem, "random", &mut tex.random, false)?;
        read_i32(elem, "width", &mut tex.width, false)?;
        read_i32(elem, "height", &mut tex.height, false)?;
        if let Some(b) = map_value(elem, "hflip", BOOL_MAP, false)? {
            tex.hflip = b;
        }
        if let Some(b) = map_value(elem, "vflip", BOOL_MAP, false)? {
            tex.vflip = b;
        }
        read_i32(elem, "nchannel", &mut tex.nchannel, false)?;
        if let Some(e) = map_value(elem, "embed", EMBED_MAP, false)? {
            tex.embed = e;
        }

        if !self.reading_defaults {
            let tex_dir = self.texture_dir();
            if let Some(file) = self.read_attr_file(elem, "file", &tex_dir, inc_dir, false)? {
                file.as_str().clone_into(&mut tex.file);
            }
            Self::name_from_file(&mut tex.name, &tex.file);

            let mut any_cube = false;
            let mut cubes = vec![String::new(); 6];
            for (i, attr) in CUBE_FILE_ATTRS.iter().enumerate() {
                if let Some(f) = self.read_attr_file(elem, attr, &tex_dir, inc_dir, false)? {
                    f.as_str().clone_into(&mut cubes[i]);
                    any_cube = true;
                }
            }
            if any_cube {
                tex.cubefiles = cubes;
            }
        }
        tex.info = format!("line {}", elem.line);
        Ok(())
    }

    fn one_material(&self, elem: &XmlElement, mat: &mut MaterialSpec) -> Result<(), XmlError> {
        if !self.reading_defaults
            && let Some(v) = elem.attr("name")
        {
            v.clone_into(&mut mat.name);
        }
        read_f32_slice(elem, "texrepeat", &mut mat.texrepeat, false, true)?;
        if let Some(b) = map_value(elem, "texuniform", BOOL_MAP, false)? {
            mat.texuniform = b;
        }
        read_f32(elem, "emission", &mut mat.emission, false)?;
        read_f32(elem, "specular", &mut mat.specular, false)?;
        read_f32(elem, "shininess", &mut mat.shininess, false)?;
        read_f32(elem, "reflectance", &mut mat.reflectance, false)?;
        read_f32(elem, "metallic", &mut mat.metallic, false)?;
        read_f32(elem, "roughness", &mut mat.roughness, false)?;
        read_f32_slice(elem, "rgba", &mut mat.rgba, false, true)?;

        let mut tex_attr_found = false;
        if let Some(t) = elem.attr("texture") {
            t.clone_into(&mut mat.textures[TextureRole::Rgb as usize]);
            tex_attr_found = true;
        }
        for layer in elem.child_elements() {
            if tex_attr_found {
                return Err(XmlError::at_elem(
                    layer,
                    "A material with a texture attribute cannot have layer sub-elements",
                ));
            }
            let role = map_value(layer, "role", TEXROLE_MAP, true)?.expect("required");
            let tex = read_attr_str(layer, "texture", true)?.expect("required");
            tex.clone_into(&mut mat.textures[role as usize]);
        }
        mat.info = format!("line {}", elem.line);
        Ok(())
    }

    fn parse_asset(&mut self, section: &XmlElement, inc_dir: Option<&str>) -> Result<(), XmlError> {
        for (elem, child_dir) in section.child_elements_with_dir(inc_dir) {
            let class_name = self.get_class(elem)?.unwrap_or_else(|| "main".to_owned());
            match elem.tag.as_str() {
                "texture" => {
                    let mut tex = self.spec.default_texture(&class_name);
                    self.one_texture(elem, &mut tex, child_dir)?;
                    self.spec.textures.push(tex);
                }
                "material" => {
                    let mut mat = self.spec.default_material(&class_name);
                    self.one_material(elem, &mut mat)?;
                    self.spec.materials.push(mat);
                }
                "mesh" => {
                    let mut mesh = self.spec.default_mesh(&class_name);
                    self.one_mesh(elem, &mut mesh, child_dir)?;
                    self.spec.meshes.push(mesh);
                }
                "skin" => {
                    let mut skin = SkinSpec::default();
                    self.one_skin(elem, &mut skin, child_dir)?;
                    self.spec.skins.push(skin);
                }
                "hfield" => {
                    let mut hf = HFieldSpec {
                        info: format!("line {}", elem.line),
                        ..HFieldSpec::default()
                    };
                    if let Some(v) = elem.attr("name") {
                        v.clone_into(&mut hf.name);
                    }
                    if let Some(v) = elem.attr("content_type") {
                        v.clone_into(&mut hf.content_type);
                    }
                    read_i32(elem, "nrow", &mut hf.nrow, false)?;
                    read_i32(elem, "ncol", &mut hf.ncol, false)?;
                    read_f64_slice(elem, "size", &mut hf.size, true, true)?;
                    let file =
                        self.read_attr_file(elem, "file", &self.asset_dir(), child_dir, false)?;
                    if let Some(ref f) = file {
                        f.as_str().clone_into(&mut hf.file);
                    }
                    Self::name_from_file(&mut hf.name, &hf.file);

                    if file.is_none() && hf.nrow > 0 && hf.ncol > 0 {
                        let npix64 = i64::from(hf.nrow) * i64::from(hf.ncol);
                        if npix64 > i64::from(i32::MAX) {
                            return Err(XmlError::at_elem(elem, "hfield nrow*ncol overflows int"));
                        }
                        let npix = npix64 as usize;
                        if let Some(elev) = read_vec_f32(elem, "elevation", false)? {
                            if elev.len() != npix {
                                return Err(XmlError::at_elem(
                                    elem,
                                    "elevation data length must match nrow*ncol",
                                ));
                            }
                            // Flip rows vertically so XML text is top-to-bottom (`xml_native_reader.cc:1848`).
                            let nrow = hf.nrow as usize;
                            let ncol = hf.ncol as usize;
                            let mut flipped = vec![0.0_f32; npix];
                            for i in 0..nrow {
                                let flip = nrow - 1 - i;
                                flipped[flip * ncol..(flip + 1) * ncol]
                                    .copy_from_slice(&elev[i * ncol..(i + 1) * ncol]);
                            }
                            hf.userdata = flipped;
                        } else {
                            hf.userdata = vec![0.0_f32; npix];
                        }
                    }
                    self.spec.hfields.push(hf);
                }
                "model" => {
                    let rel_file = self
                        .read_attr_file(elem, "file", &self.modelfiledir, child_dir, true)?
                        .expect("required");
                    let full_path =
                        FilePath::combine(self.modelfiledir.as_str(), rel_file.as_str());
                    let mut child = crate::xml::parse_xml_file(full_path.as_str(), self.vfs)
                        .map_err(|e| {
                            XmlError::at_elem(
                                elem,
                                format!("could not parse model file with error: {e}"),
                            )
                        })?;
                    if let Some(name) = elem.attr("name") {
                        name.clone_into(&mut child.modelname);
                    }
                    let key = child.modelname.clone();
                    self.child_specs.insert(key, child);
                }
                _ => {}
            }
        }
        Ok(())
    }

    // -------------------------------- Contact, Deformable, Equality, Tendon ----------------------

    fn one_pair(&self, elem: &XmlElement, pair: &mut PairSpec) -> Result<(), XmlError> {
        if !self.reading_defaults {
            if let Some(v) = elem.attr("name") {
                v.clone_into(&mut pair.name);
            }
            if let Some(v) = elem.attr("geom1") {
                v.clone_into(&mut pair.geomname1);
            }
            if let Some(v) = elem.attr("geom2") {
                v.clone_into(&mut pair.geomname2);
            }
        }
        read_i32(elem, "condim", &mut pair.condim, false)?;
        read_f64_slice(elem, "friction", &mut pair.friction, false, false)?;
        read_real_slice(elem, "solref", &mut pair.solref, false, false)?;
        read_real_slice(
            elem,
            "solreffriction",
            &mut pair.solreffriction,
            false,
            false,
        )?;
        read_real_slice(elem, "solimp", &mut pair.solimp, false, false)?;
        read_f64(elem, "gap", &mut pair.gap, false)?;
        read_f64(elem, "margin", &mut pair.margin, false)?;
        read_f64(elem, "adhesion", &mut pair.adhesion, false)?;
        pair.info = format!("line {}", elem.line);
        Ok(())
    }

    fn parse_contact(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        for elem in section.child_elements() {
            let class_name = self.get_class(elem)?.unwrap_or_else(|| "main".to_owned());
            match elem.tag.as_str() {
                "pair" => {
                    let mut pair = self.spec.default_pair(&class_name);
                    self.one_pair(elem, &mut pair)?;
                    self.spec.pairs.push(pair);
                }
                "exclude" => {
                    let bodyname1 = read_attr_str(elem, "body1", true)?
                        .expect("required")
                        .to_owned();
                    let bodyname2 = read_attr_str(elem, "body2", true)?
                        .expect("required")
                        .to_owned();
                    self.spec.excludes.push(ExcludeSpec {
                        name: elem.attr("name").unwrap_or("").to_owned(),
                        bodyname1,
                        bodyname2,
                        info: format!("line {}", elem.line),
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn one_flex(&self, elem: &XmlElement, flex: &mut FlexSpec) -> Result<(), XmlError> {
        if !self.reading_defaults
            && let Some(v) = elem.attr("name")
        {
            v.clone_into(&mut flex.name);
        }
        read_i32(elem, "group", &mut flex.group, false)?;
        read_i32(elem, "dim", &mut flex.dim, false)?;
        read_f64(elem, "radius", &mut flex.radius, false)?;
        if let Some(mats) = read_attr_string_vec(elem, "material", false)? {
            flex.material = mats;
        }
        read_f32_slice(elem, "rgba", &mut flex.rgba, false, true)?;
        if let Some(b) = map_value(elem, "flatskin", BOOL_MAP, false)? {
            flex.flatskin = b;
        }
        if let Some(vb) = read_attr_string_vec(elem, "body", true)? {
            flex.vertbody = vb;
        }
        if let Some(v) = read_vec_f64(elem, "vertex", false)? {
            flex.vert = v;
        }
        if let Some(e) = read_vec_i32(elem, "element", true)? {
            flex.elem = e;
        }
        if let Some(tc) = read_vec_f32(elem, "texcoord", false)? {
            flex.texcoord = tc;
        }
        if let Some(etc) = read_vec_i32(elem, "elemtexcoord", false)? {
            flex.elemtexcoord = etc;
        }
        if let Some(nb) = read_attr_string_vec(elem, "node", false)? {
            flex.nodebody = nb;
        }
        if let Some(nc) = read_vec_f64(elem, "nodecoord", false)? {
            flex.node = nc;
        }
        flex.cellcount = [1, 1, 1];
        read_i32_slice(elem, "cellcount", &mut flex.cellcount, false, true)?;
        flex.order = 0;
        if let Some(dof) = map_value(elem, "dof", FDOF_MAP, false)? {
            flex.order = match dof {
                FlexcompDof::Quadratic => 2,
                FlexcompDof::Trilinear => 1,
                _ => 0,
            };
        }

        if let Some(cont) = elem.first_child_named("contact") {
            read_flex_contact_attrs(cont, flex)?;
        }
        if let Some(edge) = elem.first_child_named("edge") {
            read_f64(edge, "stiffness", &mut flex.edgestiffness, false)?;
            read_f64(edge, "damping", &mut flex.edgedamping, false)?;
        }
        if let Some(el) = elem.first_child_named("elasticity") {
            read_flex_elasticity_attrs(el, flex)?;
            if read_f64_slice(el, "yield", &mut flex.stressyield, false, false)? == 1 {
                let has_bend = (flex.dim == 1 || flex.dim == 2) && flex.nodebody.is_empty();
                flex.stressyield[1] = if has_bend { flex.stressyield[0] } else { 0.0 };
            }
        }
        flex.info = format!("line {}", elem.line);
        Ok(())
    }

    fn parse_deformable(
        &mut self,
        section: &XmlElement,
        inc_dir: Option<&str>,
    ) -> Result<(), XmlError> {
        for (elem, child_dir) in section.child_elements_with_dir(inc_dir) {
            match elem.tag.as_str() {
                "flex" => {
                    let mut flex = FlexSpec::default();
                    self.one_flex(elem, &mut flex)?;
                    self.spec.flexes.push(flex);
                }
                "skin" => {
                    let mut skin = SkinSpec::default();
                    self.one_skin(elem, &mut skin, child_dir)?;
                    self.spec.skins.push(skin);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn read_polycoef_attr(
        elem: &XmlElement,
        eq_data: &mut [f64; mujoco_types::MJ_NEQDATA],
    ) -> Result<(), XmlError> {
        #[cfg(feature = "extensions")]
        {
            let mut tmp = *eq_data;
            let n = read_f64_slice(
                elem,
                "polycoef",
                &mut tmp[..mujoco_types::MJ_EXT_MAX_POLYCOEF],
                false,
                false,
            )?;
            if n > mujoco_types::MJ_MAX_POLYCOEF {
                // Extended degree-5..10 polycoef: zero unused slots in `[n..11]` and mark
                // `data[11] = 1.0` so standard `data[10] = 1.0` (default weld `torquescale`) is
                // never mistaken for a degree-10 coefficient.
                eq_data[..n].copy_from_slice(&tmp[..n]);
                eq_data[n..mujoco_types::MJ_EXT_MAX_POLYCOEF].fill(0.0);
                eq_data[11] = 1.0;
            } else if n > 0 {
                eq_data[..n].copy_from_slice(&tmp[..n]);
                if eq_data[11] != 0.0 {
                    eq_data[mujoco_types::MJ_MAX_POLYCOEF..10].fill(0.0);
                    eq_data[10] = 1.0;
                    eq_data[11] = 0.0;
                }
            }
            Ok(())
        }
        #[cfg(not(feature = "extensions"))]
        {
            read_f64_slice(
                elem,
                "polycoef",
                &mut eq_data[..MJ_MAX_POLYCOEF],
                false,
                false,
            )?;
            Ok(())
        }
    }

    fn one_equality(&self, elem: &XmlElement, eq: &mut EqualitySpec) -> Result<(), XmlError> {
        if let Some(kind) = find_key(EQUALITY_MAP, &elem.tag) {
            eq.kind = kind;
        }
        if !self.reading_defaults
            && let Some(v) = elem.attr("name")
        {
            v.clone_into(&mut eq.name);
        }
        if let Some(b) = map_value(elem, "active", BOOL_MAP, false)? {
            eq.active = b;
        }
        read_real_slice(elem, "solref", &mut eq.solref, false, false)?;
        read_real_slice(elem, "solimp", &mut eq.solimp, false, false)?;

        if !self.reading_defaults {
            let mut name1 = String::new();
            let mut name2 = String::new();
            match eq.kind {
                EqualityType::Connect => {
                    let site1 = elem.attr("site1");
                    let site2 = elem.attr("site2");
                    let body1 = elem.attr("body1");
                    let body2 = elem.attr("body2");
                    let has_anchor =
                        read_f64_slice(elem, "anchor", &mut eq.data[..3], false, true)? > 0;
                    if let Some(b1) = body1
                        && has_anchor
                    {
                        b1.clone_into(&mut name1);
                        if let Some(b2) = body2 {
                            b2.clone_into(&mut name2);
                        }
                        eq.objtype = ObjType::Body;
                    } else {
                        site1
                            .ok_or_else(|| XmlError::at_elem(elem, "required attribute 'site1'"))?
                            .clone_into(&mut name1);
                        site2
                            .ok_or_else(|| XmlError::at_elem(elem, "required attribute 'site2'"))?
                            .clone_into(&mut name2);
                        eq.objtype = ObjType::Site;
                    }
                }
                EqualityType::Weld => {
                    let site1 = elem.attr("site1");
                    let site2 = elem.attr("site2");
                    let body1 = elem.attr("body1");
                    let body2 = elem.attr("body2");
                    let has_anchor =
                        read_f64_slice(elem, "anchor", &mut eq.data[..3], false, true)? > 0;
                    read_f64_slice(elem, "relpose", &mut eq.data[3..10], false, true)?;
                    if let Some(b1) = body1 {
                        b1.clone_into(&mut name1);
                        if let Some(b2) = body2 {
                            b2.clone_into(&mut name2);
                        }
                        eq.objtype = ObjType::Body;
                        if !has_anchor {
                            eq.data[0] = 0.0;
                            eq.data[1] = 0.0;
                            eq.data[2] = 0.0;
                        }
                    } else {
                        site1
                            .ok_or_else(|| XmlError::at_elem(elem, "required attribute 'site1'"))?
                            .clone_into(&mut name1);
                        site2
                            .ok_or_else(|| XmlError::at_elem(elem, "required attribute 'site2'"))?
                            .clone_into(&mut name2);
                        eq.objtype = ObjType::Site;
                    }
                    read_f64(elem, "torquescale", &mut eq.data[10], false)?;
                }
                EqualityType::Joint => {
                    read_attr_str(elem, "joint1", true)?
                        .expect("required")
                        .clone_into(&mut name1);
                    if let Some(j2) = elem.attr("joint2") {
                        j2.clone_into(&mut name2);
                    }
                    Self::read_polycoef_attr(elem, &mut eq.data)?;
                }
                EqualityType::Tendon => {
                    read_attr_str(elem, "tendon1", true)?
                        .expect("required")
                        .clone_into(&mut name1);
                    if let Some(t2) = elem.attr("tendon2") {
                        t2.clone_into(&mut name2);
                    }
                    Self::read_polycoef_attr(elem, &mut eq.data)?;
                }
                EqualityType::Flex => {
                    read_attr_str(elem, "flex", true)?
                        .expect("required")
                        .clone_into(&mut name1);
                }
                EqualityType::FlexStrain => {
                    read_attr_str(elem, "flex", true)?
                        .expect("required")
                        .clone_into(&mut name1);
                    read_f64_slice(elem, "cell", &mut eq.data[..3], false, true)?;
                }
                #[cfg(feature = "extensions")]
                EqualityType::Distance => {
                    read_attr_str(elem, "geom1", true)?
                        .expect("required")
                        .clone_into(&mut name1);
                    if let Some(g2) = elem.attr("geom2") {
                        g2.clone_into(&mut name2);
                    }
                    eq.objtype = ObjType::Geom;
                    read_f64(elem, "distance", &mut eq.data[0], false)?;
                }
                #[cfg(not(feature = "extensions"))]
                EqualityType::Distance => {
                    return Err(XmlError::at_elem(
                        elem,
                        "support for distance equality constraints was removed in MuJoCo 2.2.2",
                    ));
                }
                EqualityType::FlexVert => {
                    return Err(XmlError::at_elem(
                        elem,
                        "unrecognized equality constraint type",
                    ));
                }
            }
            eq.name1 = name1;
            if !name2.is_empty() {
                eq.name2 = name2;
            }
        }
        eq.info = format!("line {}", elem.line);
        Ok(())
    }

    fn parse_equality(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        for elem in section.child_elements() {
            let class_name = self.get_class(elem)?.unwrap_or_else(|| "main".to_owned());
            let mut eq = self.spec.default_equality(&class_name);
            self.one_equality(elem, &mut eq)?;
            self.spec.equalities.push(eq);
        }
        Ok(())
    }

    fn one_tendon(&self, elem: &XmlElement, tendon: &mut TendonSpec) -> Result<(), XmlError> {
        if !self.reading_defaults
            && let Some(v) = elem.attr("name")
        {
            v.clone_into(&mut tendon.name);
        }
        read_i32(elem, "group", &mut tendon.group, false)?;
        if let Some(v) = map_value(elem, "limited", LIMITED_MAP, false)? {
            tendon.limited = v;
        }
        if let Some(v) = map_value(elem, "actuatorfrclimited", LIMITED_MAP, false)? {
            tendon.actfrclimited = v;
        }
        read_f64_slice(elem, "range", &mut tendon.range, false, true)?;
        read_f64_slice(
            elem,
            "actuatorfrcrange",
            &mut tendon.actfrcrange,
            false,
            true,
        )?;
        read_real_slice(elem, "solreflimit", &mut tendon.solref_limit, false, false)?;
        read_real_slice(elem, "solimplimit", &mut tendon.solimp_limit, false, false)?;
        read_real_slice(
            elem,
            "solreffriction",
            &mut tendon.solref_friction,
            false,
            false,
        )?;
        read_real_slice(
            elem,
            "solimpfriction",
            &mut tendon.solimp_friction,
            false,
            false,
        )?;
        read_f64(elem, "frictionloss", &mut tendon.frictionloss, false)?;
        read_f64(elem, "springyield", &mut tendon.springyield, false)?;
        read_f64(elem, "width", &mut tendon.width, false)?;
        if let Some(v) = elem.attr("material") {
            v.clone_into(&mut tendon.material);
        }
        read_f64(elem, "margin", &mut tendon.margin, false)?;
        read_f64_slice(elem, "stiffness", &mut tendon.stiffness, false, false)?;
        read_f64_slice(elem, "damping", &mut tendon.damping, false, false)?;
        read_f64(elem, "armature", &mut tendon.armature, false)?;
        read_f32_slice(elem, "rgba", &mut tendon.rgba, false, true)?;
        if let Some(u) = read_vec_f64(elem, "user", false)? {
            tendon.userdata = u;
        }
        if read_f64_slice(elem, "springlength", &mut tendon.springlength, false, false)? == 1 {
            tendon.springlength[1] = tendon.springlength[0];
        }
        tendon.info = format!("line {}", elem.line);
        Ok(())
    }

    fn parse_tendon(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        for elem in section.child_elements() {
            let class_name = self.get_class(elem)?.unwrap_or_else(|| "main".to_owned());
            let mut tendon = self.spec.default_tendon(&class_name);
            self.one_tendon(elem, &mut tendon)?;
            for sub in elem.child_elements() {
                match sub.tag.as_str() {
                    "site" => {
                        let s = read_attr_str(sub, "site", true)?.expect("required");
                        tendon.wrap_site(s);
                    }
                    "geom" => {
                        let g = read_attr_str(sub, "geom", true)?.expect("required");
                        let ss = sub.attr("sidesite").unwrap_or("");
                        let mut turns = f64::NAN;
                        let has_turns = read_f64(sub, "turns", &mut turns, false)?;
                        tendon.wrap_geom(g, ss, has_turns.then_some(turns));
                    }
                    "pulley" => {
                        let mut div = 0.0_f64;
                        read_f64(sub, "divisor", &mut div, true)?;
                        tendon.wrap_pulley(div);
                    }
                    "joint" => {
                        let j = read_attr_str(sub, "joint", true)?.expect("required");
                        let mut coef = 0.0_f64;
                        read_f64(sub, "coef", &mut coef, true)?;
                        tendon.wrap_joint(j, coef);
                    }
                    _ => return Err(XmlError::at_elem(sub, "unknown wrap type")),
                }
                if let Some(last) = tendon.path.last_mut() {
                    last.info = format!("line {}", sub.line);
                }
            }
            self.spec.tendons.push(tendon);
        }
        Ok(())
    }

    // -------------------------------- Actuators (`xml_shortcut.cc`) ------------------------------

    fn one_actuator(
        &mut self,
        elem: &XmlElement,
        act: &mut ActuatorSpec,
        class_name: &str,
    ) -> Result<(), XmlError> {
        let inherited_gaintype = act.gaintype;
        let tag = elem.tag.as_str();

        // Common mechanical attributes across actuator elements.
        if !self.reading_defaults {
            if let Some(v) = elem.attr("name") {
                v.clone_into(&mut act.name);
            }
            read_f64_slice(elem, "lengthrange", &mut act.lengthrange, false, true)?;
        }
        read_i32(elem, "group", &mut act.group, false)?;
        read_i32(elem, "nsample", &mut act.nsample, false)?;
        if let Some(v) = map_value(elem, "interp", INTERP_MAP, false)? {
            act.interp = v;
        }
        read_f64(elem, "delay", &mut act.delay, false)?;
        read_f64_slice(elem, "ctrlrange", &mut act.ctrlrange, false, true)?;
        if let Some(u) = read_vec_f64(elem, "user", false)? {
            act.userdata = u;
        }
        if let Some(v) = map_value(elem, "ctrllimited", LIMITED_MAP, false)? {
            act.ctrllimited = v;
        }
        if let Some(v) = map_value(elem, "forcelimited", LIMITED_MAP, false)? {
            act.forcelimited = v;
        }
        if let Some(v) = map_value(elem, "actlimited", LIMITED_MAP, false)? {
            act.actlimited = v;
        }
        read_f64_slice(elem, "forcerange", &mut act.forcerange, false, true)?;
        read_f64_slice(elem, "actrange", &mut act.actrange, false, true)?;
        read_f64_slice(elem, "gear", &mut act.gear, false, false)?;
        read_f64_slice(elem, "damping", &mut act.damping, false, false)?;
        read_f64(elem, "armature", &mut act.armature, false)?;
        read_f64_slice(elem, "velrange", &mut act.velrange, false, true)?;
        read_f64_slice(elem, "ffrange", &mut act.ffrange, false, true)?;

        if tag == "general" || tag == "plugin" {
            read_i32(elem, "actdim", &mut act.actdim, false)?;
            read_f64(elem, "inheritrange", &mut act.inheritrange, false)?;
            if let Some(v) = map_value(elem, "dyntype", DYN_MAP, false)? {
                act.dyntype = v;
            }
            if let Some(v) = map_value(elem, "gaintype", GAIN_MAP, false)? {
                act.gaintype = v;
            }
            if let Some(v) = map_value(elem, "biastype", BIAS_MAP, false)? {
                act.biastype = v;
            }
            read_f64_slice(elem, "dynprm", &mut act.dynprm, false, false)?;
            read_f64_slice(elem, "gainprm", &mut act.gainprm, false, false)?;
            read_f64_slice(elem, "biasprm", &mut act.biasprm, false, false)?;
            if let Some(b) = map_value(elem, "actearly", BOOL_MAP, false)? {
                act.actearly = b;
            }
        }

        // Transmission target (`xml_native_reader.cc:1061-1093`).
        for (attr, trn) in [
            ("joint", TrnType::Joint),
            ("jointinparent", TrnType::JointInParent),
            ("tendon", TrnType::Tendon),
            ("cranksite", TrnType::SliderCrank),
            ("site", TrnType::Site),
            ("body", TrnType::Body),
        ] {
            if let Some(target) = elem.attr(attr) {
                target.clone_into(&mut act.target);
                act.trntype = trn;
            }
        }
        let r1 = read_f64(elem, "cranklength", &mut act.cranklength, false)?;
        let r2 = if let Some(ss) = elem.attr("slidersite") {
            ss.clone_into(&mut act.slidersite);
            true
        } else {
            false
        };
        if (r1 || r2) && !matches!(act.trntype, TrnType::SliderCrank | TrnType::Undefined) {
            return Err(XmlError::at_elem(
                elem,
                "cranklength and slidersite can only be used in slidercrank transmission",
            ));
        }
        let r3 = if let Some(rs) = elem.attr("refsite") {
            rs.clone_into(&mut act.refsite);
            true
        } else {
            false
        };
        if r3 && !matches!(act.trntype, TrnType::Site | TrnType::Undefined) {
            return Err(XmlError::at_elem(
                elem,
                "refsite can only be used with site transmission",
            ));
        }

        if tag == "general" {
            if act.gaintype != inherited_gaintype {
                act.ctrlspec = 0;
            }
            read_input_spec(elem, &mut act.ctrlspec)?;
            act.kind = ActuatorKind::General;
        } else if tag == "plugin" {
            self.one_plugin(elem, &mut act.plugin)?;
            act.kind = ActuatorKind::General;
        } else if let Some(act_kind) = find_key(ACTUATORTYPE_MAP, tag) {
            let def = self.spec.defaults.find(class_name);
            let mut s = if let Some(src) = shortcut_source(act, def, &self.spec.defaults, act_kind)
            {
                ShortcutParams::from_actuator(src, act_kind)
            } else {
                ShortcutParams::defaults_for(act_kind)
            };

            let has_kv = read_f64(elem, "kv", &mut s.kv, false)?;
            let has_dr = read_f64(elem, "dampratio", &mut s.dampratio, false)?;
            if has_kv || has_dr {
                s.has_kv = has_kv;
                s.has_dampratio = has_dr;
            }

            let sync_inheritrange = |s: &mut ShortcutParams,
                                     has_inherit: bool,
                                     has_range: bool,
                                     range: &mut [f64; 2]| {
                if has_range && !has_inherit {
                    s.inheritrange = 0.0;
                } else if has_inherit && s.inheritrange > 0.0 && !has_range {
                    *range = [0.0, 0.0];
                }
            };

            match act_kind {
                ActuatorKind::Position => {
                    read_f64(elem, "kp", &mut s.kp, false)?;
                    let has_inherit = read_f64(elem, "inheritrange", &mut s.inheritrange, false)?;
                    let has_range = elem.has_attr("ctrlrange");
                    sync_inheritrange(&mut s, has_inherit, has_range, &mut act.ctrlrange);
                    if read_f64(elem, "timeconst", &mut s.timeconst[0], false)? {
                        s.has_timeconst = true;
                    }
                }
                ActuatorKind::IntVelocity => {
                    read_f64(elem, "kp", &mut s.kp, false)?;
                    let has_inherit = read_f64(elem, "inheritrange", &mut s.inheritrange, false)?;
                    let has_range = elem.has_attr("actrange");
                    sync_inheritrange(&mut s, has_inherit, has_range, &mut act.actrange);
                    if read_f64(elem, "timeconst", &mut s.timeconst[0], false)? {
                        s.has_timeconst = true;
                    }
                }
                ActuatorKind::Orientation => {
                    read_f64(elem, "kp", &mut s.kp, false)?;
                    read_input_spec(elem, &mut s.ctrlspec)?;
                }
                ActuatorKind::Pid => {
                    read_f64(elem, "kp", &mut s.kp, false)?;
                    read_f64(elem, "ki", &mut s.ki, false)?;
                    read_f64(elem, "imax", &mut s.imax, false)?;
                    read_f64(elem, "slewmax", &mut s.slewmax, false)?;
                    let has_inherit = read_f64(elem, "inheritrange", &mut s.inheritrange, false)?;
                    read_input_spec(elem, &mut s.ctrlspec)?;
                    let has_posrange =
                        read_f64_slice(elem, "posrange", &mut act.ctrlrange, false, true)? > 0
                            || elem.has_attr("ctrlrange");
                    sync_inheritrange(&mut s, has_inherit, has_posrange, &mut act.ctrlrange);
                }
                ActuatorKind::Cylinder => {
                    read_f64(elem, "timeconst", &mut s.timeconst[0], false)?;
                    read_f64_slice(elem, "bias", &mut s.bias, false, true)?;
                    read_f64(elem, "area", &mut s.area, false)?;
                    read_f64(elem, "diameter", &mut s.diameter, false)?;
                }
                ActuatorKind::Muscle => {
                    read_f64_slice(elem, "timeconst", &mut s.timeconst, false, true)?;
                    read_f64(elem, "tausmooth", &mut s.tausmooth, false)?;
                    read_f64_slice(elem, "range", &mut s.range, false, true)?;
                    read_f64(elem, "force", &mut s.force, false)?;
                    read_f64(elem, "scale", &mut s.scale, false)?;
                    read_f64(elem, "lmin", &mut s.lmin, false)?;
                    read_f64(elem, "lmax", &mut s.lmax, false)?;
                    read_f64(elem, "vmax", &mut s.vmax, false)?;
                    read_f64(elem, "fpmax", &mut s.fpmax, false)?;
                    read_f64(elem, "fvmax", &mut s.fvmax, false)?;
                }
                ActuatorKind::Adhesion => {
                    read_f64(elem, "gain", &mut s.gain, false)?;
                }
                ActuatorKind::DcMotor => {
                    read_f64_slice(elem, "motorconst", &mut s.motorconst, false, false)?;
                    read_f64(elem, "resistance", &mut s.resistance, false)?;
                    read_f64_slice(elem, "nominal", &mut s.nominal, false, false)?;
                    if read_f64_slice(elem, "saturation", &mut s.saturation, false, false)? > 0 {
                        act.forcelimited = crate::spec::Limited::Auto;
                        act.forcerange = [0.0, 0.0];
                    }
                    if read_f64_slice(elem, "inductance", &mut s.inductance, false, false)? == 1 {
                        s.inductance[1] = 0.0;
                    }
                    read_f64_slice(elem, "cogging", &mut s.cogging, false, false)?;
                    read_f64_slice(elem, "controller", &mut s.controller, false, false)?;
                    read_f64_slice(elem, "thermal", &mut s.thermal, false, false)?;
                    read_f64_slice(elem, "lugre", &mut s.lugre, false, false)?;
                    read_input_spec(elem, &mut s.ctrlspec)?;
                }
                ActuatorKind::Motor
                | ActuatorKind::Velocity
                | ActuatorKind::Damper
                | ActuatorKind::General => {}
            }

            s.apply_to(act, act_kind)
                .map_err(|msg| XmlError::at_elem(elem, msg))?;
        } else {
            return Err(XmlError::at_elem(
                elem,
                format!("unrecognized actuator type: {tag}"),
            ));
        }

        act.info = format!("line {}", elem.line);
        Ok(())
    }

    fn parse_actuator(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        for elem in section.child_elements() {
            let class_name = self.get_class(elem)?.unwrap_or_else(|| "main".to_owned());
            let mut act = self.spec.default_actuator(&class_name);
            self.one_actuator(elem, &mut act, &class_name)?;
            self.spec.actuators.push(act);
        }
        Ok(())
    }

    // -------------------------------- Sensors (`xml_native_reader.cc:2456`) ----------------------

    fn parse_sensor(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        for elem in section.child_elements() {
            let mut sensor = SensorSpec::default();
            if let Some(v) = elem.attr("name") {
                v.clone_into(&mut sensor.name);
            }
            read_i32(elem, "nsample", &mut sensor.nsample, false)?;
            if let Some(v) = map_value(elem, "interp", INTERP_MAP, false)? {
                sensor.interp = v;
            }
            read_f64(elem, "delay", &mut sensor.delay, false)?;
            read_f64_slice(elem, "interval", &mut sensor.interval, false, false)?;
            read_f64(elem, "cutoff", &mut sensor.cutoff, false)?;
            read_f64(elem, "noise", &mut sensor.noise, false)?;
            if let Some(u) = read_vec_f64(elem, "user", false)? {
                sensor.userdata = u;
            }

            let tag = elem.tag.as_str();
            if let Some(desc) = SIMPLE_SENSORS.iter().find(|d| d.tag == tag) {
                sensor.kind = desc.kind;
                sensor.objtype = desc.objtype;
                if let Some(attr) = desc.target_attr {
                    read_attr_str(elem, attr, true)?
                        .expect("required")
                        .clone_into(&mut sensor.objname);
                }
                if desc.is_camproj {
                    sensor.reftype = ObjType::Camera;
                    read_attr_str(elem, "camera", true)?
                        .expect("required")
                        .clone_into(&mut sensor.refname);
                } else if desc.is_insidesite {
                    sensor.reftype = ObjType::Site;
                    read_attr_str(elem, "site", true)?
                        .expect("required")
                        .clone_into(&mut sensor.refname);
                    sensor.objtype =
                        map_value(elem, "objtype", FRAMEOBJ_MAP, true)?.expect("required");
                    read_attr_str(elem, "objname", true)?
                        .expect("required")
                        .clone_into(&mut sensor.objname);
                    if let Some(enc) = map_value(elem, "enclosed", BOOL_MAP, false)? {
                        sensor.intprm[0] = i32::from(enc);
                    }
                } else if desc.frame_obj {
                    sensor.objtype =
                        map_value(elem, "objtype", FRAMEOBJ_MAP, true)?.expect("required");
                    read_attr_str(elem, "objname", true)?
                        .expect("required")
                        .clone_into(&mut sensor.objname);
                    if desc.has_ref {
                        if let Some(rt) = map_value(elem, "reftype", FRAMEOBJ_MAP, false)? {
                            sensor.reftype = rt;
                        }
                        if let Some(rn) = elem.attr("refname") {
                            rn.clone_into(&mut sensor.refname);
                        }
                    }
                }
            } else if tag == "rangefinder" {
                sensor.kind = SensorType::Rangefinder;
                if let Some(s) = elem.attr("site") {
                    sensor.objtype = ObjType::Site;
                    s.clone_into(&mut sensor.objname);
                } else if let Some(c) = elem.attr("camera") {
                    sensor.objtype = ObjType::Camera;
                    c.clone_into(&mut sensor.objname);
                }
                sensor.intprm[0] = read_ordered_mask(elem, RAYDATA_MAP, 0)?;
            } else if matches!(tag, "distance" | "normal" | "fromto") {
                if let Some(v) = elem.attr("body1") {
                    sensor.objtype = ObjType::Body;
                    v.clone_into(&mut sensor.objname);
                } else if let Some(v) = elem.attr("site1") {
                    sensor.objtype = ObjType::Site;
                    v.clone_into(&mut sensor.objname);
                } else if let Some(v) = elem.attr("geom1") {
                    sensor.objtype = ObjType::Geom;
                    v.clone_into(&mut sensor.objname);
                }
                if let Some(v) = elem.attr("body2") {
                    sensor.reftype = ObjType::Body;
                    v.clone_into(&mut sensor.refname);
                } else if let Some(v) = elem.attr("site2") {
                    sensor.reftype = ObjType::Site;
                    v.clone_into(&mut sensor.refname);
                } else if let Some(v) = elem.attr("geom2") {
                    sensor.reftype = ObjType::Geom;
                    v.clone_into(&mut sensor.refname);
                }
                sensor.kind = match tag {
                    "distance" => SensorType::GeomDist,
                    "normal" => SensorType::GeomNormal,
                    _ => SensorType::GeomFromTo,
                };
            } else if tag == "contact" {
                sensor.kind = SensorType::Contact;
                if let Some(v) = elem.attr("site") {
                    sensor.objtype = ObjType::Site;
                    v.clone_into(&mut sensor.objname);
                } else if let Some(v) = elem.attr("body1") {
                    sensor.objtype = ObjType::Body;
                    v.clone_into(&mut sensor.objname);
                } else if let Some(v) = elem.attr("subtree1") {
                    sensor.objtype = ObjType::XBody;
                    v.clone_into(&mut sensor.objname);
                } else if let Some(v) = elem.attr("geom1") {
                    sensor.objtype = ObjType::Geom;
                    v.clone_into(&mut sensor.objname);
                } else {
                    sensor.objtype = ObjType::Unknown;
                }

                if let Some(v) = elem.attr("body2") {
                    sensor.reftype = ObjType::Body;
                    v.clone_into(&mut sensor.refname);
                } else if let Some(v) = elem.attr("subtree2") {
                    sensor.reftype = ObjType::XBody;
                    v.clone_into(&mut sensor.refname);
                } else if let Some(v) = elem.attr("geom2") {
                    sensor.reftype = ObjType::Geom;
                    v.clone_into(&mut sensor.refname);
                } else {
                    sensor.reftype = ObjType::Unknown;
                }

                sensor.intprm[0] = read_ordered_mask(elem, CONDATA_MAP, 0)?;
                sensor.intprm[1] = map_value(elem, "reduce", REDUCE_MAP, false)?.unwrap_or(0);
                sensor.intprm[2] = 1;
                read_i32(elem, "num", &mut sensor.intprm[2], false)?;
                if sensor.intprm[2] <= 0 {
                    return Err(XmlError::at_elem(elem, "'num' must be positive in sensor"));
                }
            } else if tag == "user" {
                sensor.kind = SensorType::User;
                if let Some(v) = elem.attr("objname") {
                    v.clone_into(&mut sensor.objname);
                }
                // `D-USER-SENSOR-OBJTYPE`: reject unknown objtype keywords instead of silently
                // mapping to `ObjType::Unknown`.
                if let Some(ot_str) = elem.attr("objtype") {
                    let ot = objtype_from_str(ot_str);
                    if ot == ObjType::Unknown {
                        return Err(XmlError::at_elem(
                            elem,
                            format!("unknown object type: '{ot_str}'"),
                        ));
                    }
                    sensor.objtype = ot;
                }
                read_i32(elem, "dim", &mut sensor.dim, true)?;
                if let Some(st) = map_value(elem, "needstage", STAGE_MAP, false)? {
                    sensor.needstage = st;
                }
                if let Some(dt) = map_value(elem, "datatype", DATATYPE_MAP, false)? {
                    sensor.datatype = dt;
                }
            } else if tag == "tactile" {
                sensor.kind = SensorType::Tactile;
                sensor.reftype = ObjType::Geom;
                read_attr_str(elem, "geom", true)?
                    .expect("required")
                    .clone_into(&mut sensor.refname);
                sensor.objtype = ObjType::Mesh;
                read_attr_str(elem, "mesh", true)?
                    .expect("required")
                    .clone_into(&mut sensor.objname);
            } else if tag == "plugin" {
                sensor.kind = SensorType::Plugin;
                self.one_plugin(elem, &mut sensor.plugin)?;
                if let Some(ot_str) = elem.attr("objtype") {
                    let ot = objtype_from_str(ot_str);
                    if ot == ObjType::Unknown {
                        return Err(XmlError::at_elem(
                            elem,
                            format!("unknown object type: '{ot_str}'"),
                        ));
                    }
                    sensor.objtype = ot;
                }
                if let Some(v) = elem.attr("objname") {
                    v.clone_into(&mut sensor.objname);
                }
                if sensor.objtype != ObjType::Unknown && sensor.objname.is_empty() {
                    return Err(XmlError::at_elem(
                        elem,
                        "objtype is specified but objname is not",
                    ));
                }
                if sensor.objtype == ObjType::Unknown && !sensor.objname.is_empty() {
                    return Err(XmlError::at_elem(
                        elem,
                        "objname is specified but objtype is not",
                    ));
                }
                if let Some(rt_str) = elem.attr("reftype") {
                    let rt = objtype_from_str(rt_str);
                    if rt == ObjType::Unknown {
                        return Err(XmlError::at_elem(
                            elem,
                            format!("unknown object type: '{rt_str}'"),
                        ));
                    }
                    sensor.reftype = rt;
                }
                if let Some(v) = elem.attr("refname") {
                    v.clone_into(&mut sensor.refname);
                }
                if sensor.reftype != ObjType::Unknown && sensor.refname.is_empty() {
                    return Err(XmlError::at_elem(
                        elem,
                        "reftype is specified but refname is not",
                    ));
                }
                if sensor.reftype == ObjType::Unknown && !sensor.refname.is_empty() {
                    return Err(XmlError::at_elem(
                        elem,
                        "refname is specified but reftype is not",
                    ));
                }
            }

            sensor.info = format!("line {}", elem.line);
            self.spec.sensors.push(sensor);
        }
        Ok(())
    }

    // -------------------------------- Tree Elements & Worldbody ----------------------------------

    fn one_joint(&self, elem: &XmlElement, joint: &mut JointSpec) -> Result<(), XmlError> {
        if !self.reading_defaults
            && let Some(v) = elem.attr("name")
        {
            v.clone_into(&mut joint.name);
        }
        if let Some(k) = map_value(elem, "type", JOINTTYPE_MAP, false)? {
            joint.kind = k;
        }
        read_i32(elem, "group", &mut joint.group, false)?;
        read_f64_slice(elem, "pos", &mut joint.pos, false, true)?;
        read_f64_slice(elem, "axis", &mut joint.axis, false, true)?;
        read_f64_slice(elem, "springdamper", &mut joint.springdamper, false, true)?;
        if let Some(v) = map_value(elem, "limited", LIMITED_MAP, false)? {
            joint.limited = v;
        }
        if let Some(v) = map_value(elem, "actuatorfrclimited", LIMITED_MAP, false)? {
            joint.actfrclimited = v;
        }
        read_real_slice(elem, "solreflimit", &mut joint.solref_limit, false, false)?;
        read_real_slice(elem, "solimplimit", &mut joint.solimp_limit, false, false)?;
        read_real_slice(
            elem,
            "solreffriction",
            &mut joint.solref_friction,
            false,
            false,
        )?;
        read_real_slice(
            elem,
            "solimpfriction",
            &mut joint.solimp_friction,
            false,
            false,
        )?;
        read_f64_slice(elem, "stiffness", &mut joint.stiffness, false, false)?;
        read_f64_slice(elem, "range", &mut joint.range, false, true)?;
        read_f64_slice(
            elem,
            "actuatorfrcrange",
            &mut joint.actfrcrange,
            false,
            true,
        )?;
        if let Some(b) = map_value(elem, "actuatorgravcomp", BOOL_MAP, false)? {
            joint.actgravcomp = b;
        }
        read_f64(elem, "margin", &mut joint.margin, false)?;
        read_f64(elem, "ref", &mut joint.ref_val, false)?;
        read_f64(elem, "springref", &mut joint.springref, false)?;
        read_f64(elem, "springyield", &mut joint.springyield, false)?;
        read_f64(elem, "armature", &mut joint.armature, false)?;
        read_f64_slice(elem, "damping", &mut joint.damping, false, false)?;
        read_f64(elem, "frictionloss", &mut joint.frictionloss, false)?;
        if let Some(u) = read_vec_f64(elem, "user", false)? {
            joint.userdata = u;
        }
        joint.info = format!("line {}", elem.line);
        Ok(())
    }

    fn one_geom(&mut self, elem: &XmlElement, geom: &mut GeomSpec) -> Result<(), XmlError> {
        if !self.reading_defaults
            && let Some(v) = elem.attr("name")
        {
            v.clone_into(&mut geom.name);
        }
        if let Some(k) = map_value(elem, "type", GEOMTYPE_MAP, false)? {
            geom.kind = k;
        }
        read_i32(elem, "contype", &mut geom.contype, false)?;
        read_i32(elem, "conaffinity", &mut geom.conaffinity, false)?;
        read_i32(elem, "condim", &mut geom.condim, false)?;
        read_i32(elem, "group", &mut geom.group, false)?;
        read_i32(elem, "priority", &mut geom.priority, false)?;
        read_f64_slice(elem, "size", &mut geom.size, false, false)?;
        if let Some(v) = elem.attr("material") {
            v.clone_into(&mut geom.material);
        }
        read_f64_slice(elem, "friction", &mut geom.friction, false, false)?;
        read_f64(elem, "mass", &mut geom.mass, false)?;
        read_f64(elem, "density", &mut geom.density, false)?;
        if let Some(shell) = map_value(elem, "shellinertia", BOOL_MAP, false)? {
            geom.typeinertia = if shell {
                GeomInertia::Shell
            } else {
                GeomInertia::Volume
            };
        }
        read_real_slice(elem, "solref", &mut geom.solref, false, false)?;
        read_real_slice(elem, "solimp", &mut geom.solimp, false, false)?;
        read_f64(elem, "margin", &mut geom.margin, false)?;
        read_f64(elem, "gap", &mut geom.gap, false)?;
        read_f64_slice(elem, "surfacevel", &mut geom.surfacevel, false, false)?;
        read_f64(elem, "adhesion", &mut geom.adhesion, false)?;
        read_f64_slice(elem, "fromto", &mut geom.fromto, false, true)?;
        read_f64_slice(elem, "pos", &mut geom.pos, false, true)?;
        if let Some(v) = elem.attr("hfield") {
            v.clone_into(&mut geom.hfieldname);
        }
        if let Some(v) = elem.attr("mesh") {
            v.clone_into(&mut geom.meshname);
        }
        read_f64(elem, "fitscale", &mut geom.fitscale, false)?;
        read_f32_slice(elem, "rgba", &mut geom.rgba, false, true)?;
        if let Some(b) = map_value(elem, "castshadow", BOOL_MAP, false)? {
            geom.castshadow = b;
        }
        if let Some(ellip) = map_value(elem, "fluidshape", FLUIDSHAPE_MAP, false)? {
            geom.fluid_ellipsoid = if ellip { 1.0 as Real } else { 0.0 as Real };
        }
        read_real_slice(elem, "fluidcoef", &mut geom.fluid_coefs, false, false)?;
        if let Some(u) = read_vec_f64(elem, "user", false)? {
            geom.userdata = u;
        }
        read_quat(elem, "quat", &mut geom.quat)?;
        read_alternative(elem, &mut geom.alt)?;
        if let Some(eplugin) = elem.first_child_named("plugin") {
            self.one_plugin(eplugin, &mut geom.plugin)?;
        }
        geom.info = format!("line {}", elem.line);
        Ok(())
    }

    fn one_site(&self, elem: &XmlElement, site: &mut SiteSpec) -> Result<(), XmlError> {
        if !self.reading_defaults
            && let Some(v) = elem.attr("name")
        {
            v.clone_into(&mut site.name);
        }
        if let Some(k) = map_value(elem, "type", GEOMTYPE_MAP, false)? {
            site.kind = k;
        }
        read_i32(elem, "group", &mut site.group, false)?;
        read_f64_slice(elem, "pos", &mut site.pos, false, true)?;
        if let Some(v) = elem.attr("material") {
            v.clone_into(&mut site.material);
        }
        if let Some(v) = elem.attr("mesh") {
            v.clone_into(&mut site.meshname);
        }
        read_f64_slice(elem, "size", &mut site.size, false, false)?;
        read_f64_slice(elem, "fromto", &mut site.fromto, false, true)?;
        read_f32_slice(elem, "rgba", &mut site.rgba, false, true)?;
        if let Some(u) = read_vec_f64(elem, "user", false)? {
            site.userdata = u;
        }
        read_quat(elem, "quat", &mut site.quat)?;
        read_alternative(elem, &mut site.alt)?;
        site.info = format!("line {}", elem.line);
        Ok(())
    }

    fn one_camera(&self, elem: &XmlElement, cam: &mut CameraSpec) -> Result<(), XmlError> {
        if !self.reading_defaults {
            if let Some(v) = elem.attr("name") {
                v.clone_into(&mut cam.name);
            }
            if let Some(v) = elem.attr("target") {
                v.clone_into(&mut cam.targetbody);
            }
        }
        if let Some(p) = map_value(elem, "projection", PROJECTION_MAP, false)? {
            cam.proj = p;
        }
        read_f64(elem, "fovy", &mut cam.fovy, false)?;
        read_f64(elem, "ipd", &mut cam.ipd, false)?;
        read_i32_slice(elem, "resolution", &mut cam.resolution, false, true)?;
        let out_bits = map_values(elem, "output", CAMOUT_MAP, false)?;
        if !out_bits.is_empty() {
            cam.output = out_bits.into_iter().fold(0, |acc, b| acc | b);
        }
        read_f64_slice(elem, "pos", &mut cam.pos, false, true)?;
        if let Some(m) = map_value(elem, "mode", CAMLIGHT_MAP, false)? {
            cam.mode = m;
        }
        read_f32_slice(elem, "focal", &mut cam.focal_length, false, true)?;
        read_f32_slice(elem, "focalpixel", &mut cam.focal_pixel, false, true)?;
        read_f32_slice(elem, "principal", &mut cam.principal_length, false, true)?;
        read_f32_slice(
            elem,
            "principalpixel",
            &mut cam.principal_pixel,
            false,
            true,
        )?;
        read_f32_slice(elem, "sensorsize", &mut cam.sensor_size, false, true)?;
        read_f32_slice(elem, "distortion", &mut cam.distortion, false, false)?;
        if let Some(u) = read_vec_f64(elem, "user", false)? {
            cam.userdata = u;
        }
        read_quat(elem, "quat", &mut cam.quat)?;
        read_alternative(elem, &mut cam.alt)?;
        cam.info = format!("line {}", elem.line);
        Ok(())
    }

    fn one_light(&self, elem: &XmlElement, light: &mut LightSpec) -> Result<(), XmlError> {
        if !self.reading_defaults {
            if let Some(v) = elem.attr("name") {
                v.clone_into(&mut light.name);
            }
            if let Some(v) = elem.attr("target") {
                v.clone_into(&mut light.targetbody);
            }
            if let Some(v) = elem.attr("texture") {
                v.clone_into(&mut light.texture);
            }
        }
        if let Some(b) = map_value(elem, "castshadow", BOOL_MAP, false)? {
            light.castshadow = b;
        }
        if let Some(b) = map_value(elem, "active", BOOL_MAP, false)? {
            light.active = b;
        }
        read_f64_slice(elem, "pos", &mut light.pos, false, true)?;
        read_f64_slice(elem, "dir", &mut light.dir, false, true)?;
        read_f32(elem, "bulbradius", &mut light.bulbradius, false)?;
        read_f32(elem, "intensity", &mut light.intensity, false)?;
        read_f32(elem, "range", &mut light.range, false)?;
        read_f32_slice(elem, "attenuation", &mut light.attenuation, false, true)?;
        read_f32(elem, "cutoff", &mut light.cutoff, false)?;
        read_f32(elem, "softness", &mut light.softness, false)?;
        read_f32(elem, "exponent", &mut light.exponent, false)?;
        read_f32_slice(elem, "ambient", &mut light.ambient, false, true)?;
        read_f32_slice(elem, "diffuse", &mut light.diffuse, false, true)?;
        read_f32_slice(elem, "specular", &mut light.specular, false, true)?;
        if let Some(m) = map_value(elem, "mode", CAMLIGHT_MAP, false)? {
            light.mode = m;
        }
        if let Some(dir) = map_value(elem, "directional", BOOL_MAP, false)? {
            light.kind = if dir {
                LightType::Directional
            } else {
                LightType::Spot
            };
        }
        if let Some(t) = map_value(elem, "type", LIGHTTYPE_MAP, false)? {
            light.kind = t;
        }
        light.info = format!("line {}", elem.line);
        Ok(())
    }

    fn one_flexcomp(
        &mut self,
        elem: &XmlElement,
        body_path: &[usize],
        frame: Option<usize>,
        inc_dir: Option<&str>,
    ) -> Result<(), XmlError> {
        let name = read_attr_str(elem, "name", true)?
            .expect("required")
            .to_owned();
        let mut fc = FlexcompSpec {
            name,
            frame,
            ..FlexcompSpec::default()
        };

        if let Some(k) = map_value(elem, "type", FCOMP_MAP, false)? {
            fc.kind = k;
        }
        read_i32_slice(elem, "count", &mut fc.count, false, true)?;
        read_i32_slice(elem, "cellcount", &mut fc.cellcount, false, true)?;
        read_f64_slice(elem, "spacing", &mut fc.spacing, false, true)?;
        read_f64_slice(elem, "scale", &mut fc.scale, false, true)?;
        read_f64(elem, "mass", &mut fc.mass, false)?;
        read_f64(elem, "inertiabox", &mut fc.inertiabox, false)?;
        if let Some(f) = self.read_attr_file(elem, "file", &self.mesh_dir(), inc_dir, false)? {
            f.as_str().clone_into(&mut fc.file);
        }
        if let Some(m) = elem.attr("mesh") {
            m.clone_into(&mut fc.mesh);
        }
        if !fc.mesh.is_empty() && !fc.file.is_empty() {
            return Err(XmlError::at_elem(elem, "both 'file' and 'mesh' specified"));
        }
        if !fc.mesh.is_empty() && !elem.has_attr("type") {
            fc.kind = FlexcompType::Mesh;
        }
        if let Some(mats) = read_attr_string_vec(elem, "material", false)? {
            fc.flex.material = mats;
        }
        read_f32_slice(elem, "rgba", &mut fc.flex.rgba, false, true)?;
        if let Some(b) = map_value(elem, "flatskin", BOOL_MAP, false)? {
            fc.flex.flatskin = b;
            fc.has_flatskin = true;
        }
        if read_i32(elem, "dim", &mut fc.flex.dim, false)? {
            fc.has_dim = true;
        }
        read_f64(elem, "radius", &mut fc.flex.radius, false)?;
        read_i32(elem, "group", &mut fc.flex.group, false)?;
        fc.has_origin = read_f64_slice(elem, "origin", &mut fc.origin, false, true)? > 0;
        if !fc.has_origin && fc.kind == FlexcompType::Mesh && fc.mesh.is_empty() && fc.flex.dim == 3
        {
            return Err(XmlError::at_elem(
                elem,
                "origin must be specified for mesh flexcomps if dim=3",
            ));
        }

        read_f64_slice(elem, "pos", &mut fc.pos, false, true)?;
        read_quat(elem, "quat", &mut fc.quat)?;
        read_alternative(elem, &mut fc.alt)?;

        if let Some(b) = map_value(elem, "rigid", BOOL_MAP, false)? {
            fc.rigid = b;
        }
        if let Some(v) = read_vec_f64(elem, "point", false)? {
            fc.point = v;
        }
        if let Some(v) = read_vec_i32(elem, "element", false)? {
            fc.element = v;
        }
        if let Some(v) = read_vec_f32(elem, "texcoord", false)? {
            fc.texcoord = v;
        }
        if let Some(d) = map_value(elem, "dof", FDOF_MAP, false)? {
            fc.doftype = d;
        }

        if let Some(edge) = elem.first_child_named("edge") {
            if let Some(eq) = map_value(edge, "equality", FLEXEQ_MAP, false)? {
                fc.equality = eq;
            }
            read_real_slice(edge, "solref", &mut fc.eq_solref, false, false)?;
            read_real_slice(edge, "solimp", &mut fc.eq_solimp, false, false)?;
            read_f64(edge, "stiffness", &mut fc.flex.edgestiffness, false)?;
            read_f64(edge, "damping", &mut fc.flex.edgedamping, false)?;
        }

        if let Some(el) = elem.first_child_named("elasticity") {
            read_flex_elasticity_attrs(el, &mut fc.flex)?;
            if read_f64_slice(el, "yield", &mut fc.flex.stressyield, false, false)? == 1 {
                fc.flex.stressyield[1] = fc.flex.stressyield[0];
                fc.yield_single = true;
            }
        }

        if let Some(cont) = elem.first_child_named("contact") {
            read_flex_contact_attrs(cont, &mut fc.flex)?;
        }

        for epin in elem.child_elements_named("pin") {
            if let Some(v) = read_vec_i32(epin, "id", false)? {
                fc.pinid.extend(v);
            }
            if let Some(v) = read_vec_i32(epin, "range", false)? {
                fc.pinrange.extend(v);
            }
            if let Some(v) = read_vec_i32(epin, "grid", false)? {
                fc.pingrid.extend(v);
            }
            if let Some(v) = read_vec_i32(epin, "gridrange", false)? {
                fc.pingridrange.extend(v);
            }
        }

        if let Some(eplugin) = elem.first_child_named("plugin") {
            self.one_plugin(eplugin, &mut fc.plugin)?;
        }

        // Ensure parent body has a non-empty name for `make_flexcomp` lookup (temporarily if unnamed).
        let parent_body = body_at_path_mut(&mut self.spec.world, body_path);
        let had_empty_name = parent_body.name.is_empty();
        let target_name = if had_empty_name {
            self.temp_body_counter += 1;
            let tmp = format!("__mjcf_flexcomp_parent_{}", self.temp_body_counter);
            parent_body.name.clone_from(&tmp);
            tmp
        } else {
            parent_body.name.clone()
        };

        let res = make_flexcomp(&mut self.spec, &target_name, &fc, self.vfs);
        if had_empty_name {
            body_at_path_mut(&mut self.spec.world, body_path)
                .name
                .clear();
        }
        res.map_err(|e| XmlError::at_elem(elem, e.message))?;
        Ok(())
    }

    fn current_default_class(&self, body_path: &[usize], frame: Option<usize>) -> String {
        let body = body_at_path(&self.spec.world, body_path);
        if let Some(fidx) = frame {
            let f = &body.frames[fidx];
            if !f.childclass.is_empty() {
                return f.childclass.clone();
            }
        }
        if !body.childclass.is_empty() {
            return body.childclass.clone();
        }
        if !body.classname.is_empty() {
            return body.classname.clone();
        }
        "main".to_owned()
    }

    fn parse_body(
        &mut self,
        section: &XmlElement,
        body_path: &[usize],
        frame: Option<usize>,
        in_replicate_root: bool,
        inc_dir: Option<&str>,
    ) -> Result<(), XmlError> {
        let is_world = body_path.is_empty();
        if is_world && !section.attrs.is_empty() && frame.is_none() && !in_replicate_root {
            return Err(XmlError::at_elem(
                section,
                "World body cannot have attributes",
            ));
        }

        for (elem, child_dir) in section.child_elements_with_dir(inc_dir) {
            let inherited_class = self.current_default_class(body_path, frame);
            let elem_class = self
                .get_class(elem)?
                .unwrap_or_else(|| inherited_class.clone());

            match elem.tag.as_str() {
                "inertial" => {
                    if is_world {
                        return Err(XmlError::at_elem(elem, "World body cannot have inertia"));
                    }
                    let body = body_at_path_mut(&mut self.spec.world, body_path);
                    body.explicitinertial = true;
                    read_f64_slice(elem, "pos", &mut body.ipos, true, true)?;
                    read_f64(elem, "mass", &mut body.mass, true)?;
                    read_f64_slice(elem, "diaginertia", &mut body.inertia, false, true)?;
                    read_quat(elem, "quat", &mut body.iquat)?;
                    read_alternative(elem, &mut body.ialt)?;
                    read_f64_slice(elem, "fullinertia", &mut body.fullinertia, false, true)?;
                    body.iframe = frame;
                }
                "joint" => {
                    if is_world {
                        return Err(XmlError::at_elem(elem, "World body cannot have joints"));
                    }
                    if in_replicate_root {
                        return Err(XmlError::at_elem(
                            elem,
                            "joint cannot be a direct child of replicate",
                        ));
                    }
                    let mut joint = self.spec.default_joint(&elem_class);
                    self.one_joint(elem, &mut joint)?;
                    joint.frame = frame;
                    body_at_path_mut(&mut self.spec.world, body_path).add_joint(joint);
                }
                "freejoint" => {
                    if is_world {
                        return Err(XmlError::at_elem(elem, "World body cannot have joints"));
                    }
                    if in_replicate_root {
                        return Err(XmlError::at_elem(
                            elem,
                            "joint cannot be a direct child of replicate",
                        ));
                    }
                    let mut joint = JointSpec {
                        kind: JointType::Free,
                        frame,
                        classname: elem_class,
                        info: format!("line {}", elem.line),
                        ..JointSpec::default()
                    };
                    if let Some(v) = elem.attr("name") {
                        v.clone_into(&mut joint.name);
                    }
                    read_i32(elem, "group", &mut joint.group, false)?;
                    if let Some(al) = map_value(elem, "align", ALIGNFREE_MAP, false)? {
                        joint.align = al;
                    }
                    body_at_path_mut(&mut self.spec.world, body_path).add_joint(joint);
                }
                "geom" => {
                    let mut geom = self.spec.default_geom(&elem_class);
                    self.one_geom(elem, &mut geom)?;
                    geom.frame = frame;
                    body_at_path_mut(&mut self.spec.world, body_path).add_geom(geom);
                }
                "site" => {
                    let mut site = self.spec.default_site(&elem_class);
                    self.one_site(elem, &mut site)?;
                    site.frame = frame;
                    body_at_path_mut(&mut self.spec.world, body_path).add_site(site);
                }
                "camera" => {
                    let mut cam = self.spec.default_camera(&elem_class);
                    self.one_camera(elem, &mut cam)?;
                    cam.frame = frame;
                    body_at_path_mut(&mut self.spec.world, body_path).add_camera(cam);
                }
                "light" => {
                    let mut light = self.spec.default_light(&elem_class);
                    self.one_light(elem, &mut light)?;
                    light.frame = frame;
                    body_at_path_mut(&mut self.spec.world, body_path).add_light(light);
                }
                "plugin" => {
                    let mut p = PluginSpec::default();
                    self.one_plugin(elem, &mut p)?;
                    body_at_path_mut(&mut self.spec.world, body_path).plugin = p;
                }
                "flexcomp" => {
                    self.one_flexcomp(elem, body_path, frame, child_dir)?;
                }
                "frame" => {
                    let childclass = self.get_childclass(elem)?;
                    let effective_class = childclass
                        .clone()
                        .unwrap_or_else(|| inherited_class.clone());
                    let mut f = FrameSpec {
                        parent_frame: frame,
                        childclass: effective_class,
                        info: format!("line {}", elem.line),
                        ..FrameSpec::default()
                    };
                    if let Some(v) = elem.attr("name") {
                        if !v.is_empty() && !self.seen_frame_names.insert(v.to_owned()) {
                            return Err(XmlError::at_elem(
                                elem,
                                format!("repeated name '{v}' in frame"),
                            ));
                        }
                        v.clone_into(&mut f.name);
                    }
                    read_f64_slice(elem, "pos", &mut f.pos, false, true)?;
                    read_quat(elem, "quat", &mut f.quat)?;
                    read_alternative(elem, &mut f.alt)?;
                    let nscale = read_f64_slice(elem, "scale", &mut f.scale, false, false)?;
                    if nscale == 1 {
                        f.scale[1] = f.scale[0];
                        f.scale[2] = f.scale[0];
                    } else if nscale == 2 {
                        return Err(XmlError::at_elem(
                            elem,
                            "attribute 'scale' must have 1 or 3 values",
                        ));
                    }
                    if let Some(sc) = map_value(elem, "scaling", SCALING_MAP, false)? {
                        f.scaling = sc;
                    }
                    read_f64(elem, "massscale", &mut f.massscale, false)?;

                    let fidx = body_at_path_mut(&mut self.spec.world, body_path).add_frame(f);
                    self.parse_body(elem, body_path, Some(fidx), in_replicate_root, child_dir)?;
                }
                "replicate" => {
                    self.parse_replicate(elem, body_path, frame, &inherited_class, child_dir)?;
                }
                "body" => {
                    let childclass = self.get_childclass(elem)?;
                    let effective_class = childclass
                        .clone()
                        .unwrap_or_else(|| inherited_class.clone());
                    let mut child = BodySpec::default();
                    child.classname = effective_class;
                    child.childclass = childclass.unwrap_or_default();
                    child.frame = frame;
                    child.info = format!("line {}", elem.line);
                    if let Some(v) = elem.attr("name") {
                        v.clone_into(&mut child.name);
                    }
                    read_f64_slice(elem, "pos", &mut child.pos, false, true)?;
                    if let Some(b) = map_value(elem, "mocap", BOOL_MAP, false)? {
                        child.mocap = b;
                    }
                    read_f64(elem, "gravcomp", &mut child.gravcomp, false)?;
                    if let Some(sl) = map_value(elem, "sleep", BODYSLEEP_MAP, false)? {
                        child.sleep = sl;
                    }
                    if let Some(s) = map_value(elem, "simple", FALSE_AUTO_MAP, false)? {
                        child.simple = s;
                    }
                    if let Some(f) = map_value(elem, "fuse", FALSE_AUTO_MAP, false)? {
                        child.fuse = f;
                    }
                    if let Some(u) = read_vec_f64(elem, "user", false)? {
                        child.userdata = u;
                    }
                    read_quat(elem, "quat", &mut child.quat)?;
                    read_alternative(elem, &mut child.alt)?;

                    let parent = body_at_path_mut(&mut self.spec.world, body_path);
                    let child_idx = parent.bodies.len();
                    parent.add_body(child);

                    let mut next_path = body_path.to_vec();
                    next_path.push(child_idx);
                    self.parse_body(elem, &next_path, None, false, child_dir)?;
                }
                "attach" => {
                    self.parse_attach(elem, body_path, frame)?;
                }
                other => {
                    return Err(XmlError::at_elem(
                        elem,
                        format!("unrecognized model element '{other}'"),
                    ));
                }
            }
        }
        Ok(())
    }

    // -------------------------------- Replicate (`xml_native_reader.cc:2090`) --------------------

    fn parse_replicate(
        &mut self,
        elem: &XmlElement,
        body_path: &[usize],
        frame: Option<usize>,
        inherited_class: &str,
        inc_dir: Option<&str>,
    ) -> Result<(), XmlError> {
        let mut count_i32 = 0_i32;
        read_i32(elem, "count", &mut count_i32, true)?;
        if count_i32 < 0 {
            return Err(XmlError::at_elem(
                elem,
                "replicate count must be non-negative",
            ));
        }
        let count = count_i32 as usize;
        let mut offset = [0.0_f64; 3];
        let mut euler = [0.0_f64; 3];
        read_f64_slice(elem, "offset", &mut offset, false, true)?;
        read_f64_slice(elem, "euler", &mut euler, false, true)?;
        let separator = elem.attr("sep").unwrap_or("").to_owned();

        let childclass = self.get_childclass(elem)?;
        let effective_class = childclass
            .clone()
            .unwrap_or_else(|| inherited_class.to_owned());

        // Add temporary template body inside parent so flexcomps & nested replicates work natively.
        self.temp_body_counter += 1;
        let tmp_name = format!("__mjcf_replicate_tmp_{}", self.temp_body_counter);
        let parent = body_at_path_mut(&mut self.spec.world, body_path);
        let tmp_idx = parent.bodies.len();
        let mut tmp_body = BodySpec::default();
        tmp_body.name = tmp_name;
        tmp_body.classname = effective_class;
        tmp_body.childclass = childclass.unwrap_or_default();
        parent.add_body(tmp_body);
        let mut tmp_path = body_path.to_vec();
        tmp_path.push(tmp_idx);

        self.parse_body(elem, &tmp_path, None, true, inc_dir)?;

        // Remove temporary subtree from parent.
        let template = body_at_path_mut(&mut self.spec.world, body_path)
            .bodies
            .remove(tmp_idx);

        // Collect all names defined inside the replicated subtree so referencing global objects
        // (tendons, actuators, equalities, pairs, excludes, sensors, flexes, skins, tuples)
        // are cloned with the exact replicate suffix and original templates removed.
        let names = collect_subtree_names(&template);

        let degree = self.spec.compiler.degree;
        let eulerseq = self.spec.compiler.eulerseq;
        let target_body = body_at_path_mut(&mut self.spec.world, body_path);
        replicate_into_body(
            target_body,
            frame,
            &template,
            degree,
            eulerseq,
            ReplicateOptions {
                count,
                offset,
                euler,
                separator: &separator,
            },
        )
        .map_err(|e| XmlError::at_elem(elem, e.message))?;

        replicate_referencing_objects(&mut self.spec, &names, &separator, count);
        Ok(())
    }

    // -------------------------------- Attach (`xml_native_reader.cc:2188`) -----------------------

    fn parse_attach(
        &mut self,
        elem: &XmlElement,
        body_path: &[usize],
        frame: Option<usize>,
    ) -> Result<(), XmlError> {
        let model_name = elem.attr("model");
        let body_attr = elem.attr("body");
        let frame_attr = elem.attr("frame");
        let prefix = read_attr_str(elem, "prefix", true)?
            .expect("required")
            .to_owned();

        let (obj_type, child_name) = if let Some(b) = body_attr {
            (ObjType::Body, Some(b))
        } else if let Some(f) = frame_attr {
            (ObjType::Frame, Some(f))
        } else {
            (ObjType::Unknown, None)
        };

        if let Some(mname) = model_name {
            if let Some(cname) = child_name {
                let full_name = format!("{prefix}{cname}");
                if spec_contains_element(&self.spec, obj_type, &full_name) {
                    return Err(XmlError::at_elem(
                        elem,
                        format!(
                            "cannot attach: element {cname} already exists with prefix {prefix}"
                        ),
                    ));
                }
            }
            let mut asset = self
                .child_specs
                .get(mname)
                .ok_or_else(|| XmlError::at_elem(elem, format!("could not find model '{mname}'")))?
                .clone();
            if !asset.keys.is_empty() {
                self.temp_body_counter += 1;
                let tag = format!("attm_{}_{}", self.temp_body_counter, mname);
                save_keyframes_to_elements(&mut asset, &tag);
            }

            let extracted = match (obj_type, child_name) {
                (ObjType::Unknown, _) => asset,
                (ObjType::Body, Some(bname)) => extract_subspec_for_body(&asset, bname)
                    .ok_or_else(|| {
                        XmlError::at_elem(
                            elem,
                            format!("could not find body '{bname}' in model asset '{mname}'"),
                        )
                    })?,
                (ObjType::Frame, Some(target_frame)) => {
                    extract_subspec_for_frame(&asset, target_frame).ok_or_else(|| {
                        XmlError::at_elem(
                            elem,
                            format!(
                                "could not find frame '{target_frame}' in model asset '{mname}'"
                            ),
                        )
                    })?
                }
                _ => unreachable!(),
            };

            // Ensure parent body has a name for `attach_spec` lookup.
            let parent_body = body_at_path_mut(&mut self.spec.world, body_path);
            let had_empty = parent_body.name.is_empty();
            let target_name = if had_empty {
                self.temp_body_counter += 1;
                let tmp = format!("__mjcf_attach_parent_{}", self.temp_body_counter);
                parent_body.name.clone_from(&tmp);
                tmp
            } else {
                parent_body.name.clone()
            };

            let res = attach_spec(&mut self.spec, &target_name, frame, &extracted, &prefix, "");
            if had_empty {
                body_at_path_mut(&mut self.spec.world, body_path)
                    .name
                    .clear();
            }
            res.map_err(|e| XmlError::at_elem(elem, e.message))?;
        } else {
            // Self-attach (`xml_native_reader.cc:2202-2223`).
            let Some(cname) = child_name else {
                return Err(XmlError::at_elem(
                    elem,
                    "either 'body' or 'frame' attribute must be specified for self-attach",
                ));
            };
            let full_name = format!("{prefix}{cname}");
            if spec_contains_element(&self.spec, obj_type, &full_name) {
                return Err(XmlError::at_elem(
                    elem,
                    format!("cannot self-attach: element {full_name} already exists"),
                ));
            }
            let template = match obj_type {
                ObjType::Body => {
                    let b = find_body_ref(&self.spec.world, cname).ok_or_else(|| {
                        XmlError::at_elem(
                            elem,
                            format!(
                                "could not find {} '{cname}' in the current model for self-attachment",
                                objtype_to_str(obj_type)
                            ),
                        )
                    })?;
                    let mut wrapper = BodySpec::default();
                    wrapper.bodies.push(b.clone());
                    wrapper
                }
                ObjType::Frame => extract_frame_contents(&self.spec.world, cname).ok_or_else(|| {
                    XmlError::at_elem(
                        elem,
                        format!(
                            "could not find {} '{cname}' in the current model for self-attachment",
                            objtype_to_str(obj_type)
                        ),
                    )
                })?,
                _ => unreachable!(),
            };

            let names = collect_subtree_names(&template);
            let mut copy = template;
            namespace_body_tree(&mut copy, &prefix, "", false);

            let dst = body_at_path_mut(&mut self.spec.world, body_path);
            let attach_frame = dst.add_frame(FrameSpec {
                parent_frame: frame,
                ..FrameSpec::default()
            });
            attach_local_body_contents(dst, attach_frame, &copy);
            clone_referencing_objects_with_affix(&mut self.spec, &names, &prefix, "");
        }

        Ok(())
    }

    // -------------------------------- Keyframe (`xml_native_reader.cc:2627`) ---------------------

    fn parse_keyframe(&mut self, section: &XmlElement) -> Result<(), XmlError> {
        for elem in section.child_elements() {
            let mut key = KeySpec {
                name: elem.attr("name").unwrap_or("").to_owned(),
                info: format!("line {}", elem.line),
                ..KeySpec::default()
            };
            read_f64(elem, "time", &mut key.time, false)?;
            if let Some(v) = read_vec_f64(elem, "qpos", false)? {
                key.qpos = v;
            }
            if let Some(v) = read_vec_f64(elem, "qvel", false)? {
                key.qvel = v;
            }
            if let Some(v) = read_vec_f64(elem, "act", false)? {
                key.act = v;
            }
            if let Some(v) = read_vec_f64(elem, "mpos", false)? {
                key.mpos = v;
            }
            if let Some(v) = read_vec_f64(elem, "mquat", false)? {
                key.mquat = v;
            }
            if let Some(v) = read_vec_f64(elem, "ctrl", false)? {
                key.ctrl = v;
            }
            if let Some(v) = read_vec_f64(elem, "plastic", false)? {
                key.plastic = v;
            }
            self.spec.keys.push(key);
        }
        Ok(())
    }
}

// ------------------------------------ Shared Section Parsers (MJCF + URDF `<mujoco>`) ------------

/// Parse a `<compiler>` element into `spec` (`mjXReader::Compiler`).
pub(crate) fn parse_compiler(section: &XmlElement, spec: &mut MjSpec) -> Result<(), XmlError> {
    if let Some(b) = map_value(section, "strippath", BOOL_MAP, false)? {
        spec.strippath = b;
    }
    if let Some(coord) = map_value(section, "coordinate", COORDINATE_MAP, false)?
        && coord == 1
    {
        return Err(XmlError::at_elem(
            section,
            "global coordinates no longer supported. To convert existing models, load and save them in MuJoCo 2.3.3 or older",
        ));
    }
    if let Some(assetdir) = section.attr("assetdir") {
        assetdir.clone_into(&mut spec.compiler.meshdir);
        assetdir.clone_into(&mut spec.compiler.texturedir);
    }

    if let Some(b) = map_value(section, "autolimits", BOOL_MAP, false)? {
        spec.compiler.autolimits = b;
    }
    read_f64(section, "boundmass", &mut spec.compiler.boundmass, false)?;
    read_f64(
        section,
        "boundinertia",
        &mut spec.compiler.boundinertia,
        false,
    )?;
    read_f64(
        section,
        "settotalmass",
        &mut spec.compiler.settotalmass,
        false,
    )?;
    if let Some(b) = map_value(section, "balanceinertia", BOOL_MAP, false)? {
        spec.compiler.balanceinertia = b;
    }
    if let Some(deg) = map_value(section, "angle", ANGLE_MAP, false)? {
        spec.compiler.degree = deg;
    }
    if let Some(b) = map_value(section, "fitaabb", BOOL_MAP, false)? {
        spec.compiler.fitaabb = b;
    }
    if let Some(seq) = section.attr("eulerseq") {
        if seq.len() != 3 {
            return Err(XmlError::at_elem(
                section,
                "attribute 'eulerseq' must have exactly 3 characters",
            ));
        }
        spec.compiler.eulerseq.copy_from_slice(seq.as_bytes());
    }
    if let Some(md) = section.attr("meshdir") {
        md.clone_into(&mut spec.compiler.meshdir);
    }
    if let Some(td) = section.attr("texturedir") {
        td.clone_into(&mut spec.compiler.texturedir);
    }
    if let Some(b) = map_value(section, "discardvisual", BOOL_MAP, false)? {
        spec.compiler.discardvisual = b;
    }
    if let Some(b) = map_value(section, "usethread", BOOL_MAP, false)? {
        spec.compiler.usethread = b;
    }
    if let Some(b) = map_value(section, "fusestatic", BOOL_MAP, false)? {
        spec.compiler.fusestatic = b;
    }
    if let Some(ifg) = map_value(section, "inertiafromgeom", INERTIAFROMGEOM_MAP, false)? {
        spec.compiler.inertiafromgeom = ifg;
    }
    read_i32_slice(
        section,
        "inertiagrouprange",
        &mut spec.compiler.inertiagrouprange,
        false,
        true,
    )?;
    if let Some(b) = map_value(section, "saveinertial", BOOL_MAP, false)? {
        spec.compiler.saveinertial = b;
    }
    if let Some(b) = map_value(section, "savecompiled", BOOL_MAP, false)? {
        spec.compiler.savecompiled = b;
    }
    if let Some(b) = map_value(section, "savecanonical", BOOL_MAP, false)? {
        spec.compiler.savecanonical = b;
    }
    if let Some(b) = map_value(section, "alignfree", BOOL_MAP, false)? {
        spec.compiler.alignfree = b;
    }
    if let Some(c) = map_value(section, "conflict", CONFLICT_MAP, false)? {
        spec.compiler.conflict = c;
    }
    if let Some(pt) = map_value(section, "passthrough", PASSTHROUGH_MAP, false)? {
        spec.compiler.passthrough = pt;
    }

    if let Some(lr) = section.find_sub_elem("lengthrange", false)? {
        let opt = &mut spec.compiler.lr_opt;
        if let Some(m) = map_value(lr, "mode", LRMODE_MAP, false)? {
            opt.mode = m as i32;
        }
        if let Some(b) = map_value(lr, "useexisting", BOOL_MAP, false)? {
            opt.useexisting = i32::from(b);
        }
        if let Some(b) = map_value(lr, "uselimit", BOOL_MAP, false)? {
            opt.uselimit = i32::from(b);
        }
        read_real(lr, "accel", &mut opt.accel, false)?;
        read_real(lr, "maxforce", &mut opt.maxforce, false)?;
        read_real(lr, "timeconst", &mut opt.timeconst, false)?;
        read_real(lr, "timestep", &mut opt.timestep, false)?;
        read_real(lr, "inttotal", &mut opt.inttotal, false)?;
        read_real(lr, "interval", &mut opt.interval, false)?;
        read_real(lr, "tolrange", &mut opt.tolrange, false)?;
    }

    Ok(())
}

/// Parse an `<option>` element into `opt` and `spec.authored` (`mjXReader::Option`).
pub(crate) fn parse_option(
    section: &XmlElement,
    spec: &mut MjSpec,
    opt: &mut MjOption,
) -> Result<(), XmlError> {
    for (k, _) in &section.attrs {
        spec.authored_fields.insert(k.clone());
    }
    read_real(section, "timestep", &mut opt.timestep, false)?;
    read_real(section, "impratio", &mut opt.impratio, false)?;
    read_real(section, "tolerance", &mut opt.tolerance, false)?;
    read_real(section, "ls_tolerance", &mut opt.ls_tolerance, false)?;
    read_real(
        section,
        "noslip_tolerance",
        &mut opt.noslip_tolerance,
        false,
    )?;
    read_real(section, "ccd_tolerance", &mut opt.ccd_tolerance, false)?;
    read_real(section, "sleep_tolerance", &mut opt.sleep_tolerance, false)?;
    read_real_slice(section, "gravity", &mut opt.gravity, false, true)?;
    read_real_slice(section, "wind", &mut opt.wind, false, true)?;
    read_real_slice(section, "magnetic", &mut opt.magnetic, false, true)?;
    read_real(section, "density", &mut opt.density, false)?;
    read_real(section, "viscosity", &mut opt.viscosity, false)?;
    read_real(section, "o_margin", &mut opt.o_margin, false)?;
    read_real_slice(section, "o_solref", &mut opt.o_solref, false, false)?;
    read_real_slice(section, "o_solimp", &mut opt.o_solimp, false, false)?;
    read_real_slice(section, "o_friction", &mut opt.o_friction, false, false)?;
    if let Some(v) = map_value(section, "integrator", INTEGRATOR_MAP, false)? {
        opt.integrator = v as i32;
    }
    if let Some(v) = map_value(section, "cone", CONE_MAP, false)? {
        opt.cone = v as i32;
    }
    if let Some(v) = map_value(section, "jacobian", JACOBIAN_MAP, false)? {
        opt.jacobian = v as i32;
    }
    if let Some(v) = map_value(section, "solver", SOLVER_MAP, false)? {
        opt.solver = v as i32;
    }
    read_i32(section, "iterations", &mut opt.iterations, false)?;
    read_i32(section, "ls_iterations", &mut opt.ls_iterations, false)?;
    read_i32(
        section,
        "noslip_iterations",
        &mut opt.noslip_iterations,
        false,
    )?;
    read_i32(section, "ccd_iterations", &mut opt.ccd_iterations, false)?;
    read_i32(section, "sdf_iterations", &mut opt.sdf_iterations, false)?;
    read_i32(section, "sdf_initpoints", &mut opt.sdf_initpoints, false)?;
    if let Some(v) = map_value(section, "fricmix", FRICMIX_MAP, false)? {
        opt.fricmix = v as i32;
    }
    if let Some(v) = map_value(section, "solmix", SOLMIX_MAP, false)? {
        opt.solmix = v as i32;
    }

    let mut disabled_groups = [0_i32; K_NUM_ACTUATOR_GROUPS];
    let nfound = read_i32_slice(
        section,
        "actuatorgroupdisable",
        &mut disabled_groups,
        false,
        false,
    )?;
    for &group in &disabled_groups[..nfound] {
        if group < 0 {
            return Err(XmlError::at_elem(
                section,
                "disabled actuator group value must be non-negative",
            ));
        }
        if group as usize > K_NUM_ACTUATOR_GROUPS - 1 {
            return Err(XmlError::at_elem(
                section,
                "disabled actuator group value cannot exceed 30",
            ));
        }
        opt.disableactuator |= 1 << group;
        spec.authored.disableactuator |= 1 << group;
    }

    if let Some(flag) = section.find_sub_elem("flag", false)? {
        for &(key, bit) in DISABLE_FLAGS {
            if let Some(enabled) = map_value(flag, key, ENABLE_MAP, false)? {
                opt.disableflags &= !bit;
                if !enabled {
                    opt.disableflags |= bit;
                }
                spec.authored.disableflags |= bit;
            }
        }
        for &(key, bit) in ENABLE_FLAGS {
            if let Some(enabled) = map_value(flag, key, ENABLE_MAP, false)? {
                opt.enableflags &= !bit;
                if enabled {
                    opt.enableflags |= bit;
                }
                spec.authored.enableflags |= bit;
            }
        }
    }

    Ok(())
}

/// Parse a `<size>` element into `spec` (`mjXReader::Size`).
pub(crate) fn parse_size(section: &XmlElement, spec: &mut MjSpec) -> Result<(), XmlError> {
    const ERR_MSG: &str = "unsigned integer with an optional suffix {K,M,G,T,P,E} is expected in attribute 'memory' (or the size specified is too big)";
    for (k, _) in &section.attrs {
        spec.authored_fields.insert(k.clone());
    }
    if let Some(raw) = section.attr("memory") {
        let mut tokens = raw.split_whitespace();
        let Some(trimmed) = tokens.next() else {
            return Err(XmlError::at_elem(section, ERR_MSG));
        };
        if tokens.next().is_some() {
            return Err(XmlError::at_elem(section, ERR_MSG));
        }
        if trimmed != "-1" {
            if trimmed.starts_with('-') {
                return Err(XmlError::at_elem(section, ERR_MSG));
            }
            let (digits, shift) = match trimmed.as_bytes().last().copied() {
                Some(b'K' | b'k') => (&trimmed[..trimmed.len() - 1], 10_u32),
                Some(b'M' | b'm') => (&trimmed[..trimmed.len() - 1], 20_u32),
                Some(b'G' | b'g') => (&trimmed[..trimmed.len() - 1], 30_u32),
                Some(b'T' | b't') => (&trimmed[..trimmed.len() - 1], 40_u32),
                Some(b'P' | b'p') => (&trimmed[..trimmed.len() - 1], 50_u32),
                Some(b'E' | b'e') => (&trimmed[..trimmed.len() - 1], 60_u32),
                _ => (trimmed, 0_u32),
            };
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(XmlError::at_elem(section, ERR_MSG));
            }
            let base: u64 = digits
                .parse()
                .map_err(|_| XmlError::at_elem(section, ERR_MSG))?;
            if shift >= 64 {
                return Err(XmlError::at_elem(section, ERR_MSG));
            }
            let max_base = u64::MAX >> shift;
            if base > max_base {
                return Err(XmlError::at_elem(section, ERR_MSG));
            }
            let total = base << shift;
            let mem = MjSize::try_from(total).map_err(|_| XmlError::at_elem(section, ERR_MSG))?;
            spec.memory = mem;
        }
    }

    read_i32(section, "nuserdata", &mut spec.nuserdata, false)?;
    read_i32(section, "nkey", &mut spec.nkey, false)?;
    read_i32(section, "nuser_body", &mut spec.nuser_body, false)?;
    read_i32(section, "nuser_jnt", &mut spec.nuser_jnt, false)?;
    read_i32(section, "nuser_geom", &mut spec.nuser_geom, false)?;
    read_i32(section, "nuser_site", &mut spec.nuser_site, false)?;
    read_i32(section, "nuser_cam", &mut spec.nuser_cam, false)?;
    read_i32(section, "nuser_tendon", &mut spec.nuser_tendon, false)?;
    read_i32(section, "nuser_actuator", &mut spec.nuser_actuator, false)?;
    read_i32(section, "nuser_sensor", &mut spec.nuser_sensor, false)?;

    read_i32(section, "nconmax", &mut spec.nconmax, false)?;
    if spec.nconmax < -1 {
        return Err(XmlError::at_elem(section, "nconmax must be >= -1"));
    }
    let mut nstack = -1_i32;
    if read_i32(section, "nstack", &mut nstack, false)? {
        if nstack < -1 {
            return Err(XmlError::at_elem(section, "nstack must be >= -1"));
        }
        spec.nstack = MjSize::from(nstack);
    }
    if read_i32(section, "njmax", &mut spec.njmax, false)? && spec.njmax < -1 {
        return Err(XmlError::at_elem(section, "njmax must be >= -1"));
    }

    for (name, val) in [
        ("nuser_body", spec.nuser_body),
        ("nuser_jnt", spec.nuser_jnt),
        ("nuser_geom", spec.nuser_geom),
        ("nuser_site", spec.nuser_site),
        ("nuser_cam", spec.nuser_cam),
        ("nuser_tendon", spec.nuser_tendon),
        ("nuser_actuator", spec.nuser_actuator),
        ("nuser_sensor", spec.nuser_sensor),
    ] {
        if val < -1 {
            return Err(XmlError::at_elem(section, format!("{name} must be >= -1")));
        }
    }
    Ok(())
}

// ------------------------------------ Helper Functions -------------------------------------------

fn read_flex_contact_attrs(cont: &XmlElement, flex: &mut FlexSpec) -> Result<(), XmlError> {
    read_i32(cont, "contype", &mut flex.contype, false)?;
    read_i32(cont, "conaffinity", &mut flex.conaffinity, false)?;
    read_i32(cont, "condim", &mut flex.condim, false)?;
    read_i32(cont, "priority", &mut flex.priority, false)?;
    read_f64_slice(cont, "friction", &mut flex.friction, false, false)?;
    read_real_slice(cont, "solref", &mut flex.solref, false, false)?;
    read_real_slice(cont, "solimp", &mut flex.solimp, false, false)?;
    read_f64(cont, "margin", &mut flex.margin, false)?;
    read_f64(cont, "gap", &mut flex.gap, false)?;
    if let Some(sc) = map_value(cont, "selfcollide", FLEXSELF_MAP, false)? {
        flex.selfcollide = sc;
    }
    if let Some(b) = map_value(cont, "passive", BOOL_MAP, false)? {
        flex.passive = i32::from(b);
    }
    read_i32(cont, "activelayers", &mut flex.activelayers, false)?;
    read_f64(cont, "adhesion", &mut flex.adhesion, false)?;
    if let Some(side) = map_value(cont, "adhesionside", ADHESIONSIDE_MAP, false)? {
        flex.adhesionside = side;
    }
    Ok(())
}

fn read_flex_elasticity_attrs(el: &XmlElement, flex: &mut FlexSpec) -> Result<(), XmlError> {
    read_f64(el, "young", &mut flex.young, false)?;
    read_f64(el, "poisson", &mut flex.poisson, false)?;
    read_f64(el, "shear", &mut flex.shear, false)?;
    read_f64(el, "damping", &mut flex.damping, false)?;
    read_f64(el, "thickness", &mut flex.thickness, false)?;
    if let Some(e2d) = map_value(el, "elastic2d", ELASTIC2D_MAP, false)? {
        flex.elastic2d = e2d;
    }
    if let Some(sec) = map_value(el, "section", FLEXSECTION_MAP, false)? {
        flex.section = sec;
    }
    read_f64_slice(el, "sectionsize", &mut flex.sectionsize, false, true)?;
    Ok(())
}

fn read_ordered_mask(
    elem: &XmlElement,
    map: &[(&str, i32)],
    default_bit: i32,
) -> Result<i32, XmlError> {
    let keys = map_values(elem, "data", map, false)?;
    if keys.is_empty() {
        return Ok(1 << default_bit);
    }
    let mut dataspec = 1 << keys[0];
    for i in 1..keys.len() {
        if keys[i] <= keys[i - 1] {
            let order: Vec<&str> = map.iter().map(|(k, _)| *k).collect();
            return Err(XmlError::at_elem(
                elem,
                format!("data attributes must be in order: {}", order.join(", ")),
            ));
        }
        dataspec |= 1 << keys[i];
    }
    Ok(dataspec)
}

fn read_input_spec(elem: &XmlElement, ctrlspec: &mut i32) -> Result<bool, XmlError> {
    let Some(raw) = elem.attr("input") else {
        return Ok(false);
    };
    if let Some(chart) = find_key(INPUTCHART_MAP, raw) {
        *ctrlspec = chart;
        return Ok(true);
    }
    if let Some(kw) = find_key(INPUTKEYWORD_MAP, raw) {
        *ctrlspec = kw;
        return Ok(true);
    }
    let bits = map_values(elem, "input", INPUTBIT_MAP, false)?;
    let mut spec = 0_i32;
    for (k, &b) in bits.iter().enumerate() {
        if b <= if k > 0 { bits[k - 1] } else { 0 } {
            return Err(XmlError::at_elem(
                elem,
                "inputs must be listed in canonical order [pos, vel, ff, voltage, pressure]",
            ));
        }
        spec |= b;
    }
    *ctrlspec = spec;
    Ok(true)
}

// ------------------------------------ Actuator Shortcuts (`xml_shortcut.cc`) ---------------------

#[derive(Clone, Copy, Debug, Default)]
struct ShortcutParams {
    kp: f64,
    kv: f64,
    dampratio: f64,
    has_kv: bool,
    has_dampratio: bool,
    timeconst: [f64; 2],
    has_timeconst: bool,
    inheritrange: f64,
    ki: f64,
    imax: f64,
    slewmax: f64,
    ctrlspec: i32,
    area: f64,
    diameter: f64,
    bias: [f64; 3],
    tausmooth: f64,
    range: [f64; 2],
    force: f64,
    scale: f64,
    lmin: f64,
    lmax: f64,
    vmax: f64,
    fpmax: f64,
    fvmax: f64,
    gain: f64,
    motorconst: [f64; 2],
    resistance: f64,
    nominal: [f64; 3],
    saturation: [f64; 3],
    inductance: [f64; 2],
    cogging: [f64; 3],
    controller: [f64; 6],
    thermal: [f64; 6],
    lugre: [f64; 5],
}

impl ShortcutParams {
    fn defaults_for(kind: ActuatorKind) -> Self {
        let mut s = Self {
            diameter: -1.0,
            ..Self::default()
        };
        match kind {
            ActuatorKind::Position
            | ActuatorKind::IntVelocity
            | ActuatorKind::Orientation
            | ActuatorKind::Pid => s.kp = 1.0,
            ActuatorKind::Velocity => s.kv = 1.0,
            ActuatorKind::Cylinder => {
                s.timeconst[0] = 1.0;
                s.area = 1.0;
            }
            ActuatorKind::Muscle => {
                s.timeconst = [0.01, 0.04];
                s.range = [0.75, 1.05];
                s.force = -1.0;
                s.scale = 200.0;
                s.lmin = 0.5;
                s.lmax = 1.6;
                s.vmax = 1.5;
                s.fpmax = 1.3;
                s.fvmax = 1.2;
            }
            ActuatorKind::Adhesion => s.gain = 1.0,
            _ => {}
        }
        s
    }

    fn from_actuator(act: &ActuatorSpec, kind: ActuatorKind) -> Self {
        let mut s = Self::defaults_for(kind);
        let gain = &act.gainprm;
        let bias = &act.biasprm;
        let dynp = &act.dynprm;
        s.ctrlspec = act.ctrlspec;

        let read_damping = |s: &mut Self| {
            s.has_kv = bias[2] < 0.0;
            s.has_dampratio = bias[2] > 0.0;
            s.kv = if s.has_kv { -bias[2] } else { 0.0 };
            s.dampratio = if s.has_dampratio { bias[2] } else { 0.0 };
        };

        match kind {
            ActuatorKind::Position | ActuatorKind::IntVelocity => {
                s.kp = gain[0];
                read_damping(&mut s);
                s.has_timeconst = act.dyntype == DynType::FilterExact;
                s.timeconst[0] = if s.has_timeconst { dynp[0] } else { 0.0 };
                s.inheritrange = act.inheritrange;
            }
            ActuatorKind::Orientation => {
                s.kp = gain[0];
                read_damping(&mut s);
            }
            ActuatorKind::Pid => {
                s.kp = -bias[1];
                read_damping(&mut s);
                s.ki = gain[0];
                s.imax = dynp[0];
                s.slewmax = dynp[1];
                s.inheritrange = act.inheritrange;
            }
            ActuatorKind::Velocity => s.kv = gain[0],
            ActuatorKind::Damper => s.kv = -gain[2],
            ActuatorKind::Cylinder => {
                s.timeconst[0] = dynp[0];
                s.area = gain[0];
                s.bias.copy_from_slice(&bias[..3]);
            }
            ActuatorKind::Muscle => {
                s.timeconst.copy_from_slice(&dynp[..2]);
                s.tausmooth = dynp[2];
                s.range.copy_from_slice(&gain[..2]);
                s.force = gain[2];
                s.scale = gain[3];
                s.lmin = gain[4];
                s.lmax = gain[5];
                s.vmax = gain[6];
                s.fpmax = gain[7];
                s.fvmax = gain[8];
            }
            ActuatorKind::Adhesion => s.gain = gain[0],
            ActuatorKind::DcMotor => {
                s.motorconst[0] = gain[1];
                s.resistance = gain[0];
                let symmetric =
                    act.forcerange[1] > 0.0 && (act.forcerange[0] + act.forcerange[1]).abs() == 0.0;
                if act.forcelimited == crate::spec::Limited::True && symmetric {
                    s.saturation[0] = act.forcerange[1];
                }
                s.saturation[2] = dynp[1];
                s.inductance[1] = dynp[0];
                s.cogging.copy_from_slice(&bias[..3]);
                s.controller = [gain[4], gain[5], gain[6], dynp[7], dynp[8], gain[7]];
                s.thermal = [dynp[2], dynp[3], 0.0, gain[2], gain[3], dynp[4]];
                s.lugre = [dynp[5], dynp[6], bias[3], bias[4], bias[5]];
            }
            ActuatorKind::Motor | ActuatorKind::General => {}
        }
        s
    }

    fn apply_to(&self, a: &mut ActuatorSpec, kind: ActuatorKind) -> Result<(), &'static str> {
        let kv = self.has_kv.then_some(self.kv);
        let dr = self.has_dampratio.then_some(self.dampratio);
        let tc = self.has_timeconst.then_some(self.timeconst[0]);
        match kind {
            ActuatorKind::Motor => {
                a.set_to_motor();
                Ok(())
            }
            ActuatorKind::Position => a.set_to_position(self.kp, kv, dr, tc, self.inheritrange),
            ActuatorKind::IntVelocity => {
                a.set_to_intvelocity(self.kp, kv, dr, tc, self.inheritrange)
            }
            ActuatorKind::Orientation => a.set_to_orientation(self.kp, kv, dr, self.ctrlspec),
            ActuatorKind::Pid => a.set_to_pid(
                self.kp,
                kv,
                dr,
                Some(self.ki),
                Some(self.imax),
                Some(self.slewmax),
                self.inheritrange,
                self.ctrlspec,
            ),
            ActuatorKind::Velocity => {
                a.set_to_velocity(self.kv);
                Ok(())
            }
            ActuatorKind::Damper => a.set_to_damper(self.kv),
            ActuatorKind::Cylinder => {
                let diam = (self.diameter >= 0.0).then_some(self.diameter);
                a.set_to_cylinder(self.timeconst[0], self.bias[0], self.area, diam);
                a.biasprm[1] = self.bias[1];
                a.biasprm[2] = self.bias[2];
                Ok(())
            }
            ActuatorKind::Muscle => a.set_to_muscle(MuscleParams {
                timeconst: self.timeconst,
                tausmooth: self.tausmooth,
                range: self.range,
                force: self.force,
                scale: self.scale,
                lmin: self.lmin,
                lmax: self.lmax,
                vmax: self.vmax,
                fpmax: self.fpmax,
                fvmax: self.fvmax,
            }),
            ActuatorKind::Adhesion => a.set_to_adhesion(self.gain),
            ActuatorKind::DcMotor => a.set_to_dcmotor(DcMotorParams {
                motorconst: self.motorconst,
                resistance: self.resistance,
                nominal: self.nominal,
                saturation: self.saturation,
                inductance: self.inductance,
                cogging: self.cogging,
                controller: self.controller,
                thermal: self.thermal,
                lugre: self.lugre,
                ctrlspec: self.ctrlspec,
            }),
            ActuatorKind::General => Err("not an actuator shortcut"),
        }
    }
}

fn shortcut_inherits(slot: &ActuatorSpec, kind: ActuatorKind) -> bool {
    if slot.kind == kind {
        return true;
    }
    if slot.kind != ActuatorKind::General {
        return false;
    }
    match kind {
        ActuatorKind::Damper => slot.gaintype == GainType::Affine,
        ActuatorKind::Muscle => slot.gaintype == GainType::Muscle,
        ActuatorKind::DcMotor => slot.gaintype == GainType::DcMotor,
        ActuatorKind::Pid => slot.gaintype == GainType::Pid,
        ActuatorKind::Orientation => slot.gaintype == GainType::So3,
        _ => slot.gaintype == GainType::Fixed,
    }
}

fn shortcut_source<'a>(
    slot: &'a ActuatorSpec,
    def: Option<&'a DefaultClass>,
    tree: &'a crate::defaults::DefaultTree,
    kind: ActuatorKind,
) -> Option<&'a ActuatorSpec> {
    if shortcut_inherits(slot, kind) {
        return Some(slot);
    }
    let mut cur = def.and_then(|d| d.parent.as_deref());
    while let Some(pname) = cur {
        let Some(pdef) = tree.find(pname) else {
            break;
        };
        if shortcut_inherits(&pdef.actuator, kind) {
            return Some(&pdef.actuator);
        }
        cur = pdef.parent.as_deref();
    }
    None
}

// ------------------------------------ Tree & Replication Helpers ---------------------------------

fn body_at_path<'a>(world: &'a BodySpec, path: &[usize]) -> &'a BodySpec {
    let mut cur = world;
    for &idx in path {
        cur = &cur.bodies[idx];
    }
    cur
}

fn body_at_path_mut<'a>(world: &'a mut BodySpec, path: &[usize]) -> &'a mut BodySpec {
    let mut cur = world;
    for &idx in path {
        cur = &mut cur.bodies[idx];
    }
    cur
}

fn find_body_ref<'a>(world: &'a BodySpec, name: &str) -> Option<&'a BodySpec> {
    let mut stack = vec![world];
    while let Some(b) = stack.pop() {
        if b.name == name {
            return Some(b);
        }
        for c in b.bodies.iter().rev() {
            stack.push(c);
        }
    }
    None
}

fn spec_contains_element(spec: &MjSpec, kind: ObjType, name: &str) -> bool {
    let mut stack = vec![&spec.world];
    while let Some(b) = stack.pop() {
        match kind {
            ObjType::Body if b.name == name => return true,
            ObjType::Frame if b.frames.iter().any(|f| f.name == name) => return true,
            _ => {}
        }
        for c in &b.bodies {
            stack.push(c);
        }
    }
    false
}

struct SubtreeNames {
    bodies: HashSet<String>,
    joints: HashSet<String>,
    geoms: HashSet<String>,
    sites: HashSet<String>,
    cameras: HashSet<String>,
    lights: HashSet<String>,
}

fn collect_subtree_names(root: &BodySpec) -> SubtreeNames {
    let mut names = SubtreeNames {
        bodies: HashSet::new(),
        joints: HashSet::new(),
        geoms: HashSet::new(),
        sites: HashSet::new(),
        cameras: HashSet::new(),
        lights: HashSet::new(),
    };
    let mut stack = vec![(root, false)];
    while let Some((b, include_self)) = stack.pop() {
        if include_self && !b.name.is_empty() {
            names.bodies.insert(b.name.clone());
        }
        for j in &b.joints {
            if !j.name.is_empty() {
                names.joints.insert(j.name.clone());
            }
        }
        for g in &b.geoms {
            if !g.name.is_empty() {
                names.geoms.insert(g.name.clone());
            }
        }
        for s in &b.sites {
            if !s.name.is_empty() {
                names.sites.insert(s.name.clone());
            }
        }
        for c in &b.cameras {
            if !c.name.is_empty() {
                names.cameras.insert(c.name.clone());
            }
        }
        for l in &b.lights {
            if !l.name.is_empty() {
                names.lights.insert(l.name.clone());
            }
        }
        for child in &b.bodies {
            stack.push((child, true));
        }
    }
    names
}

fn affix_if(name: &mut String, set: &HashSet<String>, prefix: &str, suffix: &str) -> bool {
    if !name.is_empty() && set.contains(name.as_str()) {
        *name = format!("{prefix}{name}{suffix}");
        true
    } else {
        false
    }
}

fn affix_nonempty(name: &mut String, prefix: &str, suffix: &str) {
    if !name.is_empty() {
        *name = format!("{prefix}{name}{suffix}");
    }
}

fn obj_in_subtree(names: &SubtreeNames, kind: ObjType, name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    match kind {
        ObjType::Body | ObjType::XBody => names.bodies.contains(name),
        ObjType::Joint => names.joints.contains(name),
        ObjType::Geom => names.geoms.contains(name),
        ObjType::Site => names.sites.contains(name),
        ObjType::Camera => names.cameras.contains(name),
        ObjType::Light => names.lights.contains(name),
        _ => false,
    }
}

/// Clone all non-tree objects referencing `names` for each replicate copy `0..count`,
/// then remove the original template-referencing objects (matching `mjs_attach` + `mjs_delete`).
fn replicate_referencing_objects(
    spec: &mut MjSpec,
    names: &SubtreeNames,
    separator: &str,
    count: usize,
) {
    let suffixes: Vec<String> = (0..count)
        .map(|i| replicate_suffix(separator, count, i))
        .collect();

    // Helper: process a list of objects by identifying template items, keeping non-template items,
    // and appending suffixed clones for every template item across `suffixes`.
    // Flexes first (equalities/sensors may reference flex names).
    let mut replicated_flexes: HashSet<String> = HashSet::new();
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        for f in core::mem::take(&mut spec.flexes) {
            let refs = f.vertbody.iter().any(|b| names.bodies.contains(b))
                || f.nodebody.iter().any(|b| names.bodies.contains(b));
            if refs {
                if !f.name.is_empty() {
                    replicated_flexes.insert(f.name.clone());
                }
                templates.push(f);
            } else {
                kept.push(f);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                for b in &mut c.vertbody {
                    affix_if(b, &names.bodies, "", sfx);
                }
                for b in &mut c.nodebody {
                    affix_if(b, &names.bodies, "", sfx);
                }
                kept.push(c);
            }
        }
        spec.flexes = kept;
    }

    // Explicit skins.
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        for s in core::mem::take(&mut spec.skins) {
            let refs = s.bodyname.iter().any(|b| names.bodies.contains(b));
            if refs {
                templates.push(s);
            } else {
                kept.push(s);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                for b in &mut c.bodyname {
                    affix_if(b, &names.bodies, "", sfx);
                }
                kept.push(c);
            }
        }
        spec.skins = kept;
    }

    // Pairs.
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        for p in core::mem::take(&mut spec.pairs) {
            if names.geoms.contains(&p.geomname1) || names.geoms.contains(&p.geomname2) {
                templates.push(p);
            } else {
                kept.push(p);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                affix_if(&mut c.geomname1, &names.geoms, "", sfx);
                affix_if(&mut c.geomname2, &names.geoms, "", sfx);
                kept.push(c);
            }
        }
        spec.pairs = kept;
    }

    // Excludes.
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        for e in core::mem::take(&mut spec.excludes) {
            if names.bodies.contains(&e.bodyname1) || names.bodies.contains(&e.bodyname2) {
                templates.push(e);
            } else {
                kept.push(e);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                affix_if(&mut c.bodyname1, &names.bodies, "", sfx);
                affix_if(&mut c.bodyname2, &names.bodies, "", sfx);
                kept.push(c);
            }
        }
        spec.excludes = kept;
    }

    // Tendons.
    let mut replicated_tendons: HashSet<String> = HashSet::new();
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        for td in core::mem::take(&mut spec.tendons) {
            let refs = td.path.iter().any(|w| match w.kind {
                WrapType::Joint => names.joints.contains(&w.target),
                WrapType::Site => names.sites.contains(&w.target),
                WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => {
                    names.geoms.contains(&w.target) || names.sites.contains(&w.sidesite)
                }
                WrapType::None | WrapType::Pulley => false,
            });
            if refs {
                if !td.name.is_empty() {
                    replicated_tendons.insert(td.name.clone());
                }
                templates.push(td);
            } else {
                kept.push(td);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                for w in &mut c.path {
                    match w.kind {
                        WrapType::Joint => {
                            affix_if(&mut w.target, &names.joints, "", sfx);
                        }
                        WrapType::Site => {
                            affix_if(&mut w.target, &names.sites, "", sfx);
                        }
                        WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => {
                            affix_if(&mut w.target, &names.geoms, "", sfx);
                            affix_if(&mut w.sidesite, &names.sites, "", sfx);
                        }
                        WrapType::None | WrapType::Pulley => {}
                    }
                }
                kept.push(c);
            }
        }
        spec.tendons = kept;
    }

    // Equalities.
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        for eq in core::mem::take(&mut spec.equalities) {
            let refs = match eq.kind {
                EqualityType::Connect | EqualityType::Weld => match eq.objtype {
                    ObjType::Site => {
                        names.sites.contains(&eq.name1) || names.sites.contains(&eq.name2)
                    }
                    _ => names.bodies.contains(&eq.name1) || names.bodies.contains(&eq.name2),
                },
                EqualityType::Joint => {
                    names.joints.contains(&eq.name1) || names.joints.contains(&eq.name2)
                }
                EqualityType::Tendon => {
                    replicated_tendons.contains(&eq.name1) || replicated_tendons.contains(&eq.name2)
                }
                EqualityType::Flex | EqualityType::FlexStrain | EqualityType::FlexVert => {
                    replicated_flexes.contains(&eq.name1)
                }
                EqualityType::Distance => {
                    names.geoms.contains(&eq.name1) || names.geoms.contains(&eq.name2)
                }
            };
            if refs {
                templates.push(eq);
            } else {
                kept.push(eq);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                match c.kind {
                    EqualityType::Connect | EqualityType::Weld => {
                        if c.objtype == ObjType::Site {
                            affix_if(&mut c.name1, &names.sites, "", sfx);
                            affix_if(&mut c.name2, &names.sites, "", sfx);
                        } else {
                            affix_if(&mut c.name1, &names.bodies, "", sfx);
                            affix_if(&mut c.name2, &names.bodies, "", sfx);
                        }
                    }
                    EqualityType::Joint => {
                        affix_if(&mut c.name1, &names.joints, "", sfx);
                        affix_if(&mut c.name2, &names.joints, "", sfx);
                    }
                    EqualityType::Tendon => {
                        affix_if(&mut c.name1, &replicated_tendons, "", sfx);
                        affix_if(&mut c.name2, &replicated_tendons, "", sfx);
                    }
                    EqualityType::Flex | EqualityType::FlexStrain | EqualityType::FlexVert => {
                        affix_if(&mut c.name1, &replicated_flexes, "", sfx);
                    }
                    EqualityType::Distance => {
                        affix_if(&mut c.name1, &names.geoms, "", sfx);
                        affix_if(&mut c.name2, &names.geoms, "", sfx);
                    }
                }
                kept.push(c);
            }
        }
        spec.equalities = kept;
    }

    // Actuators.
    let mut replicated_actuators: HashSet<String> = HashSet::new();
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        for a in core::mem::take(&mut spec.actuators) {
            let refs = match a.trntype {
                TrnType::Joint | TrnType::JointInParent => names.joints.contains(&a.target),
                TrnType::Tendon => replicated_tendons.contains(&a.target),
                TrnType::Site | TrnType::So3 => {
                    names.sites.contains(&a.target)
                        || names.sites.contains(&a.refsite)
                        || names.joints.contains(&a.target)
                }
                TrnType::SliderCrank => {
                    names.sites.contains(&a.target) || names.sites.contains(&a.slidersite)
                }
                TrnType::Body => names.bodies.contains(&a.target),
                TrnType::Undefined => false,
            };
            if refs {
                if !a.name.is_empty() {
                    replicated_actuators.insert(a.name.clone());
                }
                templates.push(a);
            } else {
                kept.push(a);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                match c.trntype {
                    TrnType::Joint | TrnType::JointInParent => {
                        affix_if(&mut c.target, &names.joints, "", sfx);
                    }
                    TrnType::Tendon => {
                        affix_if(&mut c.target, &replicated_tendons, "", sfx);
                    }
                    TrnType::Site | TrnType::So3 => {
                        affix_if(&mut c.target, &names.sites, "", sfx);
                        affix_if(&mut c.target, &names.joints, "", sfx);
                        affix_if(&mut c.refsite, &names.sites, "", sfx);
                    }
                    TrnType::SliderCrank => {
                        affix_if(&mut c.target, &names.sites, "", sfx);
                        affix_if(&mut c.slidersite, &names.sites, "", sfx);
                    }
                    TrnType::Body => {
                        affix_if(&mut c.target, &names.bodies, "", sfx);
                    }
                    TrnType::Undefined => {}
                }
                kept.push(c);
            }
        }
        spec.actuators = kept;
    }

    // Sensors.
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        let sens_ref = |kind: ObjType, name: &str| -> bool {
            obj_in_subtree(names, kind, name)
                || (kind == ObjType::Tendon && replicated_tendons.contains(name))
                || (kind == ObjType::Actuator && replicated_actuators.contains(name))
                || (kind == ObjType::Flex && replicated_flexes.contains(name))
        };
        for s in core::mem::take(&mut spec.sensors) {
            if sens_ref(s.objtype, &s.objname) || sens_ref(s.reftype, &s.refname) {
                templates.push(s);
            } else {
                kept.push(s);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                if sens_ref(c.objtype, &c.objname) {
                    c.objname = format!("{}{sfx}", c.objname);
                }
                if sens_ref(c.reftype, &c.refname) {
                    c.refname = format!("{}{sfx}", c.refname);
                }
                kept.push(c);
            }
        }
        spec.sensors = kept;
    }

    // Tuples.
    {
        let mut kept = Vec::new();
        let mut templates = Vec::new();
        let tup_ref = |kind: ObjType, name: &str| -> bool {
            obj_in_subtree(names, kind, name)
                || (kind == ObjType::Tendon && replicated_tendons.contains(name))
                || (kind == ObjType::Actuator && replicated_actuators.contains(name))
                || (kind == ObjType::Flex && replicated_flexes.contains(name))
        };
        for tup in core::mem::take(&mut spec.tuples) {
            let refs = tup
                .objtype
                .iter()
                .zip(tup.objname.iter())
                .any(|(&ot, on)| tup_ref(ot, on));
            if refs {
                templates.push(tup);
            } else {
                kept.push(tup);
            }
        }
        for sfx in &suffixes {
            for t in &templates {
                let mut c = t.clone();
                affix_nonempty(&mut c.name, "", sfx);
                for (ot, on) in c.objtype.iter().zip(c.objname.iter_mut()) {
                    if tup_ref(*ot, on) {
                        *on = format!("{on}{sfx}");
                    }
                }
                kept.push(c);
            }
        }
        spec.tuples = kept;
    }
}

fn clone_referencing_objects_with_affix(
    spec: &mut MjSpec,
    names: &SubtreeNames,
    prefix: &str,
    suffix: &str,
) {
    let mut new_pairs = Vec::new();
    for p in &spec.pairs {
        if names.geoms.contains(&p.geomname1) || names.geoms.contains(&p.geomname2) {
            let mut c = p.clone();
            affix_nonempty(&mut c.name, prefix, suffix);
            affix_if(&mut c.geomname1, &names.geoms, prefix, suffix);
            affix_if(&mut c.geomname2, &names.geoms, prefix, suffix);
            new_pairs.push(c);
        }
    }
    spec.pairs.extend(new_pairs);

    let mut new_excludes = Vec::new();
    for e in &spec.excludes {
        if names.bodies.contains(&e.bodyname1) || names.bodies.contains(&e.bodyname2) {
            let mut c = e.clone();
            affix_nonempty(&mut c.name, prefix, suffix);
            affix_if(&mut c.bodyname1, &names.bodies, prefix, suffix);
            affix_if(&mut c.bodyname2, &names.bodies, prefix, suffix);
            new_excludes.push(c);
        }
    }
    spec.excludes.extend(new_excludes);

    let mut new_tendons = Vec::new();
    let mut cloned_tendons = HashSet::new();
    for td in &spec.tendons {
        let refs = td.path.iter().any(|w| match w.kind {
            WrapType::Joint => names.joints.contains(&w.target),
            WrapType::Site => names.sites.contains(&w.target),
            WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => {
                names.geoms.contains(&w.target) || names.sites.contains(&w.sidesite)
            }
            WrapType::None | WrapType::Pulley => false,
        });
        if refs {
            if !td.name.is_empty() {
                cloned_tendons.insert(td.name.clone());
            }
            let mut c = td.clone();
            affix_nonempty(&mut c.name, prefix, suffix);
            for w in &mut c.path {
                match w.kind {
                    WrapType::Joint => {
                        affix_if(&mut w.target, &names.joints, prefix, suffix);
                    }
                    WrapType::Site => {
                        affix_if(&mut w.target, &names.sites, prefix, suffix);
                    }
                    WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => {
                        affix_if(&mut w.target, &names.geoms, prefix, suffix);
                        affix_if(&mut w.sidesite, &names.sites, prefix, suffix);
                    }
                    WrapType::None | WrapType::Pulley => {}
                }
            }
            new_tendons.push(c);
        }
    }
    spec.tendons.extend(new_tendons);

    let mut new_acts = Vec::new();
    for a in &spec.actuators {
        let refs = match a.trntype {
            TrnType::Joint | TrnType::JointInParent => names.joints.contains(&a.target),
            TrnType::Tendon => cloned_tendons.contains(&a.target),
            TrnType::Site | TrnType::So3 => {
                names.sites.contains(&a.target)
                    || names.sites.contains(&a.refsite)
                    || names.joints.contains(&a.target)
            }
            TrnType::SliderCrank => {
                names.sites.contains(&a.target) || names.sites.contains(&a.slidersite)
            }
            TrnType::Body => names.bodies.contains(&a.target),
            TrnType::Undefined => false,
        };
        if refs {
            let mut c = a.clone();
            affix_nonempty(&mut c.name, prefix, suffix);
            match c.trntype {
                TrnType::Joint | TrnType::JointInParent => {
                    affix_if(&mut c.target, &names.joints, prefix, suffix);
                }
                TrnType::Tendon => {
                    affix_if(&mut c.target, &cloned_tendons, prefix, suffix);
                }
                TrnType::Site | TrnType::So3 => {
                    affix_if(&mut c.target, &names.sites, prefix, suffix);
                    affix_if(&mut c.target, &names.joints, prefix, suffix);
                    affix_if(&mut c.refsite, &names.sites, prefix, suffix);
                }
                TrnType::SliderCrank => {
                    affix_if(&mut c.target, &names.sites, prefix, suffix);
                    affix_if(&mut c.slidersite, &names.sites, prefix, suffix);
                }
                TrnType::Body => {
                    affix_if(&mut c.target, &names.bodies, prefix, suffix);
                }
                TrnType::Undefined => {}
            }
            new_acts.push(c);
        }
    }
    spec.actuators.extend(new_acts);
}

fn attach_local_body_contents(dst: &mut BodySpec, dst_frame: usize, src: &BodySpec) {
    let base_frame = dst.frames.len();
    for f in &src.frames {
        let mut nf = f.clone();
        nf.parent_frame = Some(match f.parent_frame {
            Some(idx) => base_frame + idx,
            None => dst_frame,
        });
        dst.frames.push(nf);
    }
    let remap = |f: Option<usize>| -> Option<usize> {
        Some(match f {
            Some(idx) => base_frame + idx,
            None => dst_frame,
        })
    };
    for b in &src.bodies {
        let mut nb = b.clone();
        nb.frame = remap(b.frame);
        dst.bodies.push(nb);
    }
    for g in &src.geoms {
        let mut ng = g.clone();
        ng.frame = remap(g.frame);
        dst.geoms.push(ng);
    }
    for s in &src.sites {
        let mut ns = s.clone();
        ns.frame = remap(s.frame);
        dst.sites.push(ns);
    }
    for c in &src.cameras {
        let mut nc = c.clone();
        nc.frame = remap(c.frame);
        dst.cameras.push(nc);
    }
    for l in &src.lights {
        let mut nl = l.clone();
        nl.frame = remap(l.frame);
        dst.lights.push(nl);
    }
}

/// Extract a sub-spec containing only a named body (and assets + referencing objects) from `src`.
fn extract_subspec_for_body(src: &MjSpec, body_name: &str) -> Option<MjSpec> {
    let mut target = find_body_ref(&src.world, body_name)?.clone();
    target.frame = None;
    let mut sub = src.clone();
    sub.world = BodySpec::world();
    sub.world.bodies.push(target);
    let names = collect_subtree_names(&sub.world);
    filter_spec_to_subtree(&mut sub, &names);
    Some(sub)
}

/// Collect direct and nested contents belonging to named frame `frame_name` inside `world`.
fn extract_frame_contents(world: &BodySpec, frame_name: &str) -> Option<BodySpec> {
    let mut stack = vec![world];
    while let Some(b) = stack.pop() {
        if let Some(root_fidx) = b.frames.iter().position(|f| f.name == frame_name) {
            // Find all frame indices that are `root_fidx` or descendants of `root_fidx`.
            let mut in_frame = vec![false; b.frames.len()];
            in_frame[root_fidx] = true;
            let mut changed = true;
            while changed {
                changed = false;
                for (i, f) in b.frames.iter().enumerate() {
                    if !in_frame[i]
                        && let Some(p) = f.parent_frame
                        && in_frame[p]
                    {
                        in_frame[i] = true;
                        changed = true;
                    }
                }
            }
            let mut out = BodySpec::world();
            let mut remap: HashMap<usize, usize> = HashMap::new();
            for (i, f) in b.frames.iter().enumerate() {
                if in_frame[i] {
                    let mut nf = f.clone();
                    nf.parent_frame = if i == root_fidx {
                        None
                    } else {
                        f.parent_frame.and_then(|p| remap.get(&p).copied())
                    };
                    let new_idx = out.add_frame(nf);
                    remap.insert(i, new_idx);
                }
            }
            for cb in &b.bodies {
                if let Some(fi) = cb.frame
                    && in_frame[fi]
                {
                    let mut ncb = cb.clone();
                    ncb.frame = remap.get(&fi).copied();
                    out.bodies.push(ncb);
                }
            }
            for g in &b.geoms {
                if let Some(fi) = g.frame
                    && in_frame[fi]
                {
                    let mut ng = g.clone();
                    ng.frame = remap.get(&fi).copied();
                    out.geoms.push(ng);
                }
            }
            for s in &b.sites {
                if let Some(fi) = s.frame
                    && in_frame[fi]
                {
                    let mut ns = s.clone();
                    ns.frame = remap.get(&fi).copied();
                    out.sites.push(ns);
                }
            }
            for c in &b.cameras {
                if let Some(fi) = c.frame
                    && in_frame[fi]
                {
                    let mut nc = c.clone();
                    nc.frame = remap.get(&fi).copied();
                    out.cameras.push(nc);
                }
            }
            for l in &b.lights {
                if let Some(fi) = l.frame
                    && in_frame[fi]
                {
                    let mut nl = l.clone();
                    nl.frame = remap.get(&fi).copied();
                    out.lights.push(nl);
                }
            }
            return Some(out);
        }
        for c in b.bodies.iter().rev() {
            stack.push(c);
        }
    }
    None
}

fn extract_subspec_for_frame(src: &MjSpec, frame_name: &str) -> Option<MjSpec> {
    let world = extract_frame_contents(&src.world, frame_name)?;
    let mut sub = src.clone();
    sub.world = world;
    let names = collect_subtree_names(&sub.world);
    filter_spec_to_subtree(&mut sub, &names);
    Some(sub)
}

fn filter_spec_to_subtree(spec: &mut MjSpec, names: &SubtreeNames) {
    spec.pairs
        .retain(|p| names.geoms.contains(&p.geomname1) && names.geoms.contains(&p.geomname2));
    spec.excludes
        .retain(|e| names.bodies.contains(&e.bodyname1) && names.bodies.contains(&e.bodyname2));
    spec.tendons.retain(|td| {
        td.path.iter().all(|w| match w.kind {
            WrapType::Joint => names.joints.contains(&w.target),
            WrapType::Site => names.sites.contains(&w.target),
            WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => {
                names.geoms.contains(&w.target)
                    && (w.sidesite.is_empty() || names.sites.contains(&w.sidesite))
            }
            WrapType::None | WrapType::Pulley => true,
        })
    });
    let kept_tendons: HashSet<String> = spec.tendons.iter().map(|t| t.name.clone()).collect();
    spec.actuators.retain(|a| match a.trntype {
        TrnType::Joint | TrnType::JointInParent => names.joints.contains(&a.target),
        TrnType::Tendon => kept_tendons.contains(&a.target),
        TrnType::Site | TrnType::So3 => {
            (names.sites.contains(&a.target) || names.joints.contains(&a.target))
                && (a.refsite.is_empty() || names.sites.contains(&a.refsite))
        }
        TrnType::SliderCrank => {
            names.sites.contains(&a.target) && names.sites.contains(&a.slidersite)
        }
        TrnType::Body => names.bodies.contains(&a.target),
        TrnType::Undefined => false,
    });
    let kept_acts: HashSet<String> = spec.actuators.iter().map(|a| a.name.clone()).collect();
    spec.equalities.retain(|eq| match eq.kind {
        EqualityType::Connect | EqualityType::Weld => match eq.objtype {
            ObjType::Site => names.sites.contains(&eq.name1) && names.sites.contains(&eq.name2),
            _ => {
                names.bodies.contains(&eq.name1)
                    && (eq.name2.is_empty()
                        || eq.name2 == "world"
                        || names.bodies.contains(&eq.name2))
            }
        },
        EqualityType::Joint => {
            names.joints.contains(&eq.name1)
                && (eq.name2.is_empty() || names.joints.contains(&eq.name2))
        }
        EqualityType::Tendon => {
            kept_tendons.contains(&eq.name1)
                && (eq.name2.is_empty() || kept_tendons.contains(&eq.name2))
        }
        EqualityType::Flex | EqualityType::FlexStrain | EqualityType::FlexVert => true,
        EqualityType::Distance => {
            names.geoms.contains(&eq.name1)
                && (eq.name2.is_empty() || names.geoms.contains(&eq.name2))
        }
    });
    spec.sensors.retain(|s| {
        let ok = |ot: ObjType, on: &str| {
            on.is_empty()
                || on == "world"
                || obj_in_subtree(names, ot, on)
                || (ot == ObjType::Tendon && kept_tendons.contains(on))
                || (ot == ObjType::Actuator && kept_acts.contains(on))
        };
        ok(s.objtype, &s.objname) && ok(s.reftype, &s.refname)
    });
}

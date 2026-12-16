// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust URDF (`<robot>`) XML reader (`src/xml/xml_urdf.cc` port).
//!
//! Parses standard URDF 1.0 robot descriptions plus MuJoCo's `<mujoco>` extension block
//! (`<compiler>`, `<option>`, `<size>`), Bullet's `spherical` joint type, and `<mimic>` joint
//! constraints into an [`MjSpec`].

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::missing_errors_doc,
    clippy::too_many_lines
)]

use std::collections::{HashMap, HashSet};
use std::path::Path;

use mujoco_types::{EqualityType, GeomType, JointType};

use crate::defaults::find_body_mut;
use crate::spec::{
    BodySpec, EqualitySpec, GeomSpec, JointSpec, Limited, MeshSpec, MjSpec, Orientation,
    OrientationType, quat2mat, resolve_orientation, z2quat,
};
use crate::vfs::{FilePath, MjVfs, load_resource_optional};
use crate::xml::dom::{XmlDoc, XmlElement, XmlError};
use crate::xml::mjcf_reader::{parse_compiler, parse_option, parse_size};
use crate::xml::schema::{find_key, read_attr_str, read_f32_slice, read_f64, read_f64_slice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UrdfJointKind {
    Revolute,
    Continuous,
    Prismatic,
    Fixed,
    Floating,
    Planar,
    Spherical,
}

const URDF_JOINT_MAP: &[(&str, UrdfJointKind)] = &[
    ("revolute", UrdfJointKind::Revolute),
    ("continuous", UrdfJointKind::Continuous),
    ("prismatic", UrdfJointKind::Prismatic),
    ("fixed", UrdfJointKind::Fixed),
    ("floating", UrdfJointKind::Floating),
    ("planar", UrdfJointKind::Planar),
    ("spherical", UrdfJointKind::Spherical),
];

/// Options controlling URDF root placement and prefixing (`mjXURDF::Parse` overload).
#[derive(Clone, Debug, PartialEq)]
pub struct UrdfOptions {
    /// Optional prefix prepended as `"{prefix}/{name}"` to link/joint/geom names.
    pub prefix: String,
    /// Base link override position (`[0, 0, 0]` default).
    pub pos: [f64; 3],
    /// Base link override quaternion `[w, x, y, z]` (`[1, 0, 0, 0]` default).
    pub quat: [f64; 4],
    /// When `true` (default, matching `mj_loadXML`), base links remain static without an implicit freejoint.
    pub static_body: bool,
}

impl Default for UrdfOptions {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            static_body: true,
        }
    }
}

/// Parse a URDF `<robot>` XML string into an [`MjSpec`].
pub fn parse_urdf_str(xml: &str) -> Result<MjSpec, XmlError> {
    parse_urdf_str_with_options(xml, "", &UrdfOptions::default())
}

/// Parse a URDF `<robot>` XML string with explicit directory context and [`UrdfOptions`].
pub fn parse_urdf_str_with_options(
    xml: &str,
    modelfiledir: &str,
    opts: &UrdfOptions,
) -> Result<MjSpec, XmlError> {
    let doc = XmlDoc::parse(xml)?;
    if !doc.root.tag.eq_ignore_ascii_case("robot") {
        return Err(XmlError::at_elem(
            &doc.root,
            format!("expected <robot> root element, got <{}>", doc.root.tag),
        ));
    }
    parse_urdf_root(&doc.root, modelfiledir, opts)
}

/// Parse a URDF `<robot>` file from `vfs` or disk into an [`MjSpec`].
pub fn parse_urdf_file(path: impl AsRef<Path>, vfs: Option<&MjVfs>) -> Result<MjSpec, XmlError> {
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
    parse_urdf_str_with_options(&xml, &reduced.dir(), &UrdfOptions::default())
}

/// Parse an already-parsed `<robot>` DOM root into an [`MjSpec`] (`xml.cc:288-299`).
pub(crate) fn parse_urdf_root(
    root: &XmlElement,
    modelfiledir: &str,
    opts: &UrdfOptions,
) -> Result<MjSpec, XmlError> {
    let mut spec = MjSpec::default();
    modelfiledir.clone_into(&mut spec.modelfiledir);
    // URDF defaults matching `src/xml/xml.cc:294-295`.
    spec.compiler.fusestatic = true;
    spec.compiler.discardvisual = true;

    let mut parser = UrdfParser::new(spec, &opts.prefix);
    parser.parse(root, opts)?;
    Ok(parser.spec)
}

struct UrdfMimic {
    follower: String,
    driver: String,
    multiplier: f64,
    offset: f64,
}

struct UrdfParser {
    spec: MjSpec,
    prefix: String,
    ur_name: Vec<String>,
    ur_parent: Vec<Option<usize>>,
    ur_children: Vec<Vec<usize>>,
    ur_mat: Vec<(String, [f32; 4])>,
    ur_geom_names: HashSet<String>,
    meshes: HashMap<String, Vec<usize>>,
    ur_mimic: Vec<UrdfMimic>,
}

impl UrdfParser {
    fn new(spec: MjSpec, prefix: &str) -> Self {
        Self {
            spec,
            prefix: prefix.to_owned(),
            ur_name: Vec::new(),
            ur_parent: Vec::new(),
            ur_children: Vec::new(),
            ur_mat: Vec::new(),
            ur_geom_names: HashSet::new(),
            meshes: HashMap::new(),
            ur_mimic: Vec::new(),
        }
    }

    fn prefixed(&self, name: &str) -> String {
        if name.is_empty() || self.prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{}/{name}", self.prefix)
        }
    }

    fn find_link(&self, name: &str) -> Option<usize> {
        self.ur_name.iter().position(|n| n == name)
    }

    fn add_link(&mut self, name: String) -> Result<(), XmlError> {
        if self.find_link(&name).is_some() {
            return Err(XmlError::new(format!("repeated URDF name: {name}")));
        }
        self.ur_name.push(name);
        self.ur_parent.push(None);
        self.ur_children.push(Vec::new());
        Ok(())
    }

    fn parse(&mut self, root: &XmlElement, opts: &UrdfOptions) -> Result<(), XmlError> {
        // Optional `<mujoco>` block (`xml_urdf.cc:96-104`).
        if let Some(mjc) = root.find_sub_elem("mujoco", false)? {
            if let Some(sec) = mjc.find_sub_elem("compiler", false)? {
                parse_compiler(sec, &mut self.spec)?;
            }
            if let Some(sec) = mjc.find_sub_elem("option", false)? {
                let mut opt = self.spec.option;
                parse_option(sec, &mut self.spec, &mut opt)?;
                self.spec.option = opt;
            }
            if let Some(sec) = mjc.find_sub_elem("size", false)? {
                parse_size(sec, &mut self.spec)?;
            }
        }

        // Enforce radians for URDF (`xml_urdf.cc:107`).
        self.spec.compiler.degree = false;

        if let Some(mname) = root.attr("name") {
            mname.clone_into(&mut self.spec.modelname);
        }

        // Recursively register all named `<material>` colors.
        self.collect_materials(root)?;

        // Collect all `<link>` names.
        for elem in root.child_elements() {
            if elem.tag == "link" {
                let raw = read_attr_str(elem, "name", true)?.expect("required");
                let name = self.prefixed(raw);
                self.add_link(name)?;
            }
        }

        // Collect parent-child relationships from `<joint>` elements.
        for elem in root.child_elements() {
            if elem.tag == "joint" {
                let par_el = elem.find_sub_elem("parent", true)?.expect("required");
                let par_raw = read_attr_str(par_el, "link", true)?.expect("required");
                let par_name = self.prefixed(par_raw);
                let id_parent = self.find_link(&par_name);

                let child_el = elem.find_sub_elem("child", true)?.expect("required");
                let child_raw = read_attr_str(child_el, "link", true)?.expect("required");
                let child_name = self.prefixed(child_raw);
                let id_child = self.find_link(&child_name);

                let (Some(ip), Some(ic)) = (id_parent, id_child) else {
                    return Err(XmlError::at_elem(
                        elem,
                        "URDF joint parent or child missing",
                    ));
                };
                if ip == ic {
                    return Err(XmlError::at_elem(
                        elem,
                        format!(
                            "URDF joint creates self-cycle on link '{}'",
                            self.ur_name[ic]
                        ),
                    ));
                }
                if self.ur_parent[ic].is_some() {
                    return Err(XmlError::at_elem(
                        elem,
                        format!("URDF body has multiple parents: {}", self.ur_name[ic]),
                    ));
                }
                self.ur_parent[ic] = Some(ip);
                self.ur_children[ip].push(ic);
            }
        }

        // Build body hierarchy iteratively and detect kinematic cycles.
        let mut visited = vec![false; self.ur_name.len()];
        for i in 0..self.ur_name.len() {
            if self.ur_parent[i].is_none() {
                self.add_to_tree_iterative(i, &mut visited)?;
            }
        }
        if visited.iter().any(|&v| !v) {
            return Err(XmlError::at_elem(
                root,
                "URDF kinematic graph contains a cycle",
            ));
        }

        // Parse `<link>` elements.
        for elem in root.child_elements() {
            if elem.tag == "link" {
                self.parse_link(elem)?;
            }
        }

        // Parse `<joint>` elements.
        for elem in root.child_elements() {
            if elem.tag == "joint" {
                self.parse_joint(elem)?;
            }
        }

        // Convert `<mimic>` entries into `EqualityType::Joint` (`xml_urdf.cc:196-217`).
        let mimics = core::mem::take(&mut self.ur_mimic);
        for m in mimics {
            if is_hinge_or_slide(&self.spec.world, &m.follower)
                && is_hinge_or_slide(&self.spec.world, &m.driver)
            {
                let mut eq = EqualitySpec {
                    kind: EqualityType::Joint,
                    name1: m.follower,
                    name2: m.driver,
                    ..EqualitySpec::default()
                };
                eq.data[0] = m.offset;
                eq.data[1] = m.multiplier;
                self.spec.equalities.push(eq);
            }
        }

        // Apply base-link pose overrides and optional freejoint (`xml_urdf.cc:220-235`).
        for i in 0..self.ur_name.len() {
            if self.ur_parent[i].is_none()
                && self.ur_name[i] != "world"
                && let Some(pbody) = find_body_mut(&mut self.spec.world, &self.ur_name[i])
            {
                pbody.pos = opts.pos;
                pbody.quat = opts.quat;
                if !opts.static_body && pbody.mass > 0.0 {
                    let mut fj = JointSpec {
                        name: format!("{}_free_joint", self.ur_name[i]),
                        kind: JointType::Free,
                        ..JointSpec::default()
                    };
                    fj.axis = [0.0, 0.0, 1.0];
                    pbody.add_joint(fj);
                }
            }
        }

        Ok(())
    }

    fn add_to_tree_iterative(
        &mut self,
        root_idx: usize,
        visited: &mut [bool],
    ) -> Result<(), XmlError> {
        let mut stack = vec![root_idx];
        while let Some(n) = stack.pop() {
            if visited[n] {
                return Err(XmlError::new(format!(
                    "URDF kinematic cycle detected at link '{}'",
                    self.ur_name[n]
                )));
            }
            visited[n] = true;

            if self.ur_name[n] != "world" {
                let parent_name = match self.ur_parent[n] {
                    Some(pidx) => self.ur_name[pidx].as_str(),
                    None => "world",
                };
                let parent = find_body_mut(&mut self.spec.world, parent_name).ok_or_else(|| {
                    XmlError::new(format!(
                        "URDF body parent should already be in tree: {parent_name}"
                    ))
                })?;
                parent.add_body(BodySpec::new(&self.ur_name[n]));
            }

            for &child in self.ur_children[n].iter().rev() {
                stack.push(child);
            }
        }
        Ok(())
    }

    fn collect_materials(&mut self, root: &XmlElement) -> Result<(), XmlError> {
        let mut stack = vec![root];
        while let Some(elem) = stack.pop() {
            if elem.tag == "material"
                && let Some(name) = elem.attr("name")
                && !self.ur_mat.iter().any(|(n, _)| n == name)
                && let Some(color) = elem.find_sub_elem("color", false)?
            {
                let mut rgba = [0.0_f32; 4];
                read_f32_slice(color, "rgba", &mut rgba, true, true)?;
                self.ur_mat.push((name.to_owned(), rgba));
            }
            for child in elem.child_elements().into_iter().rev() {
                stack.push(child);
            }
        }
        Ok(())
    }

    fn parse_origin(origin_parent: &XmlElement) -> Result<([f64; 3], [f64; 4]), XmlError> {
        let mut pos = [0.0_f64; 3];
        let mut quat = [1.0, 0.0, 0.0, 0.0];
        if let Some(orig) = origin_parent.find_sub_elem("origin", false)? {
            read_f64_slice(orig, "xyz", &mut pos, false, true)?;
            let mut rpy = [0.0_f64; 3];
            if read_f64_slice(orig, "rpy", &mut rpy, false, true)? > 0 {
                let alt = Orientation {
                    kind: OrientationType::Euler,
                    euler: rpy,
                    ..Orientation::default()
                };
                resolve_orientation(&mut quat, false, *b"XYZ", &alt)
                    .map_err(|e| XmlError::at_elem(orig, e))?;
            }
        }
        Ok((pos, quat))
    }

    fn parse_link(&mut self, body_elem: &XmlElement) -> Result<(), XmlError> {
        let raw_name = read_attr_str(body_elem, "name", true)?.expect("required");
        let name = self.prefixed(raw_name);
        let is_world = name == "world";

        // Parse `<inertial>` first if present (`xml_urdf.cc:259-286`).
        let mut explicit_inertial = false;
        let mut ipos = [0.0_f64; 3];
        let mut iquat = [1.0, 0.0, 0.0, 0.0];
        let mut mass = 0.0_f64;
        let mut fullinertia = [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0];

        if let Some(inertial) = body_elem.find_sub_elem("inertial", false)? {
            explicit_inertial = true;
            (ipos, iquat) = Self::parse_origin(inertial)?;
            let mass_el = inertial.find_sub_elem("mass", true)?.expect("required");
            read_f64(mass_el, "value", &mut mass, true)?;
            let iner_el = inertial.find_sub_elem("inertia", true)?.expect("required");
            read_f64(iner_el, "ixx", &mut fullinertia[0], true)?;
            read_f64(iner_el, "iyy", &mut fullinertia[1], true)?;
            read_f64(iner_el, "izz", &mut fullinertia[2], true)?;
            read_f64(iner_el, "ixy", &mut fullinertia[3], true)?;
            read_f64(iner_el, "ixz", &mut fullinertia[4], true)?;
            read_f64(iner_el, "iyz", &mut fullinertia[5], true)?;
            if fullinertia.iter().all(|&v| v == 0.0) {
                fullinertia[0] = f64::NAN;
            }
        }

        if let Some(pbody) = find_body_mut(&mut self.spec.world, &name) {
            if explicit_inertial && !is_world {
                pbody.explicitinertial = true;
                pbody.ipos = ipos;
                pbody.iquat = iquat;
                pbody.mass = mass;
                pbody.fullinertia = fullinertia;
            }
            pbody.pos = [0.0; 3];
            pbody.quat = [1.0, 0.0, 0.0, 0.0];
        } else {
            return Err(XmlError::at_elem(body_elem, "URDF body not found"));
        }

        // Process `<visual>` and `<collision>` elements in document order (`xml_urdf.cc:293-344`).
        let mut rgba: Option<[f32; 4]> = None;
        for elem in body_elem.child_elements() {
            if elem.tag == "visual" {
                if let Some(mat) = elem.find_sub_elem("material", false)? {
                    if let Some(color) = mat.find_sub_elem("color", false)? {
                        let mut c = [0.0_f32; 4];
                        read_f32_slice(color, "rgba", &mut c, true, true)?;
                        rgba = Some(c);
                    } else {
                        let mat_name = read_attr_str(mat, "name", true)?.expect("required");
                        if let Some((_, c)) = self.ur_mat.iter().find(|(n, _)| n == mat_name) {
                            rgba = Some(*c);
                        }
                    }
                }
                if !self.spec.compiler.discardvisual {
                    let geom = self.build_urdf_geom(elem, false, rgba)?;
                    if let Some(pbody) = find_body_mut(&mut self.spec.world, &name) {
                        pbody.add_geom(geom);
                    }
                }
            } else if elem.tag == "collision" {
                let geom = self.build_urdf_geom(elem, true, rgba)?;
                if let Some(pbody) = find_body_mut(&mut self.spec.world, &name) {
                    pbody.add_geom(geom);
                }
            }
        }
        Ok(())
    }

    fn build_urdf_geom(
        &mut self,
        geom_elem: &XmlElement,
        collision: bool,
        rgba: Option<[f32; 4]>,
    ) -> Result<GeomSpec, XmlError> {
        let geom_node = geom_elem
            .find_sub_elem("geometry", true)?
            .expect("required");
        let mut g = GeomSpec {
            kind: GeomType::Box,
            info: format!("line {}", geom_elem.line),
            ..GeomSpec::default()
        };
        if collision {
            g.contype = 1;
            g.conaffinity = 1;
        } else {
            g.contype = 0;
            g.conaffinity = 0;
            g.group = 1;
            g.density = 0.0;
        }

        if let Some(temp) = geom_node.find_sub_elem("box", false)? {
            read_f64_slice(temp, "size", &mut g.size, true, true)?;
            for s in &mut g.size {
                *s *= 0.5;
            }
        } else if let Some(temp) = geom_node.find_sub_elem("cylinder", false)? {
            g.kind = GeomType::Cylinder;
            read_f64(temp, "radius", &mut g.size[0], true)?;
            read_f64(temp, "length", &mut g.size[1], true)?;
            g.size[1] *= 0.5;
        } else if let Some(temp) = geom_node.find_sub_elem("sphere", false)? {
            g.kind = GeomType::Sphere;
            read_f64(temp, "radius", &mut g.size[0], true)?;
        } else if let Some(temp) = geom_node.find_sub_elem("capsule", false)? {
            g.kind = GeomType::Capsule;
            read_f64(temp, "radius", &mut g.size[0], true)?;
            read_f64(temp, "length", &mut g.size[1], true)?;
            g.size[1] *= 0.5;
        } else if let Some(temp) = geom_node.find_sub_elem("mesh", false)? {
            g.kind = GeomType::Mesh;
            let mut meshfile = read_attr_str(temp, "filename", true)?
                .expect("required")
                .to_owned();
            let mut meshscale = [1.0_f64; 3];
            read_f64_slice(temp, "scale", &mut meshscale, false, true)?;

            if self.spec.strippath {
                meshfile = strip_local_path(&meshfile);
            }
            let base_name = FilePath::new(FilePath::new(&meshfile).strip_path()).strip_ext();

            // Reuse existing mesh with identical (file, scale) (`xml_urdf.cc:559-590`).
            let existing_idx = self.meshes.get(&base_name).and_then(|group| {
                group.iter().copied().find(|&idx| {
                    let m = &self.spec.meshes[idx];
                    m.file == meshfile
                        && m.scale
                            .iter()
                            .zip(&meshscale)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                })
            });

            let mesh_name = if let Some(idx) = existing_idx {
                self.spec.meshes[idx].name.clone()
            } else {
                let count = self.meshes.get(&base_name).map_or(0, Vec::len);
                let indexed_name = if count > 0 {
                    format!("{base_name}{count}")
                } else {
                    base_name.clone()
                };
                let mut unique = indexed_name.clone();
                let mut k = 1_usize;
                while self.spec.meshes.iter().any(|m| m.name == unique) {
                    unique = format!("{indexed_name}_{k}");
                    k += 1;
                }
                let mesh_idx = self.spec.meshes.len();
                self.spec.meshes.push(MeshSpec {
                    name: unique.clone(),
                    file: meshfile,
                    scale: meshscale,
                    info: format!("line {}", temp.line),
                    ..MeshSpec::default()
                });
                self.meshes.entry(base_name).or_default().push(mesh_idx);
                unique
            };
            g.meshname = mesh_name;
        } else {
            return Err(XmlError::at_elem(
                geom_node,
                "visual geometry specification not found",
            ));
        }

        let (pos, quat) = Self::parse_origin(geom_elem)?;
        g.pos = pos;
        g.quat = quat;

        if let Some(c) = rgba {
            g.rgba = c;
        }

        if let Some(raw_gname) = geom_elem.attr("name") {
            let gname = self.prefixed(raw_gname);
            if !self.ur_geom_names.contains(&gname) {
                g.name.clone_from(&gname);
                self.ur_geom_names.insert(gname);
            }
        }
        Ok(g)
    }

    fn parse_joint(&mut self, joint_elem: &XmlElement) -> Result<(), XmlError> {
        let jtype_str = read_attr_str(joint_elem, "type", true)?.expect("required");
        let jkind = find_key(URDF_JOINT_MAP, jtype_str).ok_or_else(|| {
            XmlError::at_elem(joint_elem, "invalid joint type in URDF joint definition")
        })?;
        let raw_jname = read_attr_str(joint_elem, "name", true)?.expect("required");
        let jntname = self.prefixed(raw_jname);

        let par_el = joint_elem.find_sub_elem("parent", true)?.expect("required");
        let par_name = self.prefixed(read_attr_str(par_el, "link", true)?.expect("required"));
        if find_body_mut(&mut self.spec.world, &par_name).is_none() {
            return Err(XmlError::at_elem(
                par_el,
                "invalid parent name in URDF joint definition",
            ));
        }

        let child_el = joint_elem.find_sub_elem("child", true)?.expect("required");
        let child_name = self.prefixed(read_attr_str(child_el, "link", true)?.expect("required"));

        let (pos, quat) = Self::parse_origin(joint_elem)?;
        let mut axis = [1.0, 0.0, 0.0];
        if let Some(ax_el) = joint_elem.find_sub_elem("axis", false)? {
            read_f64_slice(ax_el, "xyz", &mut axis, true, true)?;
        }

        let pbody = find_body_mut(&mut self.spec.world, &child_name).ok_or_else(|| {
            XmlError::at_elem(child_el, "invalid child name in URDF joint definition")
        })?;
        pbody.pos = pos;
        pbody.quat = quat;

        if jkind == UrdfJointKind::Fixed {
            return Ok(());
        }

        let make_jnt = |name: String, kind: JointType, jaxis: Option<[f64; 3]>| -> JointSpec {
            let mut j = JointSpec {
                name,
                kind,
                info: format!("line {}", joint_elem.line),
                ..JointSpec::default()
            };
            if let Some(ax) = jaxis {
                j.pos = [0.0; 3];
                j.axis = ax;
            }
            j
        };

        let mut created: Vec<JointSpec> = match jkind {
            UrdfJointKind::Revolute | UrdfJointKind::Continuous => {
                vec![make_jnt(jntname.clone(), JointType::Hinge, Some(axis))]
            }
            UrdfJointKind::Prismatic => {
                vec![make_jnt(jntname.clone(), JointType::Slide, Some(axis))]
            }
            UrdfJointKind::Floating => {
                vec![make_jnt(jntname.clone(), JointType::Free, None)]
            }
            UrdfJointKind::Planar => {
                let q = z2quat(axis);
                let mat = quat2mat(q);
                let axis_x = [mat[0], mat[3], mat[6]];
                let axis_y = [mat[1], mat[4], mat[7]];
                vec![
                    make_jnt(format!("{jntname}_TX"), JointType::Slide, Some(axis_x)),
                    make_jnt(format!("{jntname}_TY"), JointType::Slide, Some(axis_y)),
                    make_jnt(format!("{jntname}_RZ"), JointType::Hinge, Some(axis)),
                ]
            }
            UrdfJointKind::Spherical => {
                vec![make_jnt(jntname.clone(), JointType::Ball, Some(axis))]
            }
            UrdfJointKind::Fixed => unreachable!(),
        };

        // `<dynamics>` (`xml_urdf.cc:439-449`).
        if let Some(dyn_el) = joint_elem.find_sub_elem("dynamics", false)? {
            read_f64(dyn_el, "damping", &mut created[0].damping[0], false)?;
            read_f64(dyn_el, "friction", &mut created[0].frictionloss, false)?;
            let damp = created[0].damping;
            let fric = created[0].frictionloss;
            for j in created.iter_mut().skip(1) {
                j.damping = damp;
                j.frictionloss = fric;
            }
        }

        // `<limit>` (`xml_urdf.cc:452-474`).
        if let Some(lim_el) = joint_elem.find_sub_elem("limit", false)? {
            if jkind == UrdfJointKind::Continuous {
                created[0].limited = Limited::False;
            } else {
                let has_lower = read_f64(lim_el, "lower", &mut created[0].range[0], false)?;
                let has_upper = read_f64(lim_el, "upper", &mut created[0].range[1], false)?;
                let bad_range =
                    (has_lower != has_upper) || created[0].range[0] >= created[0].range[1];
                if bad_range {
                    created[0].limited = Limited::False;
                }
            }
            let mut effort = 0.0_f64;
            read_f64(lim_el, "effort", &mut effort, false)?;
            effort = effort.abs();
            if effort > 0.0 {
                created[0].actfrcrange = [-effort, effort];
            }
        }

        // `<mimic>` (`xml_urdf.cc:478-485`).
        let mut pending_mimic: Option<UrdfMimic> = None;
        if let Some(mim_el) = joint_elem.find_sub_elem("mimic", false)? {
            let target = read_attr_str(mim_el, "joint", true)?.expect("required");
            let mut multiplier = 1.0_f64;
            let mut offset = 0.0_f64;
            read_f64(mim_el, "multiplier", &mut multiplier, false)?;
            read_f64(mim_el, "offset", &mut offset, false)?;
            let driver = if target.is_empty() || self.prefix.is_empty() {
                target.to_owned()
            } else {
                format!("{}/{target}", self.prefix)
            };
            pending_mimic = Some(UrdfMimic {
                follower: jntname,
                driver,
                multiplier,
                offset,
            });
        }

        for j in created {
            pbody.add_joint(j);
        }
        if let Some(m) = pending_mimic {
            self.ur_mimic.push(m);
        }
        Ok(())
    }
}

/// Mirror `mjuu_stripLocalPath` (`user_util.cc`): strip directory unless a URI scheme prefix exists.
fn strip_local_path(path: &str) -> String {
    if let Some(colon) = path.find("://") {
        // Strip ROS `package://pkg/...` down to filename when strippath is requested.
        let after = &path[colon + 3..];
        FilePath::new(after).strip_path().to_owned()
    } else {
        FilePath::new(path).strip_path().to_owned()
    }
}

fn is_hinge_or_slide(world: &BodySpec, joint_name: &str) -> bool {
    let mut stack = vec![world];
    while let Some(b) = stack.pop() {
        for j in &b.joints {
            if j.name == joint_name {
                return matches!(j.kind, JointType::Hinge | JointType::Slide);
            }
        }
        for c in &b.bodies {
            stack.push(c);
        }
    }
    false
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Hierarchical default classes (`mjCDef`), spec attachment, `<replicate>` expansion,
//! `DiscardVisual`, `FuseStatic`, and iterative kinematic-tree depth validation (`D-TREE-DEPTH`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::collections::{HashMap, HashSet};
use std::fmt;

use mujoco_types::{
    CtrlChart, DynType, GainType, MJ_MINVAL, MjOption, MjVisual, ObjType, SensorType, SleepPolicy,
    TrnType, WrapType, ctrl_input, real_to_f64,
};

use crate::compile::resolve_tree_inertials;
use crate::spec::{
    ActuatorSpec, BodySpec, CameraSpec, Conflict, EqualitySpec, FlexSpec, FrameSpec, GeomSpec,
    InertiaFromGeom, JointSpec, KeySpec, LightSpec, MAX_TREE_DEPTH, MaterialSpec, MeshSpec, MjSpec,
    Orientation, OrientationType, PairSpec, SiteSpec, TendonSpec, TextureSpec, USER_EPS,
    frame_accum, global_inertia, is_defined, offcenter_inertia, resolve_orientation,
};
use crate::vfs::MjVfs;

/// Error returned by `MjSpec` structural operations or compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecError {
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional element name or XML line info associated with the error.
    pub info: String,
}

impl SpecError {
    /// Create a new [`SpecError`] with a message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            info: String::new(),
        }
    }

    /// Attach element diagnostic context to this error.
    #[must_use]
    pub fn with_info(mut self, info: impl Into<String>) -> Self {
        self.info = info.into();
        self
    }
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.info.is_empty() {
            f.write_str(&self.message)
        } else {
            write!(f, "{} ({})", self.message, self.info)
        }
    }
}

impl std::error::Error for SpecError {}

/// Single named default class (`mjCDef` / `mjsDefault`).
#[derive(Clone, Debug, PartialEq)]
pub struct DefaultClass {
    /// Unique class name (`"main"` for the root class).
    pub name: String,
    /// Parent class name (`None` only for `"main"`).
    pub parent: Option<String>,
    /// Joint defaults.
    pub joint: JointSpec,
    /// Geom defaults.
    pub geom: GeomSpec,
    /// Site defaults.
    pub site: SiteSpec,
    /// Camera defaults.
    pub camera: CameraSpec,
    /// Light defaults.
    pub light: LightSpec,
    /// Flex defaults.
    pub flex: FlexSpec,
    /// Mesh defaults.
    pub mesh: MeshSpec,
    /// Texture defaults.
    pub texture: TextureSpec,
    /// Material defaults.
    pub material: MaterialSpec,
    /// Pair defaults.
    pub pair: PairSpec,
    /// Equality defaults.
    pub equality: EqualitySpec,
    /// Tendon defaults.
    pub tendon: TendonSpec,
    /// Actuator defaults.
    pub actuator: ActuatorSpec,
}

impl DefaultClass {
    /// Construct the root `"main"` default class matching `user_init.c`.
    #[must_use]
    pub fn root_main() -> Self {
        Self {
            name: "main".to_owned(),
            parent: None,
            joint: JointSpec::default(),
            geom: GeomSpec::default(),
            site: SiteSpec::default(),
            camera: CameraSpec::default(),
            light: LightSpec::default(),
            flex: FlexSpec::default(),
            mesh: MeshSpec::default(),
            texture: TextureSpec::default(),
            material: MaterialSpec::default(),
            pair: PairSpec::default(),
            equality: EqualitySpec::default(),
            tendon: TendonSpec::default(),
            actuator: ActuatorSpec::default(),
        }
    }
}

/// Tree of default classes owned by [`MjSpec`] (`defaults_[0]` is always `"main"`).
#[derive(Clone, Debug, PartialEq)]
pub struct DefaultTree {
    classes: Vec<DefaultClass>,
    index: HashMap<String, usize>,
}

impl Default for DefaultTree {
    fn default() -> Self {
        Self::new()
    }
}

impl DefaultTree {
    /// Create a default tree seeded with the root `"main"` class.
    #[must_use]
    pub fn new() -> Self {
        let mut index = HashMap::new();
        index.insert("main".to_owned(), 0);
        Self {
            classes: vec![DefaultClass::root_main()],
            index,
        }
    }

    /// Borrow the root `"main"` default class.
    #[must_use]
    pub fn main(&self) -> &DefaultClass {
        &self.classes[0]
    }

    /// Mutably borrow the root `"main"` default class.
    pub fn main_mut(&mut self) -> &mut DefaultClass {
        &mut self.classes[0]
    }

    /// Look up a default class by name.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<&DefaultClass> {
        self.index.get(name).map(|&i| &self.classes[i])
    }

    /// Mutably look up a default class by name.
    pub fn find_mut(&mut self, name: &str) -> Option<&mut DefaultClass> {
        self.index.get(name).copied().map(|i| &mut self.classes[i])
    }

    /// Resolve `name`, falling back to `"main"` if `name` is empty or absent.
    #[must_use]
    pub fn resolve_or_main(&self, name: &str) -> &DefaultClass {
        if name.is_empty() {
            self.main()
        } else {
            self.find(name).unwrap_or_else(|| self.main())
        }
    }

    /// All registered default classes in insertion order (`"main"` at index 0).
    #[must_use]
    pub fn classes(&self) -> &[DefaultClass] {
        &self.classes
    }

    /// Mutable slice of all registered default classes.
    pub fn classes_mut(&mut self) -> &mut [DefaultClass] {
        &mut self.classes
    }

    /// Add a new default class inheriting all fields from `parent` (or `"main"` if `None`).
    ///
    /// # Errors
    /// Returns [`SpecError`] if `name` is empty, already exists, or `parent` is unknown.
    pub fn add_default(
        &mut self,
        name: impl Into<String>,
        parent: Option<&str>,
    ) -> Result<&mut DefaultClass, SpecError> {
        let name = name.into();
        if name.is_empty() {
            return Err(SpecError::new("default class name cannot be empty"));
        }
        if self.index.contains_key(&name) {
            return Err(SpecError::new(format!(
                "repeated default class name '{name}'"
            )));
        }
        let parent_name = parent.unwrap_or("main");
        let &parent_idx = self.index.get(parent_name).ok_or_else(|| {
            SpecError::new(format!("unknown parent default class '{parent_name}'"))
        })?;
        let mut child = self.classes[parent_idx].clone();
        child.name.clone_from(&name);
        child.parent = Some(parent_name.to_owned());
        let idx = self.classes.len();
        self.classes.push(child);
        self.index.insert(name, idx);
        Ok(&mut self.classes[idx])
    }
}

// ------------------------------- Iterative Depth Guard (`D-TREE-DEPTH`) --------------------------

/// Validate that the kinematic body tree does not exceed [`MAX_TREE_DEPTH`] without recursion.
///
/// Prevents stack overflow on deeply nested programmatic or URDF/MJCF body chains (`D-TREE-DEPTH`).
///
/// # Errors
/// Returns [`SpecError`] if any body lies at depth `>= MAX_TREE_DEPTH`.
pub fn check_tree_depth(world: &BodySpec) -> Result<(), SpecError> {
    let mut stack: Vec<(&BodySpec, usize)> = vec![(world, 0)];
    while let Some((body, depth)) = stack.pop() {
        if depth >= MAX_TREE_DEPTH {
            return Err(SpecError::new(format!(
                "body tree depth limit ({MAX_TREE_DEPTH}) exceeded at body '{}'",
                body.name
            ))
            .with_info(body.info.clone()));
        }
        for child in body.bodies.iter().rev() {
            stack.push((child, depth + 1));
        }
    }
    Ok(())
}

// ------------------------------------ Namespacing & Attach ---------------------------------------

#[inline]
fn apply_affix(name: &str, prefix: &str, suffix: &str) -> String {
    if name.is_empty() {
        String::new()
    } else {
        format!("{prefix}{name}{suffix}")
    }
}

/// Apply `(prefix, suffix)` to every named element inside a body subtree iteratively (no recursion).
pub fn namespace_body_tree(root: &mut BodySpec, prefix: &str, suffix: &str, rename_root: bool) {
    if prefix.is_empty() && suffix.is_empty() {
        return;
    }
    let mut stack: Vec<(*mut BodySpec, bool)> = vec![(std::ptr::from_mut(root), rename_root)];
    // Iterative mutable traversal via index stack to keep `#![forbid(unsafe_code)]`.
    let _ = stack.pop();
    let mut paths: Vec<(Vec<usize>, bool)> = vec![(Vec::new(), rename_root)];
    while let Some((path, do_rename)) = paths.pop() {
        let mut cur = &mut *root;
        for &idx in &path {
            cur = &mut cur.bodies[idx];
        }
        if do_rename && cur.name != "world" {
            cur.name = apply_affix(&cur.name, prefix, suffix);
        }
        for f in &mut cur.frames {
            f.name = apply_affix(&f.name, prefix, suffix);
        }
        for j in &mut cur.joints {
            j.name = apply_affix(&j.name, prefix, suffix);
        }
        for g in &mut cur.geoms {
            g.name = apply_affix(&g.name, prefix, suffix);
        }
        for s in &mut cur.sites {
            s.name = apply_affix(&s.name, prefix, suffix);
        }
        for c in &mut cur.cameras {
            c.name = apply_affix(&c.name, prefix, suffix);
            if !c.targetbody.is_empty() && c.targetbody != "world" {
                c.targetbody = apply_affix(&c.targetbody, prefix, suffix);
            }
        }
        for l in &mut cur.lights {
            l.name = apply_affix(&l.name, prefix, suffix);
            if !l.targetbody.is_empty() && l.targetbody != "world" {
                l.targetbody = apply_affix(&l.targetbody, prefix, suffix);
            }
        }
        let nchild = cur.bodies.len();
        for idx in (0..nchild).rev() {
            let mut next = path.clone();
            next.push(idx);
            paths.push((next, true));
        }
    }
}

/// Format `<replicate>` suffix matching `xml_native_reader.cc:UpdateString`.
#[must_use]
pub fn replicate_suffix(separator: &str, count: usize, index: usize) -> String {
    let mut width = 1_usize;
    let mut v = count;
    while v >= 10 {
        v /= 10;
        width += 1;
    }
    format!("{separator}{index:0width$}")
}

/// Options for [`replicate_into_body`] (`<replicate>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplicateOptions<'a> {
    /// Number of copies (`count`).
    pub count: usize,
    /// Per-step translation offset (`offset`).
    pub offset: [f64; 3],
    /// Per-step Euler increment (`euler`, in spec degree/radian units).
    pub euler: [f64; 3],
    /// Separator inserted before the zero-padded copy index (`sep`).
    pub separator: &'a str,
}

/// Replicate a template body's children (bodies, frames, geoms, sites, cameras, lights) `count`
/// times into `target_body` (optionally inside `enclosing_frame`) with cumulative pose offsets.
///
/// Mirrors `<replicate>` in `src/xml/xml_native_reader.cc:2090-2156`.
///
/// # Errors
/// Returns [`SpecError`] if `template` contains direct joints or orientation resolution fails.
pub fn replicate_into_body(
    target_body: &mut BodySpec,
    enclosing_frame: Option<usize>,
    template: &BodySpec,
    degree: bool,
    eulerseq: [u8; 3],
    opts: ReplicateOptions<'_>,
) -> Result<(), SpecError> {
    if !template.joints.is_empty() {
        return Err(SpecError::new(
            "joint cannot be a direct child of replicate",
        ));
    }
    let mut alt = Orientation {
        kind: OrientationType::Euler,
        euler: opts.euler,
        ..Orientation::default()
    };
    let mut rotation = [1.0, 0.0, 0.0, 0.0];
    resolve_orientation(&mut rotation, degree, eulerseq, &alt).map_err(SpecError::new)?;

    let mut pos = [0.0; 3];
    let mut quat = [1.0, 0.0, 0.0, 0.0];

    for i in 0..opts.count {
        alt.euler = [
            (i as f64) * opts.euler[0],
            (i as f64) * opts.euler[1],
            (i as f64) * opts.euler[2],
        ];
        resolve_orientation(&mut quat, degree, eulerseq, &alt).map_err(SpecError::new)?;

        let pframe_idx = target_body.add_frame(FrameSpec {
            parent_frame: enclosing_frame,
            pos,
            quat,
            ..FrameSpec::default()
        });

        let suffix = replicate_suffix(opts.separator, opts.count, i);
        attach_body_contents_to_frame(target_body, pframe_idx, template, "", &suffix);

        frame_accum(&mut pos, &mut quat, opts.offset, rotation);
    }
    Ok(())
}

/// Deep-copy all children of `src_body` into `dst_body` attached under `dst_frame_idx`,
/// remapping local frame indices and applying `(prefix, suffix)`.
fn attach_body_contents_to_frame(
    dst_body: &mut BodySpec,
    dst_frame_idx: usize,
    src_body: &BodySpec,
    prefix: &str,
    suffix: &str,
) {
    let base_frame = dst_body.frames.len();
    for f in &src_body.frames {
        let mut nf = f.clone();
        nf.name = apply_affix(&nf.name, prefix, suffix);
        nf.parent_frame = Some(match f.parent_frame {
            Some(idx) => base_frame + idx,
            None => dst_frame_idx,
        });
        dst_body.frames.push(nf);
    }
    let remap_frame = |f: Option<usize>| -> Option<usize> {
        Some(match f {
            Some(idx) => base_frame + idx,
            None => dst_frame_idx,
        })
    };
    for b in &src_body.bodies {
        let mut nb = b.clone();
        namespace_body_tree(&mut nb, prefix, suffix, true);
        nb.frame = remap_frame(b.frame);
        dst_body.bodies.push(nb);
    }
    for j in &src_body.joints {
        let mut nj = j.clone();
        nj.name = apply_affix(&nj.name, prefix, suffix);
        nj.frame = remap_frame(j.frame);
        dst_body.joints.push(nj);
    }
    for g in &src_body.geoms {
        let mut ng = g.clone();
        ng.name = apply_affix(&ng.name, prefix, suffix);
        ng.frame = remap_frame(g.frame);
        dst_body.geoms.push(ng);
    }
    for s in &src_body.sites {
        let mut ns = s.clone();
        ns.name = apply_affix(&ns.name, prefix, suffix);
        ns.frame = remap_frame(s.frame);
        dst_body.sites.push(ns);
    }
    for c in &src_body.cameras {
        let mut nc = c.clone();
        nc.name = apply_affix(&nc.name, prefix, suffix);
        if !nc.targetbody.is_empty() && nc.targetbody != "world" {
            nc.targetbody = apply_affix(&nc.targetbody, prefix, suffix);
        }
        nc.frame = remap_frame(c.frame);
        dst_body.cameras.push(nc);
    }
    for l in &src_body.lights {
        let mut nl = l.clone();
        nl.name = apply_affix(&nl.name, prefix, suffix);
        if !nl.targetbody.is_empty() && nl.targetbody != "world" {
            nl.targetbody = apply_affix(&nl.targetbody, prefix, suffix);
        }
        nl.frame = remap_frame(l.frame);
        dst_body.lights.push(nl);
    }
}

/// Find a mutable body in `world` by name iteratively (`None` if not found).
pub fn find_body_mut<'a>(world: &'a mut BodySpec, name: &str) -> Option<&'a mut BodySpec> {
    let mut path_stack: Vec<Vec<usize>> = vec![Vec::new()];
    let mut found_path: Option<Vec<usize>> = None;
    while let Some(path) = path_stack.pop() {
        let mut cur = &*world;
        for &idx in &path {
            cur = &cur.bodies[idx];
        }
        if cur.name == name {
            found_path = Some(path);
            break;
        }
        for idx in (0..cur.bodies.len()).rev() {
            let mut next = path.clone();
            next.push(idx);
            path_stack.push(next);
        }
    }
    let path = found_path?;
    let mut cur = world;
    for idx in path {
        cur = &mut cur.bodies[idx];
    }
    Some(cur)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MergePolicy {
    Min,
    Max,
    Error,
}

struct ConflictResolver<'a> {
    mode: Conflict,
    p_authored: &'a std::collections::BTreeSet<String>,
    c_authored: &'a std::collections::BTreeSet<String>,
    newly_authored: Vec<String>,
    errs: Vec<String>,
    warnings: Vec<String>,
}

impl<'a> ConflictResolver<'a> {
    fn new(
        mode: Conflict,
        p_authored: &'a std::collections::BTreeSet<String>,
        c_authored: &'a std::collections::BTreeSet<String>,
    ) -> Self {
        Self {
            mode,
            p_authored,
            c_authored,
            newly_authored: Vec::new(),
            errs: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn real(
        &mut self,
        name: &str,
        pval: &mut mujoco_types::Real,
        cval: mujoco_types::Real,
        dval: mujoco_types::Real,
        merge: MergePolicy,
    ) {
        let p = real_to_f64(*pval);
        let c = real_to_f64(cval);
        let d = real_to_f64(dval);
        let child_authored = self.c_authored.contains(name) || (c - d).abs() > 1e-15;
        if !child_authored {
            return;
        }
        if (p - c).abs() <= 1e-15 {
            if self.mode == Conflict::Merge {
                self.newly_authored.push(name.to_owned());
            }
            return;
        }
        let parent_authored = self.p_authored.contains(name) || (p - d).abs() > 1e-15;
        let prefix = format!("{name}: parent has {p}, child has {c}");
        if !parent_authored {
            if self.mode == Conflict::Merge {
                *pval = cval;
                self.newly_authored.push(name.to_owned());
                self.warnings
                    .push(format!("{prefix}, adopting child value"));
            } else {
                self.warnings
                    .push(format!("{prefix}, keeping parent value"));
            }
            return;
        }
        match self.mode {
            Conflict::Warning => self
                .warnings
                .push(format!("{prefix}, keeping parent value")),
            Conflict::Error => self.errs.push(prefix),
            Conflict::Merge => match merge {
                MergePolicy::Error => self.errs.push(prefix),
                MergePolicy::Min => {
                    *pval = (*pval).min(cval);
                    self.newly_authored.push(name.to_owned());
                    self.warnings.push(format!("{prefix}, taking the minimum"));
                }
                MergePolicy::Max => {
                    *pval = (*pval).max(cval);
                    self.newly_authored.push(name.to_owned());
                    self.warnings.push(format!("{prefix}, taking the maximum"));
                }
            },
        }
    }

    fn f32(&mut self, name: &str, pval: &mut f32, cval: f32, dval: f32, merge: MergePolicy) {
        let child_authored = self.c_authored.contains(name) || (cval - dval).abs() > 1e-7;
        if !child_authored {
            return;
        }
        if (*pval - cval).abs() <= 1e-7 {
            if self.mode == Conflict::Merge {
                self.newly_authored.push(name.to_owned());
            }
            return;
        }
        let parent_authored = self.p_authored.contains(name) || (*pval - dval).abs() > 1e-7;
        let prefix = format!("{name}: parent has {pval}, child has {cval}");
        if !parent_authored {
            if self.mode == Conflict::Merge {
                *pval = cval;
                self.newly_authored.push(name.to_owned());
                self.warnings
                    .push(format!("{prefix}, adopting child value"));
            } else {
                self.warnings
                    .push(format!("{prefix}, keeping parent value"));
            }
            return;
        }
        match self.mode {
            Conflict::Warning => self
                .warnings
                .push(format!("{prefix}, keeping parent value")),
            Conflict::Error => self.errs.push(prefix),
            Conflict::Merge => match merge {
                MergePolicy::Error => self.errs.push(prefix),
                MergePolicy::Min => {
                    *pval = (*pval).min(cval);
                    self.newly_authored.push(name.to_owned());
                    self.warnings.push(format!("{prefix}, taking the minimum"));
                }
                MergePolicy::Max => {
                    *pval = (*pval).max(cval);
                    self.newly_authored.push(name.to_owned());
                    self.warnings.push(format!("{prefix}, taking the maximum"));
                }
            },
        }
    }

    fn i64(&mut self, name: &str, pval: &mut i64, cval: i64, dval: i64, merge: MergePolicy) {
        let child_authored = self.c_authored.contains(name) || cval != dval;
        if !child_authored {
            return;
        }
        if *pval == cval {
            if self.mode == Conflict::Merge {
                self.newly_authored.push(name.to_owned());
            }
            return;
        }
        let parent_authored = self.p_authored.contains(name) || *pval != dval;
        let prefix = format!("{name}: parent has {pval}, child has {cval}");
        if !parent_authored {
            if self.mode == Conflict::Merge {
                *pval = cval;
                self.newly_authored.push(name.to_owned());
                self.warnings
                    .push(format!("{prefix}, adopting child value"));
            } else {
                self.warnings
                    .push(format!("{prefix}, keeping parent value"));
            }
            return;
        }
        match self.mode {
            Conflict::Warning => self
                .warnings
                .push(format!("{prefix}, keeping parent value")),
            Conflict::Error => self.errs.push(prefix),
            Conflict::Merge => match merge {
                MergePolicy::Error => self.errs.push(prefix),
                MergePolicy::Min => {
                    *pval = (*pval).min(cval);
                    self.newly_authored.push(name.to_owned());
                    self.warnings.push(format!("{prefix}, taking the minimum"));
                }
                MergePolicy::Max => {
                    *pval = (*pval).max(cval);
                    self.newly_authored.push(name.to_owned());
                    self.warnings.push(format!("{prefix}, taking the maximum"));
                }
            },
        }
    }

    fn i32(&mut self, name: &str, pval: &mut i32, cval: i32, dval: i32, merge: MergePolicy) {
        let mut p64 = i64::from(*pval);
        self.i64(name, &mut p64, i64::from(cval), i64::from(dval), merge);
        *pval = p64 as i32;
    }

    fn real_arr(
        &mut self,
        name: &str,
        pval: &mut [mujoco_types::Real],
        cval: &[mujoco_types::Real],
        dval: &[mujoco_types::Real],
    ) {
        let child_authored = self.c_authored.contains(name)
            || cval
                .iter()
                .zip(dval)
                .any(|(&c, &d)| (real_to_f64(c) - real_to_f64(d)).abs() > 1e-15);
        if !child_authored {
            return;
        }
        let equal = pval
            .iter()
            .zip(cval)
            .all(|(&p, &c)| (real_to_f64(p) - real_to_f64(c)).abs() <= 1e-15);
        if equal {
            if self.mode == Conflict::Merge {
                self.newly_authored.push(name.to_owned());
            }
            return;
        }
        let parent_authored = self.p_authored.contains(name)
            || pval
                .iter()
                .zip(dval)
                .any(|(&p, &d)| (real_to_f64(p) - real_to_f64(d)).abs() > 1e-15);
        let prefix = format!("{name}: attach conflict");
        if !parent_authored {
            if self.mode == Conflict::Merge {
                pval.copy_from_slice(cval);
                self.newly_authored.push(name.to_owned());
                self.warnings
                    .push(format!("{prefix}, adopting child value"));
            } else {
                self.warnings
                    .push(format!("{prefix}, keeping parent value"));
            }
            return;
        }
        match self.mode {
            Conflict::Warning => self
                .warnings
                .push(format!("{prefix}, keeping parent value")),
            Conflict::Merge | Conflict::Error => self.errs.push(prefix),
        }
    }

    fn bitfield(&mut self, name: &str, pval: &mut i32, cval: i32, pauth: &mut i32, cauth: i32) {
        let child_mask = cauth | cval;
        if child_mask == 0 {
            return;
        }
        if self.mode == Conflict::Merge {
            let added = cval & !*pval;
            if added != 0 {
                self.warnings
                    .push(format!("{name}: added bits {added:#x} from child"));
            }
            *pval |= cval;
            *pauth |= child_mask;
            return;
        }
        let parent_mask = *pauth | *pval;
        let diff = (*pval ^ cval) & (parent_mask & child_mask);
        if diff != 0 {
            let msg = format!("{name}: parent {:#x}, child {:#x}", *pval, cval);
            if self.mode == Conflict::Error {
                self.errs.push(msg);
            } else {
                self.warnings.push(format!("{msg}, keeping parent"));
            }
        }
    }
}

fn resolve_conflicts(parent: &mut MjSpec, child: &MjSpec) -> Result<Vec<String>, SpecError> {
    let mut r = ConflictResolver::new(
        parent.compiler.conflict,
        &parent.authored_fields,
        &child.authored_fields,
    );
    let mut new_opt = parent.option;
    let mut new_auth = parent.authored;
    let mut new_vis = parent.visual;
    let mut new_memory = parent.memory;
    let mut new_njmax = parent.njmax;
    let mut new_nconmax = parent.nconmax;
    let mut new_nuserdata = parent.nuserdata;
    let mut new_nkey = parent.nkey;
    let mut new_nuser_body = parent.nuser_body;
    let mut new_nuser_jnt = parent.nuser_jnt;
    let mut new_nuser_geom = parent.nuser_geom;
    let mut new_nuser_site = parent.nuser_site;
    let mut new_nuser_cam = parent.nuser_cam;
    let mut new_nuser_tendon = parent.nuser_tendon;
    let mut new_nuser_actuator = parent.nuser_actuator;
    let mut new_nuser_sensor = parent.nuser_sensor;

    let dopt = MjOption::default();
    let co = &child.option;
    // Min-merge option scalars.
    r.real(
        "timestep",
        &mut new_opt.timestep,
        co.timestep,
        dopt.timestep,
        MergePolicy::Min,
    );
    r.real(
        "tolerance",
        &mut new_opt.tolerance,
        co.tolerance,
        dopt.tolerance,
        MergePolicy::Min,
    );
    r.real(
        "ls_tolerance",
        &mut new_opt.ls_tolerance,
        co.ls_tolerance,
        dopt.ls_tolerance,
        MergePolicy::Min,
    );
    r.real(
        "noslip_tolerance",
        &mut new_opt.noslip_tolerance,
        co.noslip_tolerance,
        dopt.noslip_tolerance,
        MergePolicy::Min,
    );
    r.real(
        "ccd_tolerance",
        &mut new_opt.ccd_tolerance,
        co.ccd_tolerance,
        dopt.ccd_tolerance,
        MergePolicy::Min,
    );
    r.real(
        "sleep_tolerance",
        &mut new_opt.sleep_tolerance,
        co.sleep_tolerance,
        dopt.sleep_tolerance,
        MergePolicy::Min,
    );
    // Max-merge option scalars.
    r.i32(
        "iterations",
        &mut new_opt.iterations,
        co.iterations,
        dopt.iterations,
        MergePolicy::Max,
    );
    r.i32(
        "ls_iterations",
        &mut new_opt.ls_iterations,
        co.ls_iterations,
        dopt.ls_iterations,
        MergePolicy::Max,
    );
    r.i32(
        "noslip_iterations",
        &mut new_opt.noslip_iterations,
        co.noslip_iterations,
        dopt.noslip_iterations,
        MergePolicy::Max,
    );
    r.i32(
        "ccd_iterations",
        &mut new_opt.ccd_iterations,
        co.ccd_iterations,
        dopt.ccd_iterations,
        MergePolicy::Max,
    );
    r.i32(
        "sdf_iterations",
        &mut new_opt.sdf_iterations,
        co.sdf_iterations,
        dopt.sdf_iterations,
        MergePolicy::Max,
    );
    r.i32(
        "sdf_initpoints",
        &mut new_opt.sdf_initpoints,
        co.sdf_initpoints,
        dopt.sdf_initpoints,
        MergePolicy::Max,
    );
    // Unmergeable option scalars.
    r.real(
        "impratio",
        &mut new_opt.impratio,
        co.impratio,
        dopt.impratio,
        MergePolicy::Error,
    );
    r.real(
        "density",
        &mut new_opt.density,
        co.density,
        dopt.density,
        MergePolicy::Error,
    );
    r.real(
        "viscosity",
        &mut new_opt.viscosity,
        co.viscosity,
        dopt.viscosity,
        MergePolicy::Error,
    );
    r.real(
        "o_margin",
        &mut new_opt.o_margin,
        co.o_margin,
        dopt.o_margin,
        MergePolicy::Error,
    );
    r.i32(
        "integrator",
        &mut new_opt.integrator,
        co.integrator,
        dopt.integrator,
        MergePolicy::Error,
    );
    r.i32(
        "cone",
        &mut new_opt.cone,
        co.cone,
        dopt.cone,
        MergePolicy::Error,
    );
    r.i32(
        "jacobian",
        &mut new_opt.jacobian,
        co.jacobian,
        dopt.jacobian,
        MergePolicy::Error,
    );
    r.i32(
        "solver",
        &mut new_opt.solver,
        co.solver,
        dopt.solver,
        MergePolicy::Error,
    );
    r.i32(
        "fricmix",
        &mut new_opt.fricmix,
        co.fricmix,
        dopt.fricmix,
        MergePolicy::Error,
    );
    r.i32(
        "solmix",
        &mut new_opt.solmix,
        co.solmix,
        dopt.solmix,
        MergePolicy::Error,
    );
    // Unmergeable option arrays.
    r.real_arr("gravity", &mut new_opt.gravity, &co.gravity, &dopt.gravity);
    r.real_arr("wind", &mut new_opt.wind, &co.wind, &dopt.wind);
    r.real_arr(
        "magnetic",
        &mut new_opt.magnetic,
        &co.magnetic,
        &dopt.magnetic,
    );
    r.real_arr(
        "o_solref",
        &mut new_opt.o_solref,
        &co.o_solref,
        &dopt.o_solref,
    );
    r.real_arr(
        "o_solimp",
        &mut new_opt.o_solimp,
        &co.o_solimp,
        &dopt.o_solimp,
    );
    r.real_arr(
        "o_friction",
        &mut new_opt.o_friction,
        &co.o_friction,
        &dopt.o_friction,
    );
    // Option bitfields.
    r.bitfield(
        "disableflags",
        &mut new_opt.disableflags,
        co.disableflags,
        &mut new_auth.disableflags,
        child.authored.disableflags,
    );
    r.bitfield(
        "enableflags",
        &mut new_opt.enableflags,
        co.enableflags,
        &mut new_auth.enableflags,
        child.authored.enableflags,
    );
    r.bitfield(
        "disableactuator",
        &mut new_opt.disableactuator,
        co.disableactuator,
        &mut new_auth.disableactuator,
        child.authored.disableactuator,
    );

    // Visual merge fields.
    let dvis = MjVisual::default();
    let cv = &child.visual;
    r.f32(
        "znear",
        &mut new_vis.map.znear,
        cv.map.znear,
        dvis.map.znear,
        MergePolicy::Min,
    );
    r.f32(
        "realtime",
        &mut new_vis.global.realtime,
        cv.global.realtime,
        dvis.global.realtime,
        MergePolicy::Min,
    );
    r.f32(
        "zfar",
        &mut new_vis.map.zfar,
        cv.map.zfar,
        dvis.map.zfar,
        MergePolicy::Max,
    );

    // Spec sizes.
    let dspec = MjSpec::default();
    r.i64(
        "memory",
        &mut new_memory,
        child.memory,
        dspec.memory,
        MergePolicy::Max,
    );
    r.i32(
        "njmax",
        &mut new_njmax,
        child.njmax,
        dspec.njmax,
        MergePolicy::Max,
    );
    r.i32(
        "nconmax",
        &mut new_nconmax,
        child.nconmax,
        dspec.nconmax,
        MergePolicy::Max,
    );
    r.i32(
        "nuserdata",
        &mut new_nuserdata,
        child.nuserdata,
        dspec.nuserdata,
        MergePolicy::Max,
    );
    r.i32(
        "nkey",
        &mut new_nkey,
        child.nkey,
        dspec.nkey,
        MergePolicy::Max,
    );
    r.i32(
        "nuser_body",
        &mut new_nuser_body,
        child.nuser_body,
        dspec.nuser_body,
        MergePolicy::Max,
    );
    r.i32(
        "nuser_jnt",
        &mut new_nuser_jnt,
        child.nuser_jnt,
        dspec.nuser_jnt,
        MergePolicy::Max,
    );
    r.i32(
        "nuser_geom",
        &mut new_nuser_geom,
        child.nuser_geom,
        dspec.nuser_geom,
        MergePolicy::Max,
    );
    r.i32(
        "nuser_site",
        &mut new_nuser_site,
        child.nuser_site,
        dspec.nuser_site,
        MergePolicy::Max,
    );
    r.i32(
        "nuser_cam",
        &mut new_nuser_cam,
        child.nuser_cam,
        dspec.nuser_cam,
        MergePolicy::Max,
    );
    r.i32(
        "nuser_tendon",
        &mut new_nuser_tendon,
        child.nuser_tendon,
        dspec.nuser_tendon,
        MergePolicy::Max,
    );
    r.i32(
        "nuser_actuator",
        &mut new_nuser_actuator,
        child.nuser_actuator,
        dspec.nuser_actuator,
        MergePolicy::Max,
    );
    r.i32(
        "nuser_sensor",
        &mut new_nuser_sensor,
        child.nuser_sensor,
        dspec.nuser_sensor,
        MergePolicy::Max,
    );

    if !r.errs.is_empty() {
        return Err(SpecError::new(format!(
            "attach conflict between '{}' and '{}': {}",
            parent.modelname,
            child.modelname,
            r.errs.join("; ")
        )));
    }

    let warnings = r.warnings;
    let newly_authored = r.newly_authored;
    parent.option = new_opt;
    parent.authored = new_auth;
    parent.visual = new_vis;
    parent.memory = new_memory;
    parent.njmax = new_njmax;
    parent.nconmax = new_nconmax;
    parent.nuserdata = new_nuserdata;
    parent.nkey = new_nkey;
    parent.nuser_body = new_nuser_body;
    parent.nuser_jnt = new_nuser_jnt;
    parent.nuser_geom = new_nuser_geom;
    parent.nuser_site = new_nuser_site;
    parent.nuser_cam = new_nuser_cam;
    parent.nuser_tendon = new_nuser_tendon;
    parent.nuser_actuator = new_nuser_actuator;
    parent.nuser_sensor = new_nuser_sensor;
    for field in newly_authored {
        parent.authored_fields.insert(field);
    }
    Ok(warnings)
}

fn spec_actuator_ctrlnum(a: &ActuatorSpec) -> usize {
    if a.gaintype == GainType::So3 {
        if a.ctrlspec == (CtrlChart::Quat as i32) {
            4
        } else {
            3
        }
    } else if matches!(a.gaintype, GainType::Pid | GainType::DcMotor) {
        if a.ctrlspec == ctrl_input::NONE {
            0
        } else if a.ctrlspec == 0 {
            1
        } else {
            a.ctrlspec.count_ones() as usize
        }
    } else {
        usize::from(a.ctrlspec != ctrl_input::NONE)
    }
}

fn spec_actuator_actdim(a: &ActuatorSpec) -> usize {
    if a.actdim >= 0 {
        a.actdim as usize
    } else {
        usize::from(a.dyntype != DynType::None)
    }
}

/// Snapshot `spec.keys` onto per-joint, per-actuator, and per-mocap-body pending maps so that
/// subtree extraction (`<attach body=.../>`) and cross-spec attachment preserve keyframes
/// matching C++ `mjCModel::SaveState` / `RestoreState`.
pub(crate) fn save_keyframes_to_elements(spec: &mut MjSpec, tag_prefix: &str) {
    if spec.keys.is_empty() {
        return;
    }
    let key_entries: Vec<(usize, KeySpec)> = spec.keys.iter().cloned().enumerate().collect();
    for (ki, key) in &key_entries {
        if key.pending_tag.is_some() {
            continue;
        }
        let tag = format!("{tag_prefix}__k{ki}_{}", key.name);
        // Walk bodies in pre-order to slice qpos, qvel, mpos, mquat.
        let mut qadr = 0_usize;
        let mut vadr = 0_usize;
        let mut madr = 0_usize;
        let mut paths: Vec<Vec<usize>> = vec![Vec::new()];
        while let Some(path) = paths.pop() {
            let mut cur = &mut spec.world;
            for &idx in &path {
                cur = &mut cur.bodies[idx];
            }
            if !path.is_empty() && cur.mocap {
                if key.mpos.len() >= 3 * (madr + 1) {
                    cur.pending_mpos.push((
                        tag.clone(),
                        [
                            key.mpos[3 * madr],
                            key.mpos[3 * madr + 1],
                            key.mpos[3 * madr + 2],
                        ],
                    ));
                }
                if key.mquat.len() >= 4 * (madr + 1) {
                    cur.pending_mquat.push((
                        tag.clone(),
                        [
                            key.mquat[4 * madr],
                            key.mquat[4 * madr + 1],
                            key.mquat[4 * madr + 2],
                            key.mquat[4 * madr + 3],
                        ],
                    ));
                }
                madr += 1;
            }
            for j in &mut cur.joints {
                let q_cnt = j.kind.nq();
                let v_cnt = j.kind.nv();
                if key.qpos.len() >= qadr + q_cnt {
                    j.pending_qpos
                        .push((tag.clone(), key.qpos[qadr..qadr + q_cnt].to_vec()));
                }
                if key.qvel.len() >= vadr + v_cnt {
                    j.pending_qvel
                        .push((tag.clone(), key.qvel[vadr..vadr + v_cnt].to_vec()));
                }
                qadr += q_cnt;
                vadr += v_cnt;
            }
            for idx in (0..cur.bodies.len()).rev() {
                let mut next = path.clone();
                next.push(idx);
                paths.push(next);
            }
        }
        // Walk actuators to slice act and ctrl.
        let mut aadr = 0_usize;
        let mut cadr = 0_usize;
        for a in &mut spec.actuators {
            let adim = spec_actuator_actdim(a);
            let cdim = spec_actuator_ctrlnum(a);
            if adim > 0 && key.act.len() >= aadr + adim {
                a.pending_act
                    .push((tag.clone(), key.act[aadr..aadr + adim].to_vec()));
            }
            if cdim > 0 && key.ctrl.len() >= cadr + cdim {
                a.pending_ctrl
                    .push((tag.clone(), key.ctrl[cadr..cadr + cdim].to_vec()));
            }
            aadr += adim;
            cadr += cdim;
        }
        spec.keys[*ki].pending_tag = Some(tag);
        spec.keys[*ki].qpos.clear();
        spec.keys[*ki].qvel.clear();
        spec.keys[*ki].act.clear();
        spec.keys[*ki].ctrl.clear();
        spec.keys[*ki].mpos.clear();
        spec.keys[*ki].mquat.clear();
    }
}

/// Attach `child` spec into `parent` spec under body `parent_body_name` (and optional frame
/// `parent_frame`), applying `(prefix, suffix)` namespacing and checking global option conflicts.
///
/// Returns accumulated attach warnings on success.
///
/// # Errors
/// Returns [`SpecError`] if `parent_body_name` does not exist or `parent.compiler.conflict` is
/// [`Conflict::Error`] (or [`Conflict::Merge`] on an unmergeable conflicting option).
pub fn attach_spec(
    parent: &mut MjSpec,
    parent_body_name: &str,
    parent_frame: Option<usize>,
    child: &MjSpec,
    prefix: &str,
    suffix: &str,
) -> Result<Vec<String>, SpecError> {
    let warnings = resolve_conflicts(parent, child)?;
    let mut child_prepared = child.clone();
    if !child_prepared.keys.is_empty() {
        let tag_prefix = format!("att_{}_{}_{}", parent.keys.len(), prefix, suffix);
        save_keyframes_to_elements(&mut child_prepared, &tag_prefix);
    }
    let child = &child_prepared;

    let target_body = find_body_mut(&mut parent.world, parent_body_name).ok_or_else(|| {
        SpecError::new(format!("attach target body '{parent_body_name}' not found"))
    })?;
    let attach_frame = target_body.add_frame(FrameSpec {
        parent_frame,
        ..FrameSpec::default()
    });

    // Build sets of child asset names so references inside attached elements get namespaced.
    let child_meshes: HashSet<&str> = child.meshes.iter().map(|m| m.name.as_str()).collect();
    let child_hfields: HashSet<&str> = child.hfields.iter().map(|h| h.name.as_str()).collect();
    let child_mats: HashSet<&str> = child.materials.iter().map(|m| m.name.as_str()).collect();
    let child_texs: HashSet<&str> = child.textures.iter().map(|t| t.name.as_str()).collect();

    let mut world_copy = child.world.clone();
    // Rewrite asset references inside child tree before copying into target_body.
    let mut paths: Vec<Vec<usize>> = vec![Vec::new()];
    while let Some(path) = paths.pop() {
        let mut cur = &mut world_copy;
        for &idx in &path {
            cur = &mut cur.bodies[idx];
        }
        for g in &mut cur.geoms {
            if child_meshes.contains(g.meshname.as_str()) {
                g.meshname = apply_affix(&g.meshname, prefix, suffix);
            }
            if child_hfields.contains(g.hfieldname.as_str()) {
                g.hfieldname = apply_affix(&g.hfieldname, prefix, suffix);
            }
            if child_mats.contains(g.material.as_str()) {
                g.material = apply_affix(&g.material, prefix, suffix);
            }
        }
        for s in &mut cur.sites {
            if child_meshes.contains(s.meshname.as_str()) {
                s.meshname = apply_affix(&s.meshname, prefix, suffix);
            }
            if child_mats.contains(s.material.as_str()) {
                s.material = apply_affix(&s.material, prefix, suffix);
            }
        }
        for l in &mut cur.lights {
            if child_texs.contains(l.texture.as_str()) {
                l.texture = apply_affix(&l.texture, prefix, suffix);
            }
        }
        for idx in (0..cur.bodies.len()).rev() {
            let mut next = path.clone();
            next.push(idx);
            paths.push(next);
        }
    }

    attach_body_contents_to_frame(target_body, attach_frame, &world_copy, prefix, suffix);

    // Helper to preserve child asset paths when `child` uses a different model/asset directory.
    let resolve_child_file = |file: &mut String, child_assetdir: &str, parent_assetdir: &str| {
        if file.is_empty()
            || crate::vfs::FilePath::new(file).is_abs()
            || (child.modelfiledir == parent.modelfiledir && child_assetdir == parent_assetdir)
        {
            return;
        }
        let mut base = crate::vfs::FilePath::new(&child.modelfiledir);
        if !child_assetdir.is_empty() {
            base = crate::vfs::FilePath::combine(base.as_str(), child_assetdir);
        }
        let combined = crate::vfs::FilePath::combine(base.as_str(), file);
        combined.as_str().clone_into(file);
    };

    // Copy non-tree assets and objects with affix namespacing.
    for m in &child.meshes {
        let mut nm = m.clone();
        nm.name = apply_affix(&nm.name, prefix, suffix);
        resolve_child_file(
            &mut nm.file,
            &child.compiler.meshdir,
            &parent.compiler.meshdir,
        );
        if child_mats.contains(nm.material.as_str()) {
            nm.material = apply_affix(&nm.material, prefix, suffix);
        }
        parent.meshes.push(nm);
    }
    for h in &child.hfields {
        let mut nh = h.clone();
        nh.name = apply_affix(&nh.name, prefix, suffix);
        resolve_child_file(
            &mut nh.file,
            &child.compiler.meshdir,
            &parent.compiler.meshdir,
        );
        parent.hfields.push(nh);
    }
    for t in &child.textures {
        let mut nt = t.clone();
        nt.name = apply_affix(&nt.name, prefix, suffix);
        resolve_child_file(
            &mut nt.file,
            &child.compiler.texturedir,
            &parent.compiler.texturedir,
        );
        for cf in &mut nt.cubefiles {
            resolve_child_file(cf, &child.compiler.texturedir, &parent.compiler.texturedir);
        }
        parent.textures.push(nt);
    }
    for m in &child.materials {
        let mut nm = m.clone();
        nm.name = apply_affix(&nm.name, prefix, suffix);
        for tex in &mut nm.textures {
            if child_texs.contains(tex.as_str()) {
                *tex = apply_affix(tex, prefix, suffix);
            }
        }
        parent.materials.push(nm);
    }
    for s in &child.skins {
        let mut ns = s.clone();
        ns.name = apply_affix(&ns.name, prefix, suffix);
        resolve_child_file(
            &mut ns.file,
            &child.compiler.meshdir,
            &parent.compiler.meshdir,
        );
        if child_mats.contains(ns.material.as_str()) {
            ns.material = apply_affix(&ns.material, prefix, suffix);
        }
        for bn in &mut ns.bodyname {
            if bn != "world" {
                *bn = apply_affix(bn, prefix, suffix);
            }
        }
        parent.skins.push(ns);
    }
    for f in &child.flexes {
        let mut nf = f.clone();
        nf.name = apply_affix(&nf.name, prefix, suffix);
        for mat in &mut nf.material {
            if child_mats.contains(mat.as_str()) {
                *mat = apply_affix(mat, prefix, suffix);
            }
        }
        for bn in &mut nf.nodebody {
            if bn != "world" {
                *bn = apply_affix(bn, prefix, suffix);
            }
        }
        for bn in &mut nf.vertbody {
            if bn != "world" {
                *bn = apply_affix(bn, prefix, suffix);
            }
        }
        parent.flexes.push(nf);
    }
    for p in &child.pairs {
        let mut np = p.clone();
        np.name = apply_affix(&np.name, prefix, suffix);
        np.geomname1 = apply_affix(&np.geomname1, prefix, suffix);
        np.geomname2 = apply_affix(&np.geomname2, prefix, suffix);
        parent.pairs.push(np);
    }
    for e in &child.excludes {
        let mut ne = e.clone();
        ne.name = apply_affix(&ne.name, prefix, suffix);
        if ne.bodyname1 != "world" {
            ne.bodyname1 = apply_affix(&ne.bodyname1, prefix, suffix);
        }
        if ne.bodyname2 != "world" {
            ne.bodyname2 = apply_affix(&ne.bodyname2, prefix, suffix);
        }
        parent.excludes.push(ne);
    }
    for eq in &child.equalities {
        let mut neq = eq.clone();
        neq.name = apply_affix(&neq.name, prefix, suffix);
        if neq.name1 != "world" {
            neq.name1 = apply_affix(&neq.name1, prefix, suffix);
        }
        if neq.name2 != "world" {
            neq.name2 = apply_affix(&neq.name2, prefix, suffix);
        }
        parent.equalities.push(neq);
    }
    for ten in &child.tendons {
        let mut nten = ten.clone();
        nten.name = apply_affix(&nten.name, prefix, suffix);
        if child_mats.contains(nten.material.as_str()) {
            nten.material = apply_affix(&nten.material, prefix, suffix);
        }
        for w in &mut nten.path {
            if !w.target.is_empty() {
                w.target = apply_affix(&w.target, prefix, suffix);
            }
            if !w.sidesite.is_empty() {
                w.sidesite = apply_affix(&w.sidesite, prefix, suffix);
            }
        }
        parent.tendons.push(nten);
    }
    for act in &child.actuators {
        let mut nact = act.clone();
        nact.name = apply_affix(&nact.name, prefix, suffix);
        if !nact.target.is_empty() && nact.target != "world" {
            nact.target = apply_affix(&nact.target, prefix, suffix);
        }
        if !nact.refsite.is_empty() {
            nact.refsite = apply_affix(&nact.refsite, prefix, suffix);
        }
        if !nact.slidersite.is_empty() {
            nact.slidersite = apply_affix(&nact.slidersite, prefix, suffix);
        }
        parent.actuators.push(nact);
    }
    for sens in &child.sensors {
        let mut nsens = sens.clone();
        nsens.name = apply_affix(&nsens.name, prefix, suffix);
        if !nsens.objname.is_empty() && nsens.objname != "world" {
            nsens.objname = apply_affix(&nsens.objname, prefix, suffix);
        }
        if !nsens.refname.is_empty() && nsens.refname != "world" {
            nsens.refname = apply_affix(&nsens.refname, prefix, suffix);
        }
        parent.sensors.push(nsens);
    }
    for n in &child.numerics {
        let mut nn = n.clone();
        nn.name = apply_affix(&nn.name, prefix, suffix);
        parent.numerics.push(nn);
    }
    for t in &child.texts {
        let mut nt = t.clone();
        nt.name = apply_affix(&nt.name, prefix, suffix);
        parent.texts.push(nt);
    }
    for tup in &child.tuples {
        let mut nt = tup.clone();
        nt.name = apply_affix(&nt.name, prefix, suffix);
        for name in &mut nt.objname {
            if !name.is_empty() && name != "world" {
                *name = apply_affix(name, prefix, suffix);
            }
        }
        parent.tuples.push(nt);
    }
    for key in &child.keys {
        let mut nk = key.clone();
        nk.name = apply_affix(&nk.name, prefix, suffix);
        parent.keys.push(nk);
    }

    Ok(warnings)
}

// ------------------------------------ DiscardVisual & FuseStatic ---------------------------------

/// Discard visual-only geoms, unused meshes, materials, and textures matching `mjCModel::DiscardVisual`.
///
/// Preserves inertia of bodies that lose mass-contributing visual geoms by adopting their
/// compiled inertial into `BodySpec`, and preserves any element referenced by pairs, tendons,
/// sensors, or tuples. Returns the number of elements discarded.
///
/// # Errors
/// Returns [`SpecError`] if a body with `inertiafromgeom = True` would lose a mass-bearing visual geom.
pub fn discard_visual(spec: &mut MjSpec, vfs: Option<&MjVfs>) -> Result<usize, SpecError> {
    let mut keep_geom_names: HashSet<String> = HashSet::new();
    let mut keep_mesh_names: HashSet<String> = HashSet::new();
    let mut keep_mat_names: HashSet<String> = HashSet::new();
    let mut keep_tex_names: HashSet<String> = HashSet::new();

    let mut mark = |objtype: ObjType, name: &str| {
        if name.is_empty() {
            return;
        }
        match objtype {
            ObjType::Geom => {
                keep_geom_names.insert(name.to_owned());
            }
            ObjType::Mesh => {
                keep_mesh_names.insert(name.to_owned());
            }
            ObjType::Material => {
                keep_mat_names.insert(name.to_owned());
            }
            ObjType::Texture => {
                keep_tex_names.insert(name.to_owned());
            }
            _ => {}
        }
    };

    for pair in &spec.pairs {
        mark(ObjType::Geom, &pair.geomname1);
        mark(ObjType::Geom, &pair.geomname2);
    }
    for tendon in &spec.tendons {
        for wrap in &tendon.path {
            if matches!(
                wrap.kind,
                WrapType::Sphere | WrapType::Cylinder | WrapType::Spool
            ) {
                mark(ObjType::Geom, &wrap.target);
            }
        }
    }
    for sensor in &spec.sensors {
        mark(sensor.objtype, &sensor.objname);
        mark(sensor.reftype, &sensor.refname);
    }
    for tuple in &spec.tuples {
        let n = tuple.objtype.len().min(tuple.objname.len());
        for i in 0..n {
            mark(tuple.objtype[i], &tuple.objname[i]);
        }
    }

    // Collect pre-order body list and identify kept geoms/meshes.
    let geom_is_kept = |g: &GeomSpec| -> bool {
        g.contype != 0
            || g.conaffinity != 0
            || g.fluid_ellipsoid > (0.0 as mujoco_types::Real)
            || (!g.name.is_empty() && keep_geom_names.contains(&g.name))
    };

    let mut need_adopt_check = false;
    let range = spec.compiler.inertiagrouprange;
    let infers_inertial = |b: &BodySpec, is_world: bool| -> bool {
        if is_world {
            return false;
        }
        match spec.compiler.inertiafromgeom {
            InertiaFromGeom::False => false,
            InertiaFromGeom::True => true,
            InertiaFromGeom::Auto => !is_defined(b.ipos[0]),
        }
    };

    // Pass 1: collect meshes kept by colliding geoms or sites, and check if any body needs adoption.
    let mut paths: Vec<Vec<usize>> = vec![Vec::new()];
    while let Some(path) = paths.pop() {
        let mut cur = &spec.world;
        for &idx in &path {
            cur = &cur.bodies[idx];
        }
        let is_world = path.is_empty();
        for g in &cur.geoms {
            if geom_is_kept(g) {
                if !g.meshname.is_empty() {
                    keep_mesh_names.insert(g.meshname.clone());
                }
            } else if infers_inertial(cur, is_world) && g.group >= range[0] && g.group <= range[1] {
                need_adopt_check = true;
            }
        }
        for s in &cur.sites {
            if !s.meshname.is_empty() {
                keep_mesh_names.insert(s.meshname.clone());
            }
        }
        for idx in (0..cur.bodies.len()).rev() {
            let mut next = path.clone();
            next.push(idx);
            paths.push(next);
        }
    }

    // Resolve tree inertials if any body may lose mass-bearing visual geoms.
    let resolved = if need_adopt_check {
        Some(resolve_tree_inertials(spec, vfs)?)
    } else {
        None
    };

    // Check inertiafromgeom == True violation before mutating spec.
    if let Some(ref res) = resolved {
        let mut body_idx = 0_usize;
        let mut preorder: Vec<Vec<usize>> = vec![Vec::new()];
        while let Some(path) = preorder.pop() {
            let mut cur = &spec.world;
            for &idx in &path {
                cur = &cur.bodies[idx];
            }
            let is_world = path.is_empty();
            if infers_inertial(cur, is_world) {
                let loses_mass = cur.geoms.iter().enumerate().any(|(gi, g)| {
                    !geom_is_kept(g)
                        && g.group >= range[0]
                        && g.group <= range[1]
                        && res.body_geom_masses[body_idx][gi] > USER_EPS
                });
                if loses_mass && spec.compiler.inertiafromgeom == InertiaFromGeom::True {
                    return Err(SpecError::new(format!(
                        "discarding visual geoms would change inertia of body '{}' under inertiafromgeom='true'",
                        cur.name
                    )));
                }
            }
            body_idx += 1;
            for idx in (0..cur.bodies.len()).rev() {
                let mut next = path.clone();
                next.push(idx);
                preorder.push(next);
            }
        }
    }

    // Count discards.
    let mut ndiscard = 0_usize;
    let mut preorder: Vec<Vec<usize>> = vec![Vec::new()];
    let mut body_idx = 0_usize;
    while let Some(path) = preorder.pop() {
        let mut cur = &mut spec.world;
        for &idx in &path {
            cur = &mut cur.bodies[idx];
        }
        let is_world = path.is_empty();
        if let Some(ref res) = resolved
            && infers_inertial(cur, is_world)
        {
            let loses_mass = cur.geoms.iter().enumerate().any(|(gi, g)| {
                !geom_is_kept(g)
                    && g.group >= range[0]
                    && g.group <= range[1]
                    && res.body_geom_masses[body_idx][gi] > USER_EPS
            });
            if loses_mass {
                let bi = &res.bodies[body_idx];
                cur.mass = bi.mass;
                cur.ipos = bi.ipos;
                cur.iquat = bi.iquat;
                cur.inertia = bi.inertia;
                cur.fullinertia[0] = f64::NAN;
                cur.ialt = Orientation::default();
                cur.explicitinertial = true;
            }
        }

        let before = cur.geoms.len();
        cur.geoms.retain(|g| geom_is_kept(g));
        ndiscard += before - cur.geoms.len();

        for g in &mut cur.geoms {
            g.material.clear();
        }
        for s in &mut cur.sites {
            s.material.clear();
        }
        for l in &mut cur.lights {
            l.texture.clear();
        }

        body_idx += 1;
        for idx in (0..cur.bodies.len()).rev() {
            let mut next = path.clone();
            next.push(idx);
            preorder.push(next);
        }
    }

    let before_mesh = spec.meshes.len();
    spec.meshes
        .retain(|m| !m.name.is_empty() && keep_mesh_names.contains(&m.name));
    ndiscard += before_mesh - spec.meshes.len();

    let before_mat = spec.materials.len();
    spec.materials
        .retain(|m| !m.name.is_empty() && keep_mat_names.contains(&m.name));
    ndiscard += before_mat - spec.materials.len();

    let before_tex = spec.textures.len();
    spec.textures
        .retain(|t| !t.name.is_empty() && keep_tex_names.contains(&t.name));
    ndiscard += before_tex - spec.textures.len();

    if ndiscard > 0 {
        for m in &mut spec.meshes {
            m.material.clear();
        }
        for s in &mut spec.skins {
            s.material.clear();
        }
        for f in &mut spec.flexes {
            f.material.clear();
        }
        for t in &mut spec.tendons {
            t.material.clear();
        }
        for m in &mut spec.materials {
            for tex in &mut m.textures {
                tex.clear();
            }
        }
        for def in spec.defaults.classes_mut() {
            def.geom.material.clear();
            def.site.material.clear();
            def.mesh.material.clear();
            def.flex.material.clear();
            def.tendon.material.clear();
            def.light.texture.clear();
            for tex in &mut def.material.textures {
                tex.clear();
            }
        }
    }
    Ok(ndiscard)
}

/// Collect body names referenced by cameras, lights, skins, flexes, excludes, equalities,
/// actuators, tuples, or sensors (including force/torque sensors attached to sites on a body).
fn collect_referenced_bodies(spec: &MjSpec) -> HashSet<String> {
    let mut refs: HashSet<String> = HashSet::new();
    let mut site_to_body: HashMap<String, String> = HashMap::new();

    let mut paths: Vec<Vec<usize>> = vec![Vec::new()];
    while let Some(path) = paths.pop() {
        let mut cur = &spec.world;
        for &idx in &path {
            cur = &cur.bodies[idx];
        }
        for c in &cur.cameras {
            if !c.targetbody.is_empty() {
                refs.insert(c.targetbody.clone());
            }
        }
        for l in &cur.lights {
            if !l.targetbody.is_empty() {
                refs.insert(l.targetbody.clone());
            }
        }
        for s in &cur.sites {
            if !s.name.is_empty() {
                site_to_body.insert(s.name.clone(), cur.name.clone());
            }
        }
        for idx in (0..cur.bodies.len()).rev() {
            let mut next = path.clone();
            next.push(idx);
            paths.push(next);
        }
    }

    for skin in &spec.skins {
        for bn in &skin.bodyname {
            if !bn.is_empty() {
                refs.insert(bn.clone());
            }
        }
    }
    for flex in &spec.flexes {
        for bn in flex.nodebody.iter().chain(flex.vertbody.iter()) {
            if !bn.is_empty() {
                refs.insert(bn.clone());
            }
        }
    }
    for ex in &spec.excludes {
        if !ex.bodyname1.is_empty() {
            refs.insert(ex.bodyname1.clone());
        }
        if !ex.bodyname2.is_empty() {
            refs.insert(ex.bodyname2.clone());
        }
    }
    for eq in &spec.equalities {
        if matches!(
            eq.objtype,
            ObjType::Body | ObjType::XBody | ObjType::Unknown
        ) && matches!(
            eq.kind,
            mujoco_types::EqualityType::Connect | mujoco_types::EqualityType::Weld
        ) {
            if !eq.name1.is_empty() {
                refs.insert(eq.name1.clone());
            }
            if !eq.name2.is_empty() {
                refs.insert(eq.name2.clone());
            }
        }
    }
    for act in &spec.actuators {
        if act.trntype == TrnType::Body && !act.target.is_empty() {
            refs.insert(act.target.clone());
        }
    }
    for tup in &spec.tuples {
        let n = tup.objtype.len().min(tup.objname.len());
        for i in 0..n {
            if matches!(tup.objtype[i], ObjType::Body | ObjType::XBody)
                && !tup.objname[i].is_empty()
            {
                refs.insert(tup.objname[i].clone());
            }
        }
    }
    for sens in &spec.sensors {
        if matches!(sens.objtype, ObjType::Body | ObjType::XBody) && !sens.objname.is_empty() {
            refs.insert(sens.objname.clone());
        }
        if matches!(sens.reftype, ObjType::Body | ObjType::XBody) && !sens.refname.is_empty() {
            refs.insert(sens.refname.clone());
        }
        if matches!(sens.kind, SensorType::Force | SensorType::Torque)
            && let Some(bname) = site_to_body.get(&sens.objname)
        {
            refs.insert(bname.clone());
        }
    }
    refs
}

type InertialState = (f64, [f64; 3], [f64; 4], [f64; 3], bool);

/// Fuse unreferenced static bodies into their parents (`mjCModel::FuseStatic`).
///
/// Each fused static body is replaced by a [`FrameSpec`] on its parent carrying its local pose,
/// geoms, sites, cameras, lights, frames, and child bodies (in exact pre-order slot), merging
/// mass and inertia onto the parent when the parent is non-world. Returns the number of fused bodies.
///
/// # Errors
/// Returns [`SpecError`] if kinematic tree inertial resolution fails.
pub fn fuse_static(spec: &mut MjSpec, vfs: Option<&MjVfs>) -> Result<usize, SpecError> {
    let fusable = |b: &BodySpec| -> bool {
        b.joints.is_empty()
            && !b.mocap
            && b.fuse != 0
            && !b.plugin.active
            && b.sleep == SleepPolicy::Auto
    };

    // Quick check if any non-world body is fusable.
    let mut any_fusable = false;
    let mut stack: Vec<&BodySpec> = spec.world.bodies.iter().collect();
    while let Some(b) = stack.pop() {
        if fusable(b) {
            any_fusable = true;
            break;
        }
        for c in &b.bodies {
            stack.push(c);
        }
    }
    if !any_fusable {
        return Ok(0);
    }

    let resolved = resolve_tree_inertials(spec, vfs)?;
    let referenced = collect_referenced_bodies(spec);
    let fluid = mujoco_types::real_to_f64(spec.option.density) != 0.0
        || mujoco_types::real_to_f64(spec.option.viscosity) != 0.0;
    let inertiafromgeom = spec.compiler.inertiafromgeom;

    // Build pre-order flat index mapping for `resolved.bodies`.
    let mut body_resolved_map: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut next_id = 0_usize;
    let mut preorder: Vec<Vec<usize>> = vec![Vec::new()];
    while let Some(path) = preorder.pop() {
        let mut cur = &spec.world;
        for &idx in &path {
            cur = &cur.bodies[idx];
        }
        body_resolved_map.insert(path.clone(), next_id);
        next_id += 1;
        for idx in (0..cur.bodies.len()).rev() {
            let mut next = path.clone();
            next.push(idx);
            preorder.push(next);
        }
    }

    // Track working inertial state per body path so cascaded fusions accumulate correctly.
    let mut work_inert: Vec<InertialState> = resolved
        .bodies
        .iter()
        .map(|b| (b.mass, b.ipos, b.iquat, b.inertia, b.inertia_adjusted))
        .collect();

    // Perform bottom-up or repeated parent-child pass in pre-order (matching C++ `candidates`).
    // Using a clean iterative loop over paths starting from world.
    let mut nfused = 0_usize;
    let mut queue: Vec<Vec<usize>> = vec![Vec::new()];
    while let Some(parent_path) = queue.pop() {
        let mut child_idx = 0_usize;
        loop {
            // Re-borrow parent at `parent_path`.
            let parent_len = {
                let mut p = &spec.world;
                for &idx in &parent_path {
                    p = &p.bodies[idx];
                }
                p.bodies.len()
            };
            if child_idx >= parent_len {
                break;
            }

            let mut child_path = parent_path.clone();
            child_path.push(child_idx);

            let (
                can_fuse,
                par_is_world,
                child_geom_nonempty,
                child_has_ellipsoid,
                grav_diff,
                child_infers,
                par_infers,
            ) = {
                let mut par = &spec.world;
                for &idx in &parent_path {
                    par = &par.bodies[idx];
                }
                let child = &par.bodies[child_idx];
                let par_world = parent_path.is_empty();
                let is_ref = !child.name.is_empty() && referenced.contains(&child.name);
                let ok = fusable(child) && !is_ref;
                let has_ell = child
                    .geoms
                    .iter()
                    .any(|g| g.fluid_ellipsoid > (0.0 as mujoco_types::Real));
                let gdiff = (child.gravcomp - par.gravcomp).abs() > 0.0;
                let c_inf = match inertiafromgeom {
                    InertiaFromGeom::False => false,
                    InertiaFromGeom::True => true,
                    InertiaFromGeom::Auto => !is_defined(child.ipos[0]),
                };
                let p_inf = !par_world
                    && match inertiafromgeom {
                        InertiaFromGeom::False => false,
                        InertiaFromGeom::True => true,
                        InertiaFromGeom::Auto => !is_defined(par.ipos[0]),
                    };
                (
                    ok,
                    par_world,
                    !child.geoms.is_empty(),
                    has_ell,
                    gdiff,
                    c_inf,
                    p_inf,
                )
            };

            let par_rid = body_resolved_map[&parent_path];
            let child_rid = body_resolved_map[&child_path];
            let child_mass = work_inert[child_rid].0;
            let fusemass = !par_is_world && child_mass >= real_to_f64(MJ_MINVAL);

            let mut do_fuse = can_fuse;
            if do_fuse && fusemass && grav_diff {
                do_fuse = false;
            }
            if do_fuse && fluid && !par_is_world && (fusemass || child_has_ellipsoid) {
                do_fuse = false;
            }
            let reinfers =
                par_infers && child_infers && !work_inert[par_rid].4 && !work_inert[child_rid].4;
            let keepinertia =
                !fusemass && !reinfers && !par_is_world && par_infers && child_geom_nonempty;
            if do_fuse
                && (fusemass || keepinertia)
                && !reinfers
                && inertiafromgeom == InertiaFromGeom::True
            {
                do_fuse = false;
            }

            if !do_fuse {
                queue.push(child_path);
                child_idx += 1;
                continue;
            }

            // Accumulate child's mass/inertia into parent if `fusemass`.
            let child_res_pose = (
                resolved.bodies[child_rid].pos,
                resolved.bodies[child_rid].quat,
            );
            if fusemass {
                let (pm, pipos, piquat, pinert, padj) = work_inert[par_rid];
                let (cm, cipos, ciquat, cinert, cadj) = work_inert[child_rid];
                let (new_m, new_ipos, new_iquat, new_inert) = combine_inertias(
                    pm,
                    pipos,
                    piquat,
                    pinert,
                    cm,
                    cipos,
                    ciquat,
                    cinert,
                    child_res_pose.0,
                    child_res_pose.1,
                );
                work_inert[par_rid] = (new_m, new_ipos, new_iquat, new_inert, padj || cadj);
            }

            // Mutate parent: turn child into a FrameSpec on parent and splice child's children at `child_idx`.
            let mut par = &mut spec.world;
            for &idx in &parent_path {
                par = &mut par.bodies[idx];
            }
            if (fusemass && !reinfers) || keepinertia {
                let (nm, nipos, niquat, ninert, _) = work_inert[par_rid];
                par.mass = nm;
                par.ipos = nipos;
                par.iquat = niquat;
                par.inertia = ninert;
                par.fullinertia[0] = f64::NAN;
                par.ialt = Orientation::default();
                par.explicitinertial = true;
            }

            let child = par.bodies.remove(child_idx);
            let frame_idx = par.add_frame(FrameSpec {
                name: String::new(),
                childclass: child.childclass.clone(),
                parent_frame: child.frame,
                pos: child.pos,
                quat: child.quat,
                alt: child.alt,
                ..FrameSpec::default()
            });

            let mut child = child;
            let base_frame = par.frames.len();
            for mut f in core::mem::take(&mut child.frames) {
                f.parent_frame = Some(match f.parent_frame {
                    Some(idx) => base_frame + idx,
                    None => frame_idx,
                });
                par.frames.push(f);
            }
            let remap_f = |f: Option<usize>| -> Option<usize> {
                Some(match f {
                    Some(idx) => base_frame + idx,
                    None => frame_idx,
                })
            };
            for mut g in core::mem::take(&mut child.geoms) {
                g.frame = remap_f(g.frame);
                par.geoms.push(g);
            }
            for mut s in core::mem::take(&mut child.sites) {
                s.frame = remap_f(s.frame);
                par.sites.push(s);
            }
            for mut c in core::mem::take(&mut child.cameras) {
                c.frame = remap_f(c.frame);
                par.cameras.push(c);
            }
            for mut l in core::mem::take(&mut child.lights) {
                l.frame = remap_f(l.frame);
                par.lights.push(l);
            }

            // Remap resolved-body paths for spliced grandchildren and shifted siblings.
            let child_bodies = core::mem::take(&mut child.bodies);
            let ngrand = child_bodies.len();
            for (gi, mut gc) in child_bodies.into_iter().enumerate() {
                gc.frame = remap_f(gc.frame);
                par.bodies.insert(child_idx + gi, gc);
            }

            // Rebuild `body_resolved_map` entries cleanly for modified subtree?
            // Simpler & exact: since grandchildren took slots `child_idx..child_idx+ngrand`,
            // re-resolve if any more bodies exist, or update paths for shifted indices:
            let mut new_map: HashMap<Vec<usize>, usize> =
                HashMap::with_capacity(body_resolved_map.len());
            for (p, rid) in body_resolved_map.drain() {
                if p.starts_with(&parent_path) && p.len() > parent_path.len() {
                    let k = p[parent_path.len()];
                    match k.cmp(&child_idx) {
                        core::cmp::Ordering::Less => {
                            new_map.insert(p, rid);
                        }
                        core::cmp::Ordering::Equal => {
                            if p.len() > parent_path.len() + 1 {
                                let gk = p[parent_path.len() + 1];
                                let mut np = parent_path.clone();
                                np.push(child_idx + gk);
                                np.extend_from_slice(&p[parent_path.len() + 2..]);
                                new_map.insert(np, rid);
                            }
                        }
                        core::cmp::Ordering::Greater => {
                            let mut np = parent_path.clone();
                            np.push(k - 1 + ngrand);
                            np.extend_from_slice(&p[parent_path.len() + 1..]);
                            new_map.insert(np, rid);
                        }
                    }
                } else {
                    new_map.insert(p, rid);
                }
            }
            body_resolved_map = new_map;
            nfused += 1;
            // Continue inspecting the newly spliced child at `child_idx` (exact pre-order).
        }
    }

    Ok(nfused)
}

/// Combine parent inertia `(pm, pipos, piquat, pinert)` with child inertia `(cm, cipos, ciquat, cinert)`
/// located at child frame `(cpos, cquat)` in parent coordinates (`mjCBody::AccumulateInertia`).
#[allow(clippy::similar_names)]
fn combine_inertias(
    pm: f64,
    pipos: [f64; 3],
    piquat: [f64; 4],
    pinert: [f64; 3],
    cm: f64,
    cipos: [f64; 3],
    ciquat: [f64; 4],
    cinert: [f64; 3],
    cpos: [f64; 3],
    cquat: [f64; 4],
) -> (f64, [f64; 3], [f64; 4], [f64; 3]) {
    let mut c_in_p_pos = cpos;
    let mut c_in_p_quat = cquat;
    frame_accum(&mut c_in_p_pos, &mut c_in_p_quat, cipos, ciquat);

    let total_m = pm + cm;
    if total_m < 1e-15 {
        return (0.0, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
    }
    let com = [
        (pm * pipos[0] + cm * c_in_p_pos[0]) / total_m,
        (pm * pipos[1] + cm * c_in_p_pos[1]) / total_m,
        (pm * pipos[2] + cm * c_in_p_pos[2]) / total_m,
    ];
    let gp = global_inertia(pinert, piquat);
    let gc = global_inertia(cinert, c_in_p_quat);
    let op = offcenter_inertia(
        pm,
        [pipos[0] - com[0], pipos[1] - com[1], pipos[2] - com[2]],
    );
    let oc = offcenter_inertia(
        cm,
        [
            c_in_p_pos[0] - com[0],
            c_in_p_pos[1] - com[1],
            c_in_p_pos[2] - com[2],
        ],
    );
    let mut full = [0.0_f64; 6];
    for k in 0..6 {
        full[k] = gp[k] + gc[k] + op[k] + oc[k];
    }
    let mat = [
        full[0], full[3], full[4], full[3], full[1], full[5], full[4], full[5], full[2],
    ];
    let (eigval, _eigvec, iquat) = crate::mesh::eig3(mat, 1e-15);
    (total_m, com, iquat, eigval)
}

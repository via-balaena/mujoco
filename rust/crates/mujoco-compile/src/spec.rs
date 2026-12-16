// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust MuJoCo 4.1+ `MjSpec` intermediate representation (`include/mujoco/mjspec.h`),
//! exact default initializers (`src/user/user_init.c`), orientation & frame math
//! (`src/user/user_util.cc`), and actuator shortcut builders (`src/user/user_api.cc`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::struct_excessive_bools,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;

use mujoco_types::{
    BiasType, CamLightMode, ColorSpace, DataType, DynType, EqualityType, FlexSelf, GainType,
    GeomType, JointType, LightType, MJ_NBIAS, MJ_NDISTCOEF, MJ_NDYN, MJ_NEQDATA, MJ_NGAIN, MJ_NIMP,
    MJ_NPOLY, MJ_NREF, MJ_NSENS, MJ_NTEXROLE, MjLROpt, MjOption, MjSize, MjStatistic, MjVisual,
    ObjType, ProjectionType, Real, SensorType, SleepPolicy, Stage, TextureType, TrnType, WrapType,
    default_solimp, default_solref,
};

pub use crate::asset::{BuiltinType, MarkType};
pub use crate::defaults::DefaultTree;
pub use crate::mesh::{MeshBuiltin, MeshInertia};

/// Number of visualization/inertia groups (`mjNGROUP = 6`).
pub const MJ_NGROUP: i32 = 6;

/// Camera RGB output bit (`mjCAMOUT_RGB = 1 << 0`).
pub const MJ_CAMOUT_RGB: i32 = 1 << 0;

/// Small epsilon used in user-layer geometry & orientation math (`mjEPS = 1e-14` in `user_util.h`).
pub const USER_EPS: f64 = 1e-14;

/// Maximum kinematic tree depth allowed by iterative traversal (`D-TREE-DEPTH`).
pub const MAX_TREE_DEPTH: usize = 1024;

// ------------------------------------ Spec Enums (`mjspec.h`) ------------------------------------

/// Type of geom inertia inference (`mjtGeomInertia`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GeomInertia {
    /// Mass distributed in volume (`mjINERTIA_VOLUME`).
    #[default]
    Volume = 0,
    /// Mass distributed on surface shell (`mjINERTIA_SHELL`).
    Shell = 1,
}

/// Cross-section type for 1D flex elasticity (`mjtFlexSection`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlexSection {
    /// Circular cross-section of flex radius (`mjFLEXSECTION_CIRCLE`).
    #[default]
    Circle = 0,
    /// Rectangular box with half-sizes `sectionsize` (`mjFLEXSECTION_BOX`).
    Box = 1,
}

/// Limit specification mode (`mjtLimited`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Limited {
    /// Explicitly not limited (`mjLIMITED_FALSE`).
    False = 0,
    /// Explicitly limited (`mjLIMITED_TRUE`).
    True = 1,
    /// Infer limit status from range presence when `autolimits` is enabled (`mjLIMITED_AUTO`).
    #[default]
    Auto = 2,
}

/// Whether to align free joints with the body's inertial frame (`mjtAlignFree`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlignFree {
    /// Do not align (`mjALIGNFREE_FALSE`).
    False = 0,
    /// Align free joint with inertial frame (`mjALIGNFREE_TRUE`).
    True = 1,
    /// Respect global `compiler.alignfree` (`mjALIGNFREE_AUTO`).
    #[default]
    Auto = 2,
}

/// Asset passthrough bitmask (`mjtPassthrough`).
pub mod passthrough {
    /// Embed all assets (`mjPASSTHROUGH_NONE`).
    pub const NONE: i32 = 0;
    /// Leave file-backed textures by reference (`mjPASSTHROUGH_TEXTURES`).
    pub const TEXTURES: i32 = 1 << 0;
}

/// Asset payload embedding mode (`mjtEmbed`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Embed {
    /// Keep asset by reference (`mjEMBED_FALSE`).
    False = 0,
    /// Embed asset bytes into compiled model (`mjEMBED_TRUE`).
    True = 1,
    /// Respect global `compiler.passthrough` (`mjEMBED_AUTO`).
    #[default]
    Auto = 2,
}

/// Whether to infer body inertias from child geoms (`mjtInertiaFromGeom`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InertiaFromGeom {
    /// Never infer; explicit `<inertial>` required (`mjINERTIAFROMGEOM_FALSE`).
    False = 0,
    /// Always infer, overwriting any explicit `<inertial>` (`mjINERTIAFROMGEOM_TRUE`).
    True = 1,
    /// Infer only if explicit `<inertial>` is missing (`mjINERTIAFROMGEOM_AUTO`).
    #[default]
    Auto = 2,
}

/// Active alternative orientation specifier (`mjtOrientation`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OrientationType {
    /// Direct quaternion (`mjORIENTATION_QUAT`).
    #[default]
    Quat = 0,
    /// Axis and angle (`mjORIENTATION_AXISANGLE`).
    AxisAngle = 1,
    /// X and Y basis axes (`mjORIENTATION_XYAXES`).
    XyAxes = 2,
    /// Minimal rotation mapping +Z to `zaxis` (`mjORIENTATION_ZAXIS`).
    ZAxis = 3,
    /// Euler angles according to `compiler.eulerseq` (`mjORIENTATION_EULER`).
    Euler = 4,
}

/// Conflict resolution policy for spec attachment (`mjtConflict`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Conflict {
    /// Keep parent setting and emit warning (`mjCONFLICT_WARNING`).
    #[default]
    Warning = 0,
    /// Merge compatible values (`mjCONFLICT_MERGE`).
    Merge = 1,
    /// Return an error on any conflict (`mjCONFLICT_ERROR`).
    Error = 2,
}

/// Physical scaling policy of a frame (`mjtScaling`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Scaling {
    /// Change length and mass units consistently (`mjSCALING_SIMILAR`).
    #[default]
    Similar = 0,
    /// Scale geometry and inertia only; leave gains and forces unchanged (`mjSCALING_GEOMETRY`).
    Geometry = 1,
}

/// High-level actuator shortcut element kind (`mjtActuator`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ActuatorKind {
    /// `<general>` (`mjACTUATOR_GENERAL`).
    #[default]
    General = 0,
    /// `<motor>` (`mjACTUATOR_MOTOR`).
    Motor = 1,
    /// `<position>` (`mjACTUATOR_POSITION`).
    Position = 2,
    /// `<velocity>` (`mjACTUATOR_VELOCITY`).
    Velocity = 3,
    /// `<intvelocity>` (`mjACTUATOR_INTVELOCITY`).
    IntVelocity = 4,
    /// `<damper>` (`mjACTUATOR_DAMPER`).
    Damper = 5,
    /// `<cylinder>` (`mjACTUATOR_CYLINDER`).
    Cylinder = 6,
    /// `<muscle>` (`mjACTUATOR_MUSCLE`).
    Muscle = 7,
    /// `<adhesion>` (`mjACTUATOR_ADHESION`).
    Adhesion = 8,
    /// `<pid>` (`mjACTUATOR_PID`).
    Pid = 9,
    /// `<orientation>` (`mjACTUATOR_ORIENTATION`).
    Orientation = 10,
    /// `<dcmotor>` (`mjACTUATOR_DCMOTOR`).
    DcMotor = 11,
}

// ------------------------------------ Spec Attribute Structs -------------------------------------

/// Alternative orientation specification (`mjsOrientation`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Orientation {
    /// Active specifier type.
    pub kind: OrientationType,
    /// Axis `[x, y, z]` and angle `[angle]`.
    pub axisangle: [f64; 4],
    /// X axis `[0..3]` and Y axis `[3..6]`.
    pub xyaxes: [f64; 6],
    /// Target Z axis `[x, y, z]`.
    pub zaxis: [f64; 3],
    /// Euler angles `[a0, a1, a2]`.
    pub euler: [f64; 3],
}

impl Orientation {
    /// Construct an axis-angle orientation (`[ax, ay, az, angle]`).
    #[must_use]
    pub const fn from_axisangle(axisangle: [f64; 4]) -> Self {
        Self {
            kind: OrientationType::AxisAngle,
            axisangle,
            xyaxes: [0.0; 6],
            zaxis: [0.0; 3],
            euler: [0.0; 3],
        }
    }

    /// Construct an `xyaxes` orientation (`[xx, xy, xz, yx, yy, yz]`).
    #[must_use]
    pub const fn from_xyaxes(xyaxes: [f64; 6]) -> Self {
        Self {
            kind: OrientationType::XyAxes,
            axisangle: [0.0; 4],
            xyaxes,
            zaxis: [0.0; 3],
            euler: [0.0; 3],
        }
    }

    /// Construct a `zaxis` orientation (`[zx, zy, zz]`).
    #[must_use]
    pub const fn from_zaxis(zaxis: [f64; 3]) -> Self {
        Self {
            kind: OrientationType::ZAxis,
            axisangle: [0.0; 4],
            xyaxes: [0.0; 6],
            zaxis,
            euler: [0.0; 3],
        }
    }

    /// Construct an Euler-angle orientation (`[a0, a1, a2]`).
    #[must_use]
    pub const fn from_euler(euler: [f64; 3]) -> Self {
        Self {
            kind: OrientationType::Euler,
            axisangle: [0.0; 4],
            xyaxes: [0.0; 6],
            zaxis: [0.0; 3],
            euler,
        }
    }
}

/// Compiler options (`mjsCompiler`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompilerSpec {
    /// Infer `limited` from range presence (`autolimits`).
    pub autolimits: bool,
    /// Minimum enforced body mass (`boundmass`).
    pub boundmass: f64,
    /// Minimum enforced body diagonal inertia (`boundinertia`).
    pub boundinertia: f64,
    /// Rescale total model mass when `> 0` (`settotalmass`).
    pub settotalmass: f64,
    /// Enforce triangle inequality `I_a + I_b >= I_c` (`balanceinertia`).
    pub balanceinertia: bool,
    /// Fit primitive geoms to mesh AABB instead of inertia box (`fitaabb`).
    pub fitaabb: bool,
    /// Interpret spec angles in degrees (`true`) or radians (`false`).
    pub degree: bool,
    /// 3-character Euler rotation sequence (`['x', 'y', 'z']` default).
    pub eulerseq: [u8; 3],
    /// Discard non-colliding visual geoms when requested (`discardvisual`).
    pub discardvisual: bool,
    /// Multi-threaded compilation flag (`usethread`).
    pub usethread: bool,
    /// Fuse static child bodies with parents when requested (`fusestatic`).
    pub fusestatic: bool,
    /// Geom inertia inference mode (`inertiafromgeom`).
    pub inertiafromgeom: InertiaFromGeom,
    /// Inclusive range of geom groups contributing to body inertia (`inertiagrouprange`).
    pub inertiagrouprange: [i32; 2],
    /// Save explicit `<inertial>` for all bodies on XML write (`saveinertial`).
    pub saveinertial: bool,
    /// Save compiled values on XML write (`savecompiled`).
    pub savecompiled: bool,
    /// Save canonical quaternions & radians on XML write (`savecanonical`).
    pub savecanonical: bool,
    /// Align free joints with inertial frame (`alignfree`).
    pub alignfree: bool,
    /// Conflict resolution policy for spec attachment (`conflict`).
    pub conflict: Conflict,
    /// Passthrough asset bitmask (`passthrough`).
    pub passthrough: i32,
    /// Length-range estimation options (`LRopt`).
    pub lr_opt: MjLROpt,
    /// Mesh and heightfield search directory (`meshdir`).
    pub meshdir: String,
    /// Texture search directory (`texturedir`).
    pub texturedir: String,
    /// Bitmask of authored compiler fields (`authored`).
    pub authored: u64,
}

impl Default for CompilerSpec {
    fn default() -> Self {
        Self {
            autolimits: true,
            boundmass: 0.0,
            boundinertia: 0.0,
            settotalmass: -1.0,
            balanceinertia: false,
            fitaabb: false,
            degree: true,
            eulerseq: *b"xyz",
            discardvisual: false,
            usethread: true,
            fusestatic: false,
            inertiafromgeom: InertiaFromGeom::Auto,
            inertiagrouprange: [0, MJ_NGROUP - 1],
            saveinertial: false,
            savecompiled: true,
            savecanonical: true,
            alignfree: false,
            conflict: Conflict::Warning,
            passthrough: passthrough::NONE,
            lr_opt: MjLROpt::default(),
            meshdir: String::new(),
            texturedir: String::new(),
            authored: 0,
        }
    }
}

/// Authored field bitmasks for global option/visual structs (`mjsAuthored`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuthoredFlags {
    /// Authored `MjOption` fields.
    pub option: u64,
    /// Authored disable flags.
    pub disableflags: i32,
    /// Authored enable flags.
    pub enableflags: i32,
    /// Authored disabled actuator groups.
    pub disableactuator: i32,
    /// Authored `visual.global` fields.
    pub visual_global: u64,
    /// Authored `visual.quality` fields.
    pub visual_quality: u64,
    /// Authored `visual.headlight` fields.
    pub visual_headlight: u64,
    /// Authored `visual.map` fields.
    pub visual_map: u64,
    /// Authored `visual.scale` fields.
    pub visual_scale: u64,
    /// Authored `visual.rgba` fields.
    pub visual_rgba: u64,
}

/// Plugin instance reference or definition (`mjsPlugin`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PluginSpec {
    /// Instance name.
    pub name: String,
    /// Registered plugin type name.
    pub plugin_name: String,
    /// Whether this plugin binding is active.
    pub active: bool,
    /// Key-value configuration attributes (`<config key="..." value="..."/>`).
    pub config: BTreeMap<String, String>,
    /// Diagnostic info string.
    pub info: String,
}

/// Coordinate frame inside a body (`mjsFrame`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrameSpec {
    /// Optional frame name.
    pub name: String,
    /// Default class applied to children inside this frame (`childclass`).
    pub childclass: String,
    /// Optional enclosing parent frame index inside the same [`BodySpec::frames`].
    pub parent_frame: Option<usize>,
    /// Local position relative to parent frame or body.
    pub pos: [f64; 3],
    /// Local orientation quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Alternative orientation specifier.
    pub alt: Orientation,
    /// Per-axis scale of contents (`[1, 1, 1]` default).
    pub scale: [f64; 3],
    /// Physical scaling policy.
    pub scaling: Scaling,
    /// Mass scale factor (`0.0` means volume ratio `scale[0]*scale[1]*scale[2]`).
    pub massscale: f64,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for FrameSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            childclass: String::new(),
            parent_frame: None,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            alt: Orientation::default(),
            scale: [1.0, 1.0, 1.0],
            scaling: Scaling::Similar,
            massscale: 0.0,
            info: String::new(),
        }
    }
}

/// Rigid body specification (`mjsBody`) owning child bodies, frames, joints, geoms, sites, cameras, and lights.
#[derive(Debug, PartialEq)]
pub struct BodySpec {
    /// Body name (`"world"` for root body).
    pub name: String,
    /// Default class name associated with this body.
    pub classname: String,
    /// Default class inherited by descendant elements (`childclass`).
    pub childclass: String,
    /// Optional enclosing frame index in the parent body's [`BodySpec::frames`].
    pub frame: Option<usize>,
    /// Optional enclosing frame index inside this body's [`BodySpec::frames`] for `<inertial>`.
    pub iframe: Option<usize>,
    /// Position relative to parent body (or enclosing frame).
    pub pos: [f64; 3],
    /// Orientation quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Alternative body orientation specifier.
    pub alt: Orientation,
    /// Explicit body mass (`0.0` when inferred from geoms).
    pub mass: f64,
    /// Explicit inertial frame position (`[NaN, 0, 0]` when omitted).
    pub ipos: [f64; 3],
    /// Explicit inertial frame quaternion `[w, x, y, z]`.
    pub iquat: [f64; 4],
    /// Explicit diagonal principal inertia in inertial frame.
    pub inertia: [f64; 3],
    /// Alternative inertial frame orientation specifier.
    pub ialt: Orientation,
    /// Explicit symmetric 3x3 inertia `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` (`[NaN, ..]` when omitted).
    pub fullinertia: [f64; 6],
    /// Whether this is a mocap body (must be direct child of world with zero joints).
    pub mocap: bool,
    /// Gravity compensation factor (`0.0` default).
    pub gravcomp: f64,
    /// Sleep policy (`SleepPolicy::Auto` default).
    pub sleep: SleepPolicy,
    /// Simple-body optimization (`0`: disabled, `1`: auto).
    pub simple: u8,
    /// Static-body fusion policy (`0`: never fuse, `1`: auto).
    pub fuse: u8,
    /// User-defined numeric payload (`body_user`).
    pub userdata: Vec<f64>,
    /// Whether `<inertial>` was explicitly authored.
    pub explicitinertial: bool,
    /// Optional passive force plugin.
    pub plugin: PluginSpec,
    /// Diagnostic info string.
    pub info: String,
    /// Local frames declared inside this body.
    pub frames: Vec<FrameSpec>,
    /// Child bodies attached to this body.
    pub bodies: Vec<BodySpec>,
    /// Joints connecting this body to its parent.
    pub joints: Vec<JointSpec>,
    /// Geoms attached to this body.
    pub geoms: Vec<GeomSpec>,
    /// Sites attached to this body.
    pub sites: Vec<SiteSpec>,
    /// Cameras attached to this body.
    pub cameras: Vec<CameraSpec>,
    /// Lights attached to this body.
    pub lights: Vec<LightSpec>,
    /// Attached-keyframe mocap position overrides (`(pending_tag, pos)`).
    pub(crate) pending_mpos: Vec<(String, [f64; 3])>,
    /// Attached-keyframe mocap quaternion overrides (`(pending_tag, quat)`).
    pub(crate) pending_mquat: Vec<(String, [f64; 4])>,
}

impl Clone for BodySpec {
    fn clone(&self) -> Self {
        let mut flat: Vec<(Self, usize)> = Vec::new();
        let mut stack: Vec<(&Self, usize)> = vec![(self, usize::MAX)];
        while let Some((src, parent)) = stack.pop() {
            let idx = flat.len();
            flat.push((src.clone_shallow(), parent));
            for child in src.bodies.iter().rev() {
                stack.push((child, idx));
            }
        }
        for _ in 1..flat.len() {
            let (mut node, parent) = flat.pop().expect("non-empty");
            node.bodies.reverse();
            flat[parent].0.bodies.push(node);
        }
        let (mut root, _) = flat.pop().expect("root exists");
        root.bodies.reverse();
        root
    }
}

impl Drop for BodySpec {
    fn drop(&mut self) {
        if self.bodies.is_empty() {
            return;
        }
        let mut stack = core::mem::take(&mut self.bodies);
        while let Some(mut body) = stack.pop() {
            if !body.bodies.is_empty() {
                stack.append(&mut body.bodies);
            }
        }
    }
}

impl Default for BodySpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            childclass: String::new(),
            frame: None,
            iframe: None,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            alt: Orientation::default(),
            mass: 0.0,
            ipos: [f64::NAN, 0.0, 0.0],
            iquat: [1.0, 0.0, 0.0, 0.0],
            inertia: [0.0; 3],
            ialt: Orientation::default(),
            fullinertia: [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0],
            mocap: false,
            gravcomp: 0.0,
            sleep: SleepPolicy::Auto,
            simple: 1,
            fuse: 1,
            userdata: Vec::new(),
            explicitinertial: false,
            plugin: PluginSpec::default(),
            info: String::new(),
            frames: Vec::new(),
            bodies: Vec::new(),
            joints: Vec::new(),
            geoms: Vec::new(),
            sites: Vec::new(),
            cameras: Vec::new(),
            lights: Vec::new(),
            pending_mpos: Vec::new(),
            pending_mquat: Vec::new(),
        }
    }
}

impl BodySpec {
    fn clone_shallow(&self) -> Self {
        Self {
            name: self.name.clone(),
            classname: self.classname.clone(),
            childclass: self.childclass.clone(),
            frame: self.frame,
            iframe: self.iframe,
            pos: self.pos,
            quat: self.quat,
            alt: self.alt,
            mass: self.mass,
            ipos: self.ipos,
            iquat: self.iquat,
            inertia: self.inertia,
            ialt: self.ialt,
            fullinertia: self.fullinertia,
            mocap: self.mocap,
            gravcomp: self.gravcomp,
            sleep: self.sleep,
            simple: self.simple,
            fuse: self.fuse,
            userdata: self.userdata.clone(),
            explicitinertial: self.explicitinertial,
            plugin: self.plugin.clone(),
            info: self.info.clone(),
            frames: self.frames.clone(),
            bodies: Vec::with_capacity(self.bodies.len()),
            joints: self.joints.clone(),
            geoms: self.geoms.clone(),
            sites: self.sites.clone(),
            cameras: self.cameras.clone(),
            lights: self.lights.clone(),
            pending_mpos: self.pending_mpos.clone(),
            pending_mquat: self.pending_mquat.clone(),
        }
    }

    /// Create a named child body with default attributes.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let mut b = Self::default();
        b.name = name.into();
        b
    }

    /// Create the root `"world"` body matching `mjCModel::mjCModel()`.
    #[must_use]
    pub fn world() -> Self {
        let mut b = Self::default();
        "world".clone_into(&mut b.name);
        "main".clone_into(&mut b.classname);
        b.ipos = [0.0; 3];
        b
    }

    /// Add a child body and return a mutable reference to it.
    pub fn add_body(&mut self, body: BodySpec) -> &mut BodySpec {
        self.bodies.push(body);
        let idx = self.bodies.len() - 1;
        &mut self.bodies[idx]
    }

    /// Add a frame to this body and return its index inside [`Self::frames`].
    pub fn add_frame(&mut self, frame: FrameSpec) -> usize {
        let idx = self.frames.len();
        self.frames.push(frame);
        idx
    }

    /// Add a joint to this body and return a mutable reference to it.
    pub fn add_joint(&mut self, joint: JointSpec) -> &mut JointSpec {
        self.joints.push(joint);
        let idx = self.joints.len() - 1;
        &mut self.joints[idx]
    }

    /// Add a geom to this body and return a mutable reference to it.
    pub fn add_geom(&mut self, geom: GeomSpec) -> &mut GeomSpec {
        self.geoms.push(geom);
        let idx = self.geoms.len() - 1;
        &mut self.geoms[idx]
    }

    /// Add a site to this body and return a mutable reference to it.
    pub fn add_site(&mut self, site: SiteSpec) -> &mut SiteSpec {
        self.sites.push(site);
        let idx = self.sites.len() - 1;
        &mut self.sites[idx]
    }

    /// Add a camera to this body and return a mutable reference to it.
    pub fn add_camera(&mut self, camera: CameraSpec) -> &mut CameraSpec {
        self.cameras.push(camera);
        let idx = self.cameras.len() - 1;
        &mut self.cameras[idx]
    }

    /// Add a light to this body and return a mutable reference to it.
    pub fn add_light(&mut self, light: LightSpec) -> &mut LightSpec {
        self.lights.push(light);
        let idx = self.lights.len() - 1;
        &mut self.lights[idx]
    }
}

/// Joint specification (`mjsJoint`).
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpec {
    /// Optional joint name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Optional enclosing frame index in parent body.
    pub frame: Option<usize>,
    /// Joint type (`Hinge` default).
    pub kind: JointType,
    /// Joint anchor position in body frame.
    pub pos: [f64; 3],
    /// Joint axis in body frame (`[0, 0, 1]` default).
    pub axis: [f64; 3],
    /// Reference value in `qpos0` (degrees for hinge when `compiler.degree` is true).
    pub ref_val: f64,
    /// Free-joint inertial-frame alignment policy.
    pub align: AlignFree,
    /// Polynomial stiffness coefficients `[k0, k1, k2]`.
    pub stiffness: [f64; MJ_NPOLY + 1],
    /// Spring resting position in `qpos_spring`.
    pub springref: f64,
    /// Plastic yield threshold (`0.0`: elastic).
    pub springyield: f64,
    /// Automatic `[timeconst, dampratio]` spring-damper tuning (`[0, 0]`: off).
    pub springdamper: [f64; 2],
    /// Joint limit mode (`Limited::Auto` default).
    pub limited: Limited,
    /// Joint range `[min, max]` (degrees for hinge/ball when `compiler.degree` is true).
    pub range: [f64; 2],
    /// Joint limit activation margin.
    pub margin: f64,
    /// Joint limit `solref`.
    pub solref_limit: [Real; MJ_NREF],
    /// Joint limit `solimp`.
    pub solimp_limit: [Real; MJ_NIMP],
    /// Actuator force limit mode on this joint (`Limited::Auto` default).
    pub actfrclimited: Limited,
    /// Actuator force clamp range `[min, max]`.
    pub actfrcrange: [f64; 2],
    /// Rotor inertia / armature mass.
    pub armature: f64,
    /// Polynomial viscous damping coefficients `[b0, b1, b2]`.
    pub damping: [f64; MJ_NPOLY + 1],
    /// Dry friction loss.
    pub frictionloss: f64,
    /// Friction `solref`.
    pub solref_friction: [Real; MJ_NREF],
    /// Friction `solimp`.
    pub solimp_friction: [Real; MJ_NIMP],
    /// Visualization group.
    pub group: i32,
    /// Route gravity compensation through actuator forces (`actgravcomp`).
    pub actgravcomp: bool,
    /// User data (`jnt_user`).
    pub userdata: Vec<f64>,
    /// Diagnostic info string.
    pub info: String,
    /// Attached-keyframe `qpos` overrides (`(pending_tag, qpos_slice)`).
    pub(crate) pending_qpos: Vec<(String, Vec<f64>)>,
    /// Attached-keyframe `qvel` overrides (`(pending_tag, qvel_slice)`).
    pub(crate) pending_qvel: Vec<(String, Vec<f64>)>,
}

impl Default for JointSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            frame: None,
            kind: JointType::Hinge,
            pos: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            ref_val: 0.0,
            align: AlignFree::Auto,
            stiffness: [0.0; MJ_NPOLY + 1],
            springref: 0.0,
            springyield: 0.0,
            springdamper: [0.0; 2],
            limited: Limited::Auto,
            range: [0.0; 2],
            margin: 0.0,
            solref_limit: default_solref(),
            solimp_limit: default_solimp(),
            actfrclimited: Limited::Auto,
            actfrcrange: [0.0; 2],
            armature: 0.0,
            damping: [0.0; MJ_NPOLY + 1],
            frictionloss: 0.0,
            solref_friction: default_solref(),
            solimp_friction: default_solimp(),
            group: 0,
            actgravcomp: false,
            userdata: Vec::new(),
            info: String::new(),
            pending_qpos: Vec::new(),
            pending_qvel: Vec::new(),
        }
    }
}

/// Geom specification (`mjsGeom`).
#[derive(Clone, Debug, PartialEq)]
pub struct GeomSpec {
    /// Optional geom name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Optional enclosing frame index in parent body.
    pub frame: Option<usize>,
    /// Geometric shape type (`Sphere` default).
    pub kind: GeomType,
    /// Local position.
    pub pos: [f64; 3],
    /// Local orientation quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Alternative orientation specifier.
    pub alt: Orientation,
    /// Alternative `[x1, y1, z1, x2, y2, z2]` endpoints (`[NaN, ..]` when unused).
    pub fromto: [f64; 6],
    /// Type-specific size parameters.
    pub size: [f64; 3],
    /// Contact type bitmask (`1` default).
    pub contype: i32,
    /// Contact affinity bitmask (`1` default).
    pub conaffinity: i32,
    /// Contact dimensionality (`3` default).
    pub condim: i32,
    /// Contact priority (`0` default).
    pub priority: i32,
    /// Friction `[slide, spin, roll]`.
    pub friction: [f64; 3],
    /// Contact `solref`.
    pub solref: [Real; MJ_NREF],
    /// Contact `solimp`.
    pub solimp: [Real; MJ_NIMP],
    /// Contact margin.
    pub margin: f64,
    /// Contact gap.
    pub gap: f64,
    /// Local surface velocity `[lin(3), ang(3)]`.
    pub surfacevel: [f64; 6],
    /// Adhesive contact force.
    pub adhesion: f64,
    /// Explicit geom mass (`NaN` -> infer from `density`).
    pub mass: f64,
    /// Geom density in kg/m^3 (`1000.0` default).
    pub density: f64,
    /// Volume vs shell inertia inference.
    pub typeinertia: GeomInertia,
    /// Ellipsoid fluid model flag (`> 0.0` enables ellipsoid fluid drag/lift).
    pub fluid_ellipsoid: Real,
    /// Ellipsoid fluid coefficients `[blunt, slender, ang, kutta, magnus]`.
    pub fluid_coefs: [Real; 5],
    /// Material asset name.
    pub material: String,
    /// Fallback RGBA color.
    pub rgba: [f32; 4],
    /// Visualization / inertia group.
    pub group: i32,
    /// Whether geom casts shadows (`true` default).
    pub castshadow: bool,
    /// Heightfield asset name.
    pub hfieldname: String,
    /// Mesh asset name.
    pub meshname: String,
    /// Uniform mesh-fit scale (`1.0` default).
    pub fitscale: f64,
    /// User data (`geom_user`).
    pub userdata: Vec<f64>,
    /// Optional SDF plugin.
    pub plugin: PluginSpec,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for GeomSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            frame: None,
            kind: GeomType::Sphere,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            alt: Orientation::default(),
            fromto: [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0],
            size: [0.0; 3],
            contype: 1,
            conaffinity: 1,
            condim: 3,
            priority: 0,
            friction: [1.0, 0.005, 0.0001],
            solref: default_solref(),
            solimp: default_solimp(),
            margin: 0.0,
            gap: 0.0,
            surfacevel: [0.0; 6],
            adhesion: 0.0,
            mass: f64::NAN,
            density: 1000.0,
            typeinertia: GeomInertia::Volume,
            fluid_ellipsoid: 0.0 as Real,
            fluid_coefs: [
                0.5 as Real,
                0.25 as Real,
                1.5 as Real,
                1.0 as Real,
                1.0 as Real,
            ],
            material: String::new(),
            rgba: [0.5, 0.5, 0.5, 1.0],
            group: 0,
            castshadow: true,
            hfieldname: String::new(),
            meshname: String::new(),
            fitscale: 1.0,
            userdata: Vec::new(),
            plugin: PluginSpec::default(),
            info: String::new(),
        }
    }
}

/// Site specification (`mjsSite`).
#[derive(Clone, Debug, PartialEq)]
pub struct SiteSpec {
    /// Optional site name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Optional enclosing frame index in parent body.
    pub frame: Option<usize>,
    /// Local position.
    pub pos: [f64; 3],
    /// Local orientation quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Alternative orientation specifier.
    pub alt: Orientation,
    /// Alternative `[x1, y1, z1, x2, y2, z2]` endpoints (`[NaN, ..]` when unused).
    pub fromto: [f64; 6],
    /// Site shape size (`[0.005, 0.005, 0.005]` default).
    pub size: [f64; 3],
    /// Site shape type (`Sphere` default).
    pub kind: GeomType,
    /// Material asset name.
    pub material: String,
    /// Visualization group.
    pub group: i32,
    /// Fallback RGBA color.
    pub rgba: [f32; 4],
    /// Optional mesh asset name for mesh site.
    pub meshname: String,
    /// User data (`site_user`).
    pub userdata: Vec<f64>,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for SiteSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            frame: None,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            alt: Orientation::default(),
            fromto: [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0],
            size: [0.005, 0.005, 0.005],
            kind: GeomType::Sphere,
            material: String::new(),
            group: 0,
            rgba: [0.5, 0.5, 0.5, 1.0],
            meshname: String::new(),
            userdata: Vec::new(),
            info: String::new(),
        }
    }
}

/// Camera specification (`mjsCamera`).
#[derive(Clone, Debug, PartialEq)]
pub struct CameraSpec {
    /// Optional camera name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Optional enclosing frame index in parent body.
    pub frame: Option<usize>,
    /// Local position.
    pub pos: [f64; 3],
    /// Local orientation quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Alternative orientation specifier.
    pub alt: Orientation,
    /// Tracking mode (`Fixed` default).
    pub mode: CamLightMode,
    /// Target body name for tracking/targeting modes.
    pub targetbody: String,
    /// Projection model (`Perspective` default).
    pub proj: ProjectionType,
    /// Resolution `[width, height]` (`[1, 1]` default).
    pub resolution: [i32; 2],
    /// Output channel bitmask (`MJ_CAMOUT_RGB` default).
    pub output: i32,
    /// Vertical field of view in degrees (or half-height for orthographic; `45.0` default).
    pub fovy: f64,
    /// Inter-pupillary distance (`0.068` default).
    pub ipd: f64,
    /// Camera intrinsic parameters `[fx, fy, cx, cy]` (length).
    pub intrinsic: [f32; 4],
    /// Sensor physical size `[w, h]`.
    pub sensor_size: [f32; 2],
    /// Focal length `[fx, fy]` (length).
    pub focal_length: [f32; 2],
    /// Focal length `[fx, fy]` (pixels).
    pub focal_pixel: [f32; 2],
    /// Principal point `[cx, cy]` (length).
    pub principal_length: [f32; 2],
    /// Principal point `[cx, cy]` (pixels).
    pub principal_pixel: [f32; 2],
    /// Lens distortion coefficients.
    pub distortion: [f32; MJ_NDISTCOEF],
    /// User data (`cam_user`).
    pub userdata: Vec<f64>,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for CameraSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            frame: None,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            alt: Orientation::default(),
            mode: CamLightMode::Fixed,
            targetbody: String::new(),
            proj: ProjectionType::Perspective,
            resolution: [1, 1],
            output: MJ_CAMOUT_RGB,
            fovy: 45.0,
            ipd: 0.068,
            intrinsic: [0.0; 4],
            sensor_size: [0.0; 2],
            focal_length: [0.0; 2],
            focal_pixel: [0.0; 2],
            principal_length: [0.0; 2],
            principal_pixel: [0.0; 2],
            distortion: [0.0; MJ_NDISTCOEF],
            userdata: Vec::new(),
            info: String::new(),
        }
    }
}

/// Light specification (`mjsLight`).
#[derive(Clone, Debug, PartialEq)]
pub struct LightSpec {
    /// Optional light name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Optional enclosing frame index in parent body.
    pub frame: Option<usize>,
    /// Local position.
    pub pos: [f64; 3],
    /// Local direction (`[0, 0, -1]` default).
    pub dir: [f64; 3],
    /// Tracking mode (`Fixed` default).
    pub mode: CamLightMode,
    /// Target body name.
    pub targetbody: String,
    /// Whether light is active (`true` default).
    pub active: bool,
    /// Light type (`Spot` default).
    pub kind: LightType,
    /// Texture name for image lights.
    pub texture: String,
    /// Whether light casts shadows (`true` default).
    pub castshadow: bool,
    /// Bulb radius (`0.02` default).
    pub bulbradius: f32,
    /// Intensity in candela (`0.0` default).
    pub intensity: f32,
    /// Effective range (`10.0` default).
    pub range: f32,
    /// Attenuation `[const, linear, quad]` (`[1, 0, 0]` default).
    pub attenuation: [f32; 3],
    /// Spotlight cutoff angle in degrees (`45.0` default).
    pub cutoff: f32,
    /// Spotlight softness (`0.2` default).
    pub softness: f32,
    /// Spotlight exponent (`10.0` default).
    pub exponent: f32,
    /// Ambient RGB.
    pub ambient: [f32; 3],
    /// Diffuse RGB (`[0.7, 0.7, 0.7]` default).
    pub diffuse: [f32; 3],
    /// Specular RGB (`[0.3, 0.3, 0.3]` default).
    pub specular: [f32; 3],
    /// Diagnostic info string.
    pub info: String,
}

impl Default for LightSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            frame: None,
            pos: [0.0; 3],
            dir: [0.0, 0.0, -1.0],
            mode: CamLightMode::Fixed,
            targetbody: String::new(),
            active: true,
            kind: LightType::Spot,
            texture: String::new(),
            castshadow: true,
            bulbradius: 0.02,
            intensity: 0.0,
            range: 10.0,
            attenuation: [1.0, 0.0, 0.0],
            cutoff: 45.0,
            softness: 0.2,
            exponent: 10.0,
            ambient: [0.0; 3],
            diffuse: [0.7, 0.7, 0.7],
            specular: [0.3, 0.3, 0.3],
            info: String::new(),
        }
    }
}

/// Deformable flex specification (`mjsFlex`).
#[derive(Clone, Debug, PartialEq)]
pub struct FlexSpec {
    /// Flex name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Contact type bitmask (`1` default).
    pub contype: i32,
    /// Contact affinity bitmask (`1` default).
    pub conaffinity: i32,
    /// Contact dimensionality (`3` default).
    pub condim: i32,
    /// Contact priority.
    pub priority: i32,
    /// Contact friction `[slide, spin, roll]`.
    pub friction: [f64; 3],
    /// Contact `solref`.
    pub solref: [Real; MJ_NREF],
    /// Contact `solimp`.
    pub solimp: [Real; MJ_NIMP],
    /// Contact margin.
    pub margin: f64,
    /// Contact gap.
    pub gap: f64,
    /// Peak adhesive stress.
    pub adhesion: f64,
    /// Adhesive side (`0`: both, `1`: +n, `2`: -n).
    pub adhesionside: i32,
    /// Element dimensionality (`1`, `2`, or `3`; default `2`).
    pub dim: i32,
    /// Element radius (`0.005` default).
    pub radius: f64,
    /// Vertex bounding box half-sizes in `qpos0`.
    pub size: [f64; 3],
    /// Flat shading flag.
    pub flatskin: bool,
    /// Self-collision midphase strategy (`Auto` default).
    pub selfcollide: FlexSelf,
    /// Passive collision mode.
    pub passive: i32,
    /// Active element layers in 3D (`1` default).
    pub activelayers: i32,
    /// Visualization group.
    pub group: i32,
    /// Edge spring stiffness.
    pub edgestiffness: f64,
    /// Edge spring damping.
    pub edgedamping: f64,
    /// Fallback RGBA color.
    pub rgba: [f32; 4],
    /// Material names.
    pub material: Vec<String>,
    /// Young's modulus.
    pub young: f64,
    /// Poisson's ratio.
    pub poisson: f64,
    /// Shear modulus (`0`: isotropic).
    pub shear: f64,
    /// Rayleigh damping.
    pub damping: f64,
    /// 2D shell thickness (`-1.0` default).
    pub thickness: f64,
    /// Yield strain thresholds `[stretch, bend]`.
    pub stressyield: [f64; 2],
    /// 2D passive elasticity mode (`0`: none, `1`: bend, `2`: stretch, `3`: both).
    pub elastic2d: i32,
    /// 3D material model (`0`: `StVK`, `1`: Stable Neo-Hookean).
    pub elastic3d: i32,
    /// 1D cross-section type.
    pub section: FlexSection,
    /// 1D box cross-section half-sizes.
    pub sectionsize: [f64; 2],
    /// Grid cell counts for finite cell method (`[1, 1, 1]` default).
    pub cellcount: [i32; 3],
    /// Interpolation order (`0`: non-interpolated, `1`: trilinear, `2`: quadratic).
    pub order: i32,
    /// Node body names.
    pub nodebody: Vec<String>,
    /// Vertex body names.
    pub vertbody: Vec<String>,
    /// Node positions (`3 * nnode`).
    pub node: Vec<f64>,
    /// Vertex positions (`3 * nvert`).
    pub vert: Vec<f64>,
    /// Element vertex ids (`(dim + 1) * nelem`).
    pub elem: Vec<i32>,
    /// Vertex texture coordinates (`2 * ntexcoord`).
    pub texcoord: Vec<f32>,
    /// Element texture coordinates.
    pub elemtexcoord: Vec<i32>,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for FlexSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            contype: 1,
            conaffinity: 1,
            condim: 3,
            priority: 0,
            friction: [1.0, 0.005, 0.0001],
            solref: default_solref(),
            solimp: default_solimp(),
            margin: 0.0,
            gap: 0.0,
            adhesion: 0.0,
            adhesionside: 0,
            dim: 2,
            radius: 0.005,
            size: [0.0; 3],
            flatskin: false,
            selfcollide: FlexSelf::Auto,
            passive: 0,
            activelayers: 1,
            group: 0,
            edgestiffness: 0.0,
            edgedamping: 0.0,
            rgba: [0.5, 0.5, 0.5, 1.0],
            material: Vec::new(),
            young: 0.0,
            poisson: 0.0,
            shear: 0.0,
            damping: 0.0,
            thickness: -1.0,
            stressyield: [0.0; 2],
            elastic2d: 0,
            elastic3d: 0,
            section: FlexSection::Circle,
            sectionsize: [0.0; 2],
            cellcount: [1, 1, 1],
            order: 0,
            nodebody: Vec::new(),
            vertbody: Vec::new(),
            node: Vec::new(),
            vert: Vec::new(),
            elem: Vec::new(),
            texcoord: Vec::new(),
            elemtexcoord: Vec::new(),
            info: String::new(),
        }
    }
}

/// Mesh asset specification (`mjsMesh`).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshSpec {
    /// Mesh asset name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Optional content type override.
    pub content_type: String,
    /// Mesh file path.
    pub file: String,
    /// Optional procedural builtin generator `(kind, params)`.
    pub builtin: Option<(MeshBuiltin, Vec<f64>)>,
    /// Reference position.
    pub refpos: [f64; 3],
    /// Reference orientation quaternion `[w, x, y, z]`.
    pub refquat: [f64; 4],
    /// Per-axis scale (`[1, 1, 1]` default).
    pub scale: [f64; 3],
    /// Inertia computation mode (`Legacy` default).
    pub inertia: MeshInertia,
    /// Smooth vertex normals across sharp creases.
    pub smoothnormal: bool,
    /// Compute 4.1 SDF octree.
    pub needsdf: bool,
    /// Force convex hull graph construction.
    pub needhull: bool,
    /// Maximum convex hull vertices (`-1`: unlimited).
    pub maxhullvert: i32,
    /// User-supplied vertex positions (`3 * n`).
    pub uservert: Vec<f32>,
    /// User-supplied normals (`3 * n`).
    pub usernormal: Vec<f32>,
    /// User-supplied texture coordinates (`2 * n`).
    pub usertexcoord: Vec<f32>,
    /// User-supplied triangle vertex indices (`3 * m`).
    pub userface: Vec<i32>,
    /// User-supplied triangle normal indices.
    pub userfacenormal: Vec<i32>,
    /// User-supplied triangle texcoord indices.
    pub userfacetexcoord: Vec<i32>,
    /// User-supplied volume nodes.
    pub usernode: Vec<f64>,
    /// User-supplied tetrahedral indices.
    pub usertet: Vec<i32>,
    /// Optional SDF plugin.
    pub plugin: PluginSpec,
    /// Optional material name.
    pub material: String,
    /// Max SDF octree depth (`6` default).
    pub octree_maxdepth: i32,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for MeshSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            content_type: String::new(),
            file: String::new(),
            builtin: None,
            refpos: [0.0; 3],
            refquat: [1.0, 0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            inertia: MeshInertia::Legacy,
            smoothnormal: false,
            needsdf: false,
            needhull: false,
            maxhullvert: -1,
            uservert: Vec::new(),
            usernormal: Vec::new(),
            usertexcoord: Vec::new(),
            userface: Vec::new(),
            userfacenormal: Vec::new(),
            userfacetexcoord: Vec::new(),
            usernode: Vec::new(),
            usertet: Vec::new(),
            plugin: PluginSpec::default(),
            material: String::new(),
            octree_maxdepth: 6,
            info: String::new(),
        }
    }
}

/// Heightfield asset specification (`mjsHField`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HFieldSpec {
    /// Heightfield asset name.
    pub name: String,
    /// Optional content type override.
    pub content_type: String,
    /// Optional elevation file path.
    pub file: String,
    /// Heightfield extents `[rx, ry, z_top, z_bottom]`.
    pub size: [f64; 4],
    /// Number of rows.
    pub nrow: i32,
    /// Number of columns.
    pub ncol: i32,
    /// Inline elevation data (`nrow * ncol`).
    pub userdata: Vec<f32>,
    /// Diagnostic info string.
    pub info: String,
}

/// Skin asset specification (`mjsSkin`).
#[derive(Clone, Debug, PartialEq)]
pub struct SkinSpec {
    /// Skin asset name.
    pub name: String,
    /// Optional `.skn` file path.
    pub file: String,
    /// Material asset name.
    pub material: String,
    /// Fallback RGBA color.
    pub rgba: [f32; 4],
    /// Normal inflation amount.
    pub inflate: f32,
    /// Visualization group.
    pub group: i32,
    /// Vertex positions (`3 * nvert`).
    pub vert: Vec<f32>,
    /// Texture coordinates (`2 * nvert`).
    pub texcoord: Vec<f32>,
    /// Triangle face indices (`3 * nface`).
    pub face: Vec<i32>,
    /// Bone body names (`nbone`).
    pub bodyname: Vec<String>,
    /// Bone bind positions (`3 * nbone`).
    pub bindpos: Vec<f32>,
    /// Bone bind quaternions (`4 * nbone`).
    pub bindquat: Vec<f32>,
    /// Per-bone vertex id lists.
    pub vertid: Vec<Vec<i32>>,
    /// Per-bone vertex weight lists.
    pub vertweight: Vec<Vec<f32>>,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for SkinSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            file: String::new(),
            material: String::new(),
            rgba: [0.5, 0.5, 0.5, 1.0],
            inflate: 0.0,
            group: 0,
            vert: Vec::new(),
            texcoord: Vec::new(),
            face: Vec::new(),
            bodyname: Vec::new(),
            bindpos: Vec::new(),
            bindquat: Vec::new(),
            vertid: Vec::new(),
            vertweight: Vec::new(),
            info: String::new(),
        }
    }
}

/// Texture asset specification (`mjsTexture`).
#[derive(Clone, Debug, PartialEq)]
pub struct TextureSpec {
    /// Texture asset name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Texture type (`Cube` default).
    pub kind: TextureType,
    /// Color space (`Auto` default).
    pub colorspace: ColorSpace,
    /// Procedural builtin type (`None` default).
    pub builtin: BuiltinType,
    /// Procedural mark type (`None` default).
    pub mark: MarkType,
    /// Primary procedural RGB (`[0.8, 0.8, 0.8]` default).
    pub rgb1: [f64; 3],
    /// Secondary procedural RGB (`[0.5, 0.5, 0.5]` default).
    pub rgb2: [f64; 3],
    /// Mark RGB (`[0.0, 0.0, 0.0]` default).
    pub markrgb: [f64; 3],
    /// Random dot probability (`0.01` default).
    pub random: f64,
    /// Height in pixels.
    pub height: i32,
    /// Width in pixels.
    pub width: i32,
    /// Channel count (`3` default).
    pub nchannel: i32,
    /// Optional content type override.
    pub content_type: String,
    /// Single image file path.
    pub file: String,
    /// Composite grid size `[rows, cols]` (`[1, 1]` default).
    pub gridsize: [i32; 2],
    /// Composite grid layout (`b"............"` default).
    pub gridlayout: [u8; 12],
    /// Separate cube-face file paths `[right, left, up, down, front, back]`.
    pub cubefiles: Vec<String>,
    /// Programmatic pixel buffer (`nchannel * width * height`).
    pub data: Vec<u8>,
    /// Horizontal flip.
    pub hflip: bool,
    /// Vertical flip.
    pub vflip: bool,
    /// Embedding mode (`Auto` default).
    pub embed: Embed,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for TextureSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            kind: TextureType::Cube,
            colorspace: ColorSpace::Auto,
            builtin: BuiltinType::None,
            mark: MarkType::None,
            rgb1: [0.8, 0.8, 0.8],
            rgb2: [0.5, 0.5, 0.5],
            markrgb: [0.0, 0.0, 0.0],
            random: 0.01,
            height: 0,
            width: 0,
            nchannel: 3,
            content_type: String::new(),
            file: String::new(),
            gridsize: [1, 1],
            gridlayout: *b"............",
            cubefiles: Vec::new(),
            data: Vec::new(),
            hflip: false,
            vflip: false,
            embed: Embed::Auto,
            info: String::new(),
        }
    }
}

/// Material asset specification (`mjsMaterial`).
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialSpec {
    /// Material asset name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Texture names indexed by [`mujoco_types::TextureRole`] (length `MJ_NTEXROLE = 10`).
    pub textures: [String; MJ_NTEXROLE],
    /// Uniform cube texture scaling.
    pub texuniform: bool,
    /// 2D texture repeat `[u, v]` (`[1.0, 1.0]` default).
    pub texrepeat: [f32; 2],
    /// Emission factor.
    pub emission: f32,
    /// Specular factor (`0.5` default).
    pub specular: f32,
    /// Shininess factor (`0.5` default).
    pub shininess: f32,
    /// Reflectance factor.
    pub reflectance: f32,
    /// PBR metallic factor (`-1.0` default = unset).
    pub metallic: f32,
    /// PBR roughness factor (`-1.0` default = unset).
    pub roughness: f32,
    /// Base RGBA color (`[1, 1, 1, 1]` default).
    pub rgba: [f32; 4],
    /// Diagnostic info string.
    pub info: String,
}

impl Default for MaterialSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            textures: std::array::from_fn(|_| String::new()),
            texuniform: false,
            texrepeat: [1.0, 1.0],
            emission: 0.0,
            specular: 0.5,
            shininess: 0.5,
            reflectance: 0.0,
            metallic: -1.0,
            roughness: -1.0,
            rgba: [1.0, 1.0, 1.0, 1.0],
            info: String::new(),
        }
    }
}

/// Explicit contact pair specification (`mjsPair`).
#[derive(Clone, Debug, PartialEq)]
pub struct PairSpec {
    /// Optional pair name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Name of first geom.
    pub geomname1: String,
    /// Name of second geom.
    pub geomname2: String,
    /// Contact dimensionality (`3` default).
    pub condim: i32,
    /// Normal `solref`.
    pub solref: [Real; MJ_NREF],
    /// Friction `solref` (`[0, 0]` = inherit normal `solref`).
    pub solreffriction: [Real; MJ_NREF],
    /// Contact `solimp`.
    pub solimp: [Real; MJ_NIMP],
    /// Contact margin.
    pub margin: f64,
    /// Contact gap.
    pub gap: f64,
    /// Adhesive contact force.
    pub adhesion: f64,
    /// Full 5-component friction `[t1, t2, spin, roll1, roll2]`.
    pub friction: [f64; 5],
    /// Diagnostic info string.
    pub info: String,
}

impl Default for PairSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            geomname1: String::new(),
            geomname2: String::new(),
            condim: 3,
            solref: default_solref(),
            solreffriction: [0.0 as Real; MJ_NREF],
            solimp: default_solimp(),
            margin: 0.0,
            gap: 0.0,
            adhesion: 0.0,
            friction: [1.0, 1.0, 0.005, 0.0001, 0.0001],
            info: String::new(),
        }
    }
}

/// Contact exclusion body pair specification (`mjsExclude`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExcludeSpec {
    /// Optional exclude name.
    pub name: String,
    /// First body name.
    pub bodyname1: String,
    /// Second body name.
    pub bodyname2: String,
    /// Diagnostic info string.
    pub info: String,
}

/// Equality constraint specification (`mjsEquality`).
#[derive(Clone, Debug, PartialEq)]
pub struct EqualitySpec {
    /// Optional equality name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Constraint type (`Connect` default).
    pub kind: EqualityType,
    /// Type-dependent parameters (`data[1] = 1.0`, `data[10] = 1.0` default).
    pub data: [f64; MJ_NEQDATA],
    /// Initial active state (`true` default).
    pub active: bool,
    /// Name of first referenced object.
    pub name1: String,
    /// Name of second referenced object (optional for body/site/joint/tendon/flex).
    pub name2: String,
    /// Object category (`Body`, `Site`, `Joint`, `Tendon`, `Flex`, `Unknown`).
    pub objtype: ObjType,
    /// Solver reference parameters.
    pub solref: [Real; MJ_NREF],
    /// Solver impedance parameters.
    pub solimp: [Real; MJ_NIMP],
    /// Diagnostic info string.
    pub info: String,
}

impl Default for EqualitySpec {
    fn default() -> Self {
        let mut data = [0.0; MJ_NEQDATA];
        data[1] = 1.0;
        data[10] = 1.0;
        Self {
            name: String::new(),
            classname: String::new(),
            kind: EqualityType::Connect,
            data,
            active: true,
            name1: String::new(),
            name2: String::new(),
            objtype: ObjType::Unknown,
            solref: default_solref(),
            solimp: default_solimp(),
            info: String::new(),
        }
    }
}

impl EqualitySpec {
    /// Assign joint or tendon polynomial coupling coefficients `coefs` (`a0..=a4` in strict mode,
    /// or `a0..=a10` when opt-in `extensions` is enabled).
    pub fn set_polycoef(&mut self, coefs: &[f64]) {
        #[cfg(feature = "extensions")]
        let max_poly = mujoco_types::MJ_EXT_MAX_POLYCOEF;
        #[cfg(not(feature = "extensions"))]
        let max_poly = mujoco_types::MJ_MAX_POLYCOEF;
        let n = coefs.len().min(max_poly);
        self.data[..n].copy_from_slice(&coefs[..n]);
        if n > mujoco_types::MJ_MAX_POLYCOEF {
            self.data[n..max_poly].fill(0.0);
            self.data[11] = 1.0;
        } else {
            self.data[n..mujoco_types::MJ_MAX_POLYCOEF].fill(0.0);
            if self.data[11] != 0.0 {
                self.data[mujoco_types::MJ_MAX_POLYCOEF..10].fill(0.0);
                self.data[10] = 1.0;
                self.data[11] = 0.0;
            }
        }
    }
}

/// Tendon wrap path item (`mjsWrap` + `mjCWrap`).
#[derive(Clone, Debug, PartialEq)]
pub struct WrapSpec {
    /// Wrap type (`Joint`, `Pulley`, `Site`, `Sphere`, `Cylinder`, `Spool`).
    pub kind: WrapType,
    /// Target object name (site, geom, or joint name; empty for pulley).
    pub target: String,
    /// Optional side site name for geom wraps.
    pub sidesite: String,
    /// Coefficient (for `Joint`) or divisor (for `Pulley`).
    pub prm: f64,
    /// Wound turns for cylinder spool wraps (`NaN` for ordinary geom wrap).
    pub turns: f64,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for WrapSpec {
    fn default() -> Self {
        Self {
            kind: WrapType::None,
            target: String::new(),
            sidesite: String::new(),
            prm: 0.0,
            turns: f64::NAN,
            info: String::new(),
        }
    }
}

/// Tendon specification (`mjsTendon`).
#[derive(Clone, Debug, PartialEq)]
pub struct TendonSpec {
    /// Optional tendon name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// Polynomial stiffness coefficients `[k0, k1, k2]`.
    pub stiffness: [f64; MJ_NPOLY + 1],
    /// Spring resting length range `[-1, -1]` -> use `qpos_spring`.
    pub springlength: [f64; 2],
    /// Plastic yield threshold (`0.0`: elastic).
    pub springyield: f64,
    /// Polynomial damping coefficients `[b0, b1, b2]`.
    pub damping: [f64; MJ_NPOLY + 1],
    /// Dry friction loss.
    pub frictionloss: f64,
    /// Friction `solref`.
    pub solref_friction: [Real; MJ_NREF],
    /// Friction `solimp`.
    pub solimp_friction: [Real; MJ_NIMP],
    /// Tendon velocity armature inertia.
    pub armature: f64,
    /// Length limit mode (`Limited::Auto` default).
    pub limited: Limited,
    /// Actuator force limit mode (`Limited::Auto` default).
    pub actfrclimited: Limited,
    /// Length limits `[min, max]`.
    pub range: [f64; 2],
    /// Actuator force limits `[min, max]`.
    pub actfrcrange: [f64; 2],
    /// Limit activation margin.
    pub margin: f64,
    /// Limit `solref`.
    pub solref_limit: [Real; MJ_NREF],
    /// Limit `solimp`.
    pub solimp_limit: [Real; MJ_NIMP],
    /// Material asset name.
    pub material: String,
    /// Rendering width (`0.003` default).
    pub width: f64,
    /// Fallback RGBA color.
    pub rgba: [f32; 4],
    /// Visualization group.
    pub group: i32,
    /// User data (`tendon_user`).
    pub userdata: Vec<f64>,
    /// Ordered wrap path elements.
    pub path: Vec<WrapSpec>,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for TendonSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            classname: String::new(),
            stiffness: [0.0; MJ_NPOLY + 1],
            springlength: [-1.0, -1.0],
            springyield: 0.0,
            damping: [0.0; MJ_NPOLY + 1],
            frictionloss: 0.0,
            solref_friction: default_solref(),
            solimp_friction: default_solimp(),
            armature: 0.0,
            limited: Limited::Auto,
            actfrclimited: Limited::Auto,
            range: [0.0; 2],
            actfrcrange: [0.0; 2],
            margin: 0.0,
            solref_limit: default_solref(),
            solimp_limit: default_solimp(),
            material: String::new(),
            width: 0.003,
            rgba: [0.5, 0.5, 0.5, 1.0],
            group: 0,
            userdata: Vec::new(),
            path: Vec::new(),
            info: String::new(),
        }
    }
}

impl TendonSpec {
    /// Append a fixed joint wrap to this tendon.
    pub fn wrap_joint(&mut self, joint: impl Into<String>, coef: f64) -> &mut Self {
        self.path.push(WrapSpec {
            kind: WrapType::Joint,
            target: joint.into(),
            prm: coef,
            ..WrapSpec::default()
        });
        self
    }

    /// Append a spatial via-point site wrap to this tendon.
    pub fn wrap_site(&mut self, site: impl Into<String>) -> &mut Self {
        self.path.push(WrapSpec {
            kind: WrapType::Site,
            target: site.into(),
            ..WrapSpec::default()
        });
        self
    }

    /// Append a spatial geom obstacle wrap to this tendon (resolved to sphere/cylinder/spool at compile).
    pub fn wrap_geom(
        &mut self,
        geom: impl Into<String>,
        sidesite: impl Into<String>,
        turns: Option<f64>,
    ) -> &mut Self {
        self.path.push(WrapSpec {
            kind: WrapType::Sphere,
            target: geom.into(),
            sidesite: sidesite.into(),
            turns: turns.unwrap_or(f64::NAN),
            ..WrapSpec::default()
        });
        self
    }

    /// Append a spatial pulley divisor to this tendon.
    pub fn wrap_pulley(&mut self, divisor: f64) -> &mut Self {
        self.path.push(WrapSpec {
            kind: WrapType::Pulley,
            prm: divisor,
            ..WrapSpec::default()
        });
        self
    }
}

/// Actuator specification (`mjsActuator`).
#[derive(Clone, Debug, PartialEq)]
pub struct ActuatorSpec {
    /// Optional actuator name.
    pub name: String,
    /// Default class name.
    pub classname: String,
    /// High-level actuator shortcut kind (`General` default).
    pub kind: ActuatorKind,
    /// Gain model (`Fixed` default).
    pub gaintype: GainType,
    /// Gain parameters (`gainprm[0] = 1.0` default).
    pub gainprm: [f64; MJ_NGAIN],
    /// Bias model (`None` default).
    pub biastype: BiasType,
    /// Bias parameters.
    pub biasprm: [f64; MJ_NBIAS],
    /// Activation dynamics model (`None` default).
    pub dyntype: DynType,
    /// Dynamics parameters (`dynprm[0] = 1.0` default).
    pub dynprm: [f64; MJ_NDYN],
    /// Activation dimension (`-1`: auto).
    pub actdim: i32,
    /// Control input signature (`0`: type default).
    pub ctrlspec: i32,
    /// Velocity setpoint range (PID).
    pub velrange: [f64; 2],
    /// Feedforward range (PID).
    pub ffrange: [f64; 2],
    /// Apply next activations to force (`actearly`).
    pub actearly: bool,
    /// Transmission type (`Undefined` default).
    pub trntype: TrnType,
    /// Transmission gear vector (`[1, 0, 0, 0, 0, 0]` default).
    pub gear: [f64; 6],
    /// Target object name (joint, tendon, site, body, or crank site).
    pub target: String,
    /// Reference site name (for site or SO3 transmission).
    pub refsite: String,
    /// Slider site name (for slider-crank transmission).
    pub slidersite: String,
    /// Crank length (for slider-crank transmission).
    pub cranklength: f64,
    /// Transmission length range `[min, max]`.
    pub lengthrange: [f64; 2],
    /// Automatic range inheritance multiplier (`> 0`).
    pub inheritrange: f64,
    /// Actuator-side damping polynomial `[b0, b1, b2]`.
    pub damping: [f64; MJ_NPOLY + 1],
    /// Actuator-side armature inertia.
    pub armature: f64,
    /// Control limit mode (`Auto` default).
    pub ctrllimited: Limited,
    /// Control limits `[min, max]`.
    pub ctrlrange: [f64; 2],
    /// Force limit mode (`Auto` default).
    pub forcelimited: Limited,
    /// Force limits `[min, max]`.
    pub forcerange: [f64; 2],
    /// Activation limit mode (`Auto` default).
    pub actlimited: Limited,
    /// Activation limits `[min, max]`.
    pub actrange: [f64; 2],
    /// Visualization group.
    pub group: i32,
    /// Control history buffer sample count.
    pub nsample: i32,
    /// Control history interpolation order (`0`: ZOH, `1`: linear, `2`: cubic).
    pub interp: i32,
    /// Control delay in seconds.
    pub delay: f64,
    /// User data (`actuator_user`).
    pub userdata: Vec<f64>,
    /// Optional actuator plugin.
    pub plugin: PluginSpec,
    /// Diagnostic info string.
    pub info: String,
    /// Attached-keyframe `act` overrides (`(pending_tag, act_slice)`).
    pub(crate) pending_act: Vec<(String, Vec<f64>)>,
    /// Attached-keyframe `ctrl` overrides (`(pending_tag, ctrl_slice)`).
    pub(crate) pending_ctrl: Vec<(String, Vec<f64>)>,
}

impl Default for ActuatorSpec {
    fn default() -> Self {
        let mut gainprm = [0.0; MJ_NGAIN];
        gainprm[0] = 1.0;
        let mut dynprm = [0.0; MJ_NDYN];
        dynprm[0] = 1.0;
        let mut gear = [0.0; 6];
        gear[0] = 1.0;
        Self {
            name: String::new(),
            classname: String::new(),
            kind: ActuatorKind::General,
            gaintype: GainType::Fixed,
            gainprm,
            biastype: BiasType::None,
            biasprm: [0.0; MJ_NBIAS],
            dyntype: DynType::None,
            dynprm,
            actdim: -1,
            ctrlspec: 0,
            velrange: [0.0; 2],
            ffrange: [0.0; 2],
            actearly: false,
            trntype: TrnType::Undefined,
            gear,
            target: String::new(),
            refsite: String::new(),
            slidersite: String::new(),
            cranklength: 0.0,
            lengthrange: [0.0; 2],
            inheritrange: 0.0,
            damping: [0.0; MJ_NPOLY + 1],
            armature: 0.0,
            ctrllimited: Limited::Auto,
            ctrlrange: [0.0; 2],
            forcelimited: Limited::Auto,
            forcerange: [0.0; 2],
            actlimited: Limited::Auto,
            actrange: [0.0; 2],
            group: 0,
            nsample: 0,
            interp: 0,
            delay: 0.0,
            userdata: Vec::new(),
            plugin: PluginSpec::default(),
            info: String::new(),
            pending_act: Vec::new(),
            pending_ctrl: Vec::new(),
        }
    }
}

/// Optional parameters for [`ActuatorSpec::set_to_muscle`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuscleParams {
    /// `[tau_act, tau_deact]` (`None` or negative uses `[0.01, 0.04]`).
    pub timeconst: [f64; 2],
    /// Smoothness width (`0.0` default).
    pub tausmooth: f64,
    /// Operating length range `[l_min_op, l_max_op]` (`[0.75, 1.05]` default).
    pub range: [f64; 2],
    /// Peak isometric force (`-1.0` -> scale-derived).
    pub force: f64,
    /// Force scale when `force < 0` (`200.0` default).
    pub scale: f64,
    /// Lower active FLV length (`0.5` default).
    pub lmin: f64,
    /// Upper active FLV length (`1.6` default).
    pub lmax: f64,
    /// Maximum shortening velocity (`1.5` default).
    pub vmax: f64,
    /// Passive force multiplier (`1.3` default).
    pub fpmax: f64,
    /// Eccentric force multiplier (`1.2` default).
    pub fvmax: f64,
}

impl Default for MuscleParams {
    fn default() -> Self {
        Self {
            timeconst: [0.01, 0.04],
            tausmooth: 0.0,
            range: [0.75, 1.05],
            force: -1.0,
            scale: 200.0,
            lmin: 0.5,
            lmax: 1.6,
            vmax: 1.5,
            fpmax: 1.3,
            fvmax: 1.2,
        }
    }
}

/// Parameters for [`ActuatorSpec::set_to_dcmotor`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DcMotorParams {
    /// `[Kt, Ke]` torque and back-EMF constants.
    pub motorconst: [f64; 2],
    /// Electrical resistance `R`.
    pub resistance: f64,
    /// Nominal specs `[vn, tau0, omega0]`.
    pub nominal: [f64; 3],
    /// Saturation limits `[tau_max, i_max, (di/dt)_max]`.
    pub saturation: [f64; 3],
    /// Inductance `[L, te]`.
    pub inductance: [f64; 2],
    /// Cogging `[amplitude, periodicity, phase]`.
    pub cogging: [f64; 3],
    /// Built-in controller `[kp, ki, kd, slewmax, imax, vmax]`.
    pub controller: [f64; 6],
    /// Thermal model `[RT, C, tth, alpha, T0, Ta]`.
    pub thermal: [f64; 6],
    /// LuGre friction `[sigma0, sigma1, tau_c, tau_s, omega_s]`.
    pub lugre: [f64; 5],
    /// Control input signature (`ctrl_input::*`).
    pub ctrlspec: i32,
}

impl ActuatorSpec {
    fn reset_control(&mut self, kind: ActuatorKind) {
        self.gainprm = [0.0; MJ_NGAIN];
        self.biasprm = [0.0; MJ_NBIAS];
        self.dynprm = [0.0; MJ_NDYN];
        self.gainprm[0] = 1.0;
        self.dynprm[0] = 1.0;
        self.gaintype = GainType::Fixed;
        self.biastype = BiasType::None;
        self.dyntype = DynType::None;
        self.ctrlspec = 0;
        self.actdim = -1;
        self.actearly = false;
        self.actlimited = Limited::Auto;
        self.kind = kind;
    }

    fn set_actuator_damping(
        &mut self,
        kv: Option<f64>,
        dampratio: Option<f64>,
    ) -> Result<(), &'static str> {
        if kv.is_some() && dampratio.is_some() {
            return Err("kv and dampratio cannot both be defined");
        }
        if let Some(v) = kv {
            if v < 0.0 {
                return Err("kv cannot be negative");
            }
            self.biasprm[2] = -v;
        }
        if let Some(dr) = dampratio {
            if dr < 0.0 {
                return Err("dampratio cannot be negative");
            }
            self.biasprm[2] = dr;
        }
        Ok(())
    }

    /// Configure actuator as a `<motor>` (`mjs_setToMotor`).
    pub fn set_to_motor(&mut self) {
        self.reset_control(ActuatorKind::Motor);
    }

    /// Configure actuator as a `<position>` servo (`mjs_setToPosition`).
    ///
    /// # Errors
    /// Returns an error message when damping, `timeconst`, or `inheritrange` constraints are violated.
    pub fn set_to_position(
        &mut self,
        kp: f64,
        kv: Option<f64>,
        dampratio: Option<f64>,
        timeconst: Option<f64>,
        inheritrange: f64,
    ) -> Result<(), &'static str> {
        self.reset_control(ActuatorKind::Position);
        self.gainprm[0] = kp;
        self.biasprm[1] = -kp;
        self.set_actuator_damping(kv, dampratio)?;
        if let Some(tc) = timeconst {
            if tc < 0.0 {
                return Err("timeconst cannot be negative");
            }
            self.dynprm[0] = tc;
            self.dyntype = if tc == 0.0 {
                DynType::None
            } else {
                DynType::FilterExact
            };
        }
        self.inheritrange = inheritrange;
        if inheritrange > 0.0 && (self.ctrlrange[0] != 0.0 || self.ctrlrange[1] != 0.0) {
            return Err("ctrlrange and inheritrange cannot both be defined");
        }
        self.ctrlspec = mujoco_types::ctrl_input::POS;
        self.gaintype = GainType::Fixed;
        self.biastype = BiasType::Affine;
        Ok(())
    }

    /// Configure actuator as an `<intvelocity>` servo (`mjs_setToIntVelocity`).
    ///
    /// # Errors
    /// Returns an error message when parameters or `actrange`/`inheritrange` conflict.
    pub fn set_to_intvelocity(
        &mut self,
        kp: f64,
        kv: Option<f64>,
        dampratio: Option<f64>,
        timeconst: Option<f64>,
        inheritrange: f64,
    ) -> Result<(), &'static str> {
        self.set_to_position(kp, kv, dampratio, timeconst, 0.0)?;
        self.ctrlspec = mujoco_types::ctrl_input::VEL;
        self.dyntype = DynType::Integrator;
        self.kind = ActuatorKind::IntVelocity;
        self.inheritrange = inheritrange;
        if inheritrange > 0.0 && (self.actrange[0] != 0.0 || self.actrange[1] != 0.0) {
            return Err("actrange and inheritrange cannot both be defined");
        }
        Ok(())
    }

    /// Configure actuator as an `<orientation>` SO(3) servo (`mjs_setToOrientation`).
    ///
    /// # Errors
    /// Returns an error message when both `kv` and `dampratio` are provided or negative.
    pub fn set_to_orientation(
        &mut self,
        kp: f64,
        kv: Option<f64>,
        dampratio: Option<f64>,
        ctrlspec: i32,
    ) -> Result<(), &'static str> {
        self.reset_control(ActuatorKind::Orientation);
        self.gainprm[0] = kp;
        self.biasprm[1] = -kp;
        self.set_actuator_damping(kv, dampratio)?;
        self.ctrlspec = ctrlspec;
        self.gaintype = GainType::So3;
        self.biastype = BiasType::So3;
        self.dyntype = DynType::None;
        Ok(())
    }

    /// Configure actuator as a `<pid>` servo (`mjs_setToPID`).
    ///
    /// # Errors
    /// Returns an error message when parameters or ranges are invalid.
    pub fn set_to_pid(
        &mut self,
        kp: f64,
        kv: Option<f64>,
        dampratio: Option<f64>,
        ki: Option<f64>,
        imax: Option<f64>,
        slewmax: Option<f64>,
        inheritrange: f64,
        ctrlspec: i32,
    ) -> Result<(), &'static str> {
        self.reset_control(ActuatorKind::Pid);
        self.biasprm[1] = -kp;
        self.set_actuator_damping(kv, dampratio)?;
        let ki_val = ki.unwrap_or(0.0);
        let slew_val = slewmax.unwrap_or(0.0);
        if slew_val < 0.0 {
            return Err("slewmax cannot be negative");
        }
        self.gainprm[0] = ki_val;
        self.dynprm[1] = slew_val;
        self.dyntype = if ki_val != 0.0 || slew_val != 0.0 {
            DynType::Pid
        } else {
            DynType::None
        };
        self.dynprm[0] = if ki_val == 0.0 {
            0.0
        } else {
            imax.unwrap_or(0.0)
        };
        self.inheritrange = inheritrange;
        if inheritrange > 0.0 && (self.ctrlrange[0] != 0.0 || self.ctrlrange[1] != 0.0) {
            return Err("posrange and inheritrange cannot both be defined");
        }
        self.ctrlspec = ctrlspec;
        self.gaintype = GainType::Pid;
        self.biastype = BiasType::Affine;
        Ok(())
    }

    /// Configure actuator as a `<velocity>` servo (`mjs_setToVelocity`).
    pub fn set_to_velocity(&mut self, kv: f64) {
        self.reset_control(ActuatorKind::Velocity);
        self.gainprm[0] = kv;
        self.biasprm[2] = -kv;
        self.ctrlspec = mujoco_types::ctrl_input::VEL;
        self.biastype = BiasType::Affine;
    }

    /// Configure actuator as a `<damper>` (`mjs_setToDamper`).
    ///
    /// # Errors
    /// Returns an error if `kv < 0` or `ctrlrange` has negative endpoints.
    pub fn set_to_damper(&mut self, kv: f64) -> Result<(), &'static str> {
        self.reset_control(ActuatorKind::Damper);
        self.gainprm[0] = 0.0;
        self.gainprm[2] = -kv;
        self.ctrllimited = Limited::True;
        self.gaintype = GainType::Affine;
        if kv < 0.0 {
            return Err("damping coefficient cannot be negative");
        }
        if self.ctrlrange[0] < 0.0 || self.ctrlrange[1] < 0.0 {
            return Err("damper control range cannot be negative");
        }
        Ok(())
    }

    /// Configure actuator as a pneumatic/hydraulic `<cylinder>` (`mjs_setToCylinder`).
    pub fn set_to_cylinder(&mut self, timeconst: f64, bias: f64, area: f64, diameter: Option<f64>) {
        self.reset_control(ActuatorKind::Cylinder);
        self.dynprm[0] = timeconst;
        self.biasprm[0] = bias;
        self.gainprm[0] = match diameter {
            Some(d) if d >= 0.0 => core::f64::consts::FRAC_PI_4 * d * d,
            _ => area,
        };
        self.ctrlspec = mujoco_types::ctrl_input::PRESSURE;
        self.dyntype = DynType::Filter;
        self.biastype = BiasType::Affine;
    }

    /// Configure actuator as a Hill-type `<muscle>` (`mjs_setToMuscle`).
    ///
    /// # Errors
    /// Returns an error if `params.tausmooth < 0`.
    pub fn set_to_muscle(&mut self, params: MuscleParams) -> Result<(), &'static str> {
        self.reset_control(ActuatorKind::Muscle);
        if params.tausmooth < 0.0 {
            return Err("muscle tausmooth cannot be negative");
        }
        self.dynprm[0] = if params.timeconst[0] >= 0.0 {
            params.timeconst[0]
        } else {
            0.01
        };
        self.dynprm[1] = if params.timeconst[1] >= 0.0 {
            params.timeconst[1]
        } else {
            0.04
        };
        self.dynprm[2] = params.tausmooth;
        self.gainprm[0] = if params.range[0] >= 0.0 {
            params.range[0]
        } else {
            0.75
        };
        self.gainprm[1] = if params.range[1] >= 0.0 {
            params.range[1]
        } else {
            1.05
        };
        self.gainprm[2] = if params.force >= 0.0 {
            params.force
        } else {
            -1.0
        };
        self.gainprm[3] = if params.scale >= 0.0 {
            params.scale
        } else {
            200.0
        };
        self.gainprm[4] = if params.lmin >= 0.0 { params.lmin } else { 0.5 };
        self.gainprm[5] = if params.lmax >= 0.0 { params.lmax } else { 1.6 };
        self.gainprm[6] = if params.vmax >= 0.0 { params.vmax } else { 1.5 };
        self.gainprm[7] = if params.fpmax >= 0.0 {
            params.fpmax
        } else {
            1.3
        };
        self.gainprm[8] = if params.fvmax >= 0.0 {
            params.fvmax
        } else {
            1.2
        };
        self.biasprm[..9].copy_from_slice(&self.gainprm[..9]);
        self.dyntype = DynType::Muscle;
        self.gaintype = GainType::Muscle;
        self.biastype = BiasType::Muscle;
        Ok(())
    }

    /// Configure actuator as an `<adhesion>` actuator (`mjs_setToAdhesion`).
    ///
    /// # Errors
    /// Returns an error if `gain < 0` or `ctrlrange` is negative.
    pub fn set_to_adhesion(&mut self, gain: f64) -> Result<(), &'static str> {
        self.reset_control(ActuatorKind::Adhesion);
        self.gainprm[0] = gain;
        self.ctrllimited = Limited::True;
        if gain < 0.0 {
            return Err("adhesion gain cannot be negative");
        }
        if self.ctrlrange[0] < 0.0 || self.ctrlrange[1] < 0.0 {
            return Err("adhesion control range cannot be negative");
        }
        Ok(())
    }

    /// Configure actuator as a `<dcmotor>` (`mjs_setToDCMotor`).
    ///
    /// # Errors
    /// Returns an error if resistance, motor constant, inductance, or thermal parameters are invalid.
    pub fn set_to_dcmotor(&mut self, p: DcMotorParams) -> Result<(), &'static str> {
        let mut r = p.resistance;
        let kt = p.motorconst[0];
        let mut ke = p.motorconst[1];
        let vn = p.nominal[0];
        let tau0 = p.nominal[1];
        let omega0 = p.nominal[2];

        if kt < 0.0 || ke < 0.0 {
            return Err("DC motor: motor constants must be non-negative");
        }
        if vn > 0.0 && ke <= 0.0 && omega0 > 0.0 {
            let b = self.damping[0];
            if b > 0.0 && r > 0.0 {
                let disc = vn * vn - 4.0 * r * b * omega0 * omega0;
                ke = if disc > 0.0 {
                    (vn + disc.sqrt()) / (2.0 * omega0)
                } else {
                    vn / omega0
                };
            } else if b > 0.0 && tau0 > 0.0 {
                let ke_exact = vn / omega0 - vn * b / tau0;
                ke = if ke_exact > 0.0 {
                    ke_exact
                } else {
                    vn / omega0
                };
            } else {
                ke = vn / omega0;
            }
        }
        let k = if kt > 0.0 && ke > 0.0 {
            (kt * ke).sqrt()
        } else if kt > 0.0 {
            kt
        } else {
            ke
        };
        if r == 0.0 && vn > 0.0 && tau0 > 0.0 && k > 0.0 {
            r = k * vn / tau0;
        }
        if k <= 0.0 && p.ctrlspec != mujoco_types::ctrl_input::NONE {
            return Err("DC motor: motor constant K must be positive");
        }
        if r <= 0.0 {
            return Err("DC motor: resistance R must be positive");
        }

        self.reset_control(ActuatorKind::DcMotor);
        self.dyntype = DynType::DcMotor;
        self.gaintype = GainType::DcMotor;
        self.biastype = BiasType::DcMotor;

        self.gainprm[0] = r;
        self.gainprm[1] = k;
        self.gainprm[4] = p.controller[0];
        self.gainprm[5] = p.controller[1];
        self.gainprm[6] = p.controller[2];
        self.dynprm[7] = p.controller[3];
        self.dynprm[8] = p.controller[4];
        if p.controller[5] > 0.0 {
            self.gainprm[7] = p.controller[5];
        }

        if p.saturation[0] > 0.0 || p.saturation[1] > 0.0 {
            let mut tau_max = p.saturation[0];
            if tau_max == 0.0 && p.saturation[1] > 0.0 {
                if k <= 0.0 {
                    return Err("DC motor: current limit requires a positive motor constant");
                }
                tau_max = k * p.saturation[1];
            }
            self.forcerange = [-tau_max, tau_max];
            self.forcelimited = Limited::True;
        }
        if p.saturation[2] > 0.0 {
            self.dynprm[1] = p.saturation[2];
        }

        self.biasprm[0] = p.cogging[0];
        self.biasprm[1] = p.cogging[1];
        self.biasprm[2] = p.cogging[2];

        let mut actdim = 0_i32;
        if p.inductance[0] < 0.0 {
            return Err("DC motor: inductance must be non-negative");
        }
        if p.inductance[1] < 0.0 {
            return Err("DC motor: electrical time constant must be non-negative");
        }
        let te = if p.inductance[0] > 0.0 {
            p.inductance[0] / r
        } else {
            p.inductance[1]
        };
        self.dynprm[0] = te;
        if te > 0.0 {
            actdim += 1;
        }
        if p.controller[3] > 0.0 {
            actdim += 1;
        }
        if p.controller[1] > 0.0 {
            actdim += 1;
        }

        if p.thermal[0] > 0.0 || p.thermal[1] > 0.0 || p.thermal[2] > 0.0 {
            let mut rt = p.thermal[0];
            let mut c = p.thermal[1];
            let tth = p.thermal[2];
            if tth > 0.0 && rt > 0.0 {
                c = tth / rt;
            } else if tth > 0.0 && c > 0.0 && rt == 0.0 {
                rt = tth / c;
            }
            if rt <= 0.0 {
                return Err("DC motor: thermal resistance must be positive");
            }
            if c <= 0.0 {
                return Err("DC motor: thermal capacitance must be positive");
            }
            self.dynprm[2] = rt;
            self.dynprm[3] = c;
            self.dynprm[4] = p.thermal[5];
            self.gainprm[2] = p.thermal[3];
            self.gainprm[3] = p.thermal[4];
            actdim += 1;
        }

        if p.lugre[0] > 0.0 {
            self.dynprm[5] = p.lugre[0];
            self.dynprm[6] = p.lugre[1];
            self.biasprm[3] = p.lugre[2];
            self.biasprm[4] = p.lugre[3];
            self.biasprm[5] = p.lugre[4];
            actdim += 1;
        }

        self.gainprm[8] = 0.0;
        self.ctrlspec = p.ctrlspec;
        self.actdim = actdim;
        self.actlimited = Limited::False;
        self.actearly = true;
        Ok(())
    }
}

/// Sensor specification (`mjsSensor`).
#[derive(Clone, Debug, PartialEq)]
pub struct SensorSpec {
    /// Optional sensor name.
    pub name: String,
    /// Sensor measurement type (`Touch` default).
    pub kind: SensorType,
    /// Target object category.
    pub objtype: ObjType,
    /// Target object name.
    pub objname: String,
    /// Reference object category (`Unknown` when omitted).
    pub reftype: ObjType,
    /// Reference object name.
    pub refname: String,
    /// Integer parameters (`intprm[0..3]`).
    pub intprm: [i32; MJ_NSENS],
    /// Output domain (`Real` default).
    pub datatype: DataType,
    /// Required pipeline stage (`Acc` default).
    pub needstage: Stage,
    /// Output dimension (for `User` sensors).
    pub dim: i32,
    /// Output clamp cutoff (`0.0` = disabled).
    pub cutoff: f64,
    /// Additive Gaussian noise standard deviation.
    pub noise: f64,
    /// History buffer sample count.
    pub nsample: i32,
    /// History interpolation order (`0`: ZOH, `1`: linear, `2`: cubic).
    pub interp: i32,
    /// Delay in seconds.
    pub delay: f64,
    /// Sampling interval `[period, phase]`.
    pub interval: [f64; 2],
    /// User data (`sensor_user`).
    pub userdata: Vec<f64>,
    /// Optional sensor plugin.
    pub plugin: PluginSpec,
    /// Diagnostic info string.
    pub info: String,
}

impl Default for SensorSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: SensorType::Touch,
            objtype: ObjType::Unknown,
            objname: String::new(),
            reftype: ObjType::Unknown,
            refname: String::new(),
            intprm: [0; MJ_NSENS],
            datatype: DataType::Real,
            needstage: Stage::Acc,
            dim: 0,
            cutoff: 0.0,
            noise: 0.0,
            nsample: 0,
            interp: 0,
            delay: 0.0,
            interval: [0.0; 2],
            userdata: Vec::new(),
            plugin: PluginSpec::default(),
            info: String::new(),
        }
    }
}

/// Custom numeric array specification (`mjsNumeric`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NumericSpec {
    /// Numeric field name.
    pub name: String,
    /// Initial values.
    pub data: Vec<f64>,
    /// Target length (padded with zeros if larger than `data.len()`).
    pub size: i32,
    /// Diagnostic info string.
    pub info: String,
}

/// Custom text entry specification (`mjsText`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextSpec {
    /// Text field name.
    pub name: String,
    /// String payload.
    pub data: String,
    /// Diagnostic info string.
    pub info: String,
}

/// Custom object tuple specification (`mjsTuple`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TupleSpec {
    /// Tuple name.
    pub name: String,
    /// Element object types.
    pub objtype: Vec<ObjType>,
    /// Element object names.
    pub objname: Vec<String>,
    /// Element scalar parameters.
    pub objprm: Vec<f64>,
    /// Diagnostic info string.
    pub info: String,
}

/// Keyframe specification (`mjsKey`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KeySpec {
    /// Optional keyframe name.
    pub name: String,
    /// Simulation time.
    pub time: f64,
    /// Generalized positions (`nq` when specified).
    pub qpos: Vec<f64>,
    /// Generalized velocities (`nv` when specified).
    pub qvel: Vec<f64>,
    /// Actuator activations (`na` when specified).
    pub act: Vec<f64>,
    /// Mocap body positions (`3 * nmocap` when specified).
    pub mpos: Vec<f64>,
    /// Mocap body quaternions (`4 * nmocap` when specified).
    pub mquat: Vec<f64>,
    /// Controls (`nu` when specified).
    pub ctrl: Vec<f64>,
    /// Plastic state vector (`nplastic` when specified).
    pub plastic: Vec<f64>,
    /// Diagnostic info string.
    pub info: String,
    /// When set, this keyframe was imported by `<attach>` and its per-element slices are stored on
    /// attached joints/actuators/mocap bodies under this pending tag.
    pub(crate) pending_tag: Option<String>,
}

/// Complete model specification (`mjSpec` + `mjCModel` IR).
#[derive(Clone, Debug, PartialEq)]
pub struct MjSpec {
    /// Model name (`"MuJoCo Model"` default).
    pub modelname: String,
    /// Compiler configuration.
    pub compiler: CompilerSpec,
    /// Strip directory paths from asset filenames.
    pub strippath: bool,
    /// Simulation options (`MjOption`).
    pub option: MjOption,
    /// Visualization options (`MjVisual`).
    pub visual: MjVisual,
    /// Optional statistics overrides (`NaN` means auto-computed by `set_const`).
    pub stat: MjStatistic,
    /// Arena+stack memory override in bytes (`-1` = automatic heuristic).
    pub memory: MjSize,
    /// Reserved equality capacity hint.
    pub nemax: i32,
    /// Userdata vector length (`MjData::userdata`).
    pub nuserdata: i32,
    /// Per-body userdata length (`-1`: auto from max authored length).
    pub nuser_body: i32,
    /// Per-joint userdata length (`-1`: auto).
    pub nuser_jnt: i32,
    /// Per-geom userdata length (`-1`: auto).
    pub nuser_geom: i32,
    /// Per-site userdata length (`-1`: auto).
    pub nuser_site: i32,
    /// Per-camera userdata length (`-1`: auto).
    pub nuser_cam: i32,
    /// Per-tendon userdata length (`-1`: auto).
    pub nuser_tendon: i32,
    /// Per-actuator userdata length (`-1`: auto).
    pub nuser_actuator: i32,
    /// Per-sensor userdata length (`-1`: auto).
    pub nuser_sensor: i32,
    /// Minimum number of keyframes (`nkey`).
    pub nkey: i32,
    /// Deprecated constraint row hint (`-1`: auto).
    pub njmax: i32,
    /// Deprecated contact hint (`-1`: auto).
    pub nconmax: i32,
    /// Deprecated stack hint (`-1`: auto).
    pub nstack: MjSize,
    /// Top-of-file XML comment.
    pub comment: String,
    /// Directory containing the originating model file.
    pub modelfiledir: String,
    /// Authored field bitmasks for attachment conflict resolution.
    pub authored: AuthoredFlags,
    /// Explicitly authored attribute names on `<option>`, `<visual>`, and `<size>` for
    /// `ResolveConflicts` (`mjs_isAuthored`).
    pub(crate) authored_fields: std::collections::BTreeSet<String>,
    /// Root `"world"` body owning the kinematic tree.
    pub world: BodySpec,
    /// Hierarchical default classes (`"main"` root + named child classes).
    pub defaults: DefaultTree,
    /// Deformable flex elements.
    pub flexes: Vec<FlexSpec>,
    /// Mesh assets.
    pub meshes: Vec<MeshSpec>,
    /// Skin assets.
    pub skins: Vec<SkinSpec>,
    /// Heightfield assets.
    pub hfields: Vec<HFieldSpec>,
    /// Texture assets.
    pub textures: Vec<TextureSpec>,
    /// Material assets.
    pub materials: Vec<MaterialSpec>,
    /// Explicit contact pairs.
    pub pairs: Vec<PairSpec>,
    /// Contact exclusions.
    pub excludes: Vec<ExcludeSpec>,
    /// Equality constraints.
    pub equalities: Vec<EqualitySpec>,
    /// Tendons.
    pub tendons: Vec<TendonSpec>,
    /// Actuators.
    pub actuators: Vec<ActuatorSpec>,
    /// Sensors.
    pub sensors: Vec<SensorSpec>,
    /// Custom numeric arrays.
    pub numerics: Vec<NumericSpec>,
    /// Custom text entries.
    pub texts: Vec<TextSpec>,
    /// Custom tuples.
    pub tuples: Vec<TupleSpec>,
    /// Keyframes.
    pub keys: Vec<KeySpec>,
    /// Explicit plugin instances.
    pub plugins: Vec<PluginSpec>,
}

impl Default for MjSpec {
    fn default() -> Self {
        let nan = Real::NAN;
        let stat = MjStatistic {
            meaninertia: nan,
            meanmass: nan,
            meansize: nan,
            extent: nan,
            center: [nan, 0.0 as Real, 0.0 as Real],
        };
        Self {
            modelname: "MuJoCo Model".to_owned(),
            compiler: CompilerSpec::default(),
            strippath: false,
            option: MjOption::default(),
            visual: MjVisual::default(),
            stat,
            memory: -1,
            nemax: 0,
            nuserdata: 0,
            nuser_body: -1,
            nuser_jnt: -1,
            nuser_geom: -1,
            nuser_site: -1,
            nuser_cam: -1,
            nuser_tendon: -1,
            nuser_actuator: -1,
            nuser_sensor: -1,
            nkey: 0,
            njmax: -1,
            nconmax: -1,
            nstack: -1,
            comment: String::new(),
            modelfiledir: String::new(),
            authored: AuthoredFlags::default(),
            authored_fields: std::collections::BTreeSet::new(),
            world: BodySpec::world(),
            defaults: DefaultTree::new(),
            flexes: Vec::new(),
            meshes: Vec::new(),
            skins: Vec::new(),
            hfields: Vec::new(),
            textures: Vec::new(),
            materials: Vec::new(),
            pairs: Vec::new(),
            excludes: Vec::new(),
            equalities: Vec::new(),
            tendons: Vec::new(),
            actuators: Vec::new(),
            sensors: Vec::new(),
            numerics: Vec::new(),
            texts: Vec::new(),
            tuples: Vec::new(),
            keys: Vec::new(),
            plugins: Vec::new(),
        }
    }
}

impl MjSpec {
    /// Create a fresh `MjSpec` with MuJoCo 4.1.1 defaults and the `"world"` body.
    #[must_use]
    pub fn new(modelname: impl Into<String>) -> Self {
        Self {
            modelname: modelname.into(),
            ..Self::default()
        }
    }

    /// Create a joint initialized from default class `classname` (or `"main"` if empty/missing).
    #[must_use]
    pub fn default_joint(&self, classname: &str) -> JointSpec {
        let mut j = self.defaults.resolve_or_main(classname).joint.clone();
        classname.clone_into(&mut j.classname);
        j
    }

    /// Create a geom initialized from default class `classname` (or `"main"` if empty/missing).
    #[must_use]
    pub fn default_geom(&self, classname: &str) -> GeomSpec {
        let mut g = self.defaults.resolve_or_main(classname).geom.clone();
        classname.clone_into(&mut g.classname);
        g
    }

    /// Create a site initialized from default class `classname` (or `"main"` if empty/missing).
    #[must_use]
    pub fn default_site(&self, classname: &str) -> SiteSpec {
        let mut s = self.defaults.resolve_or_main(classname).site.clone();
        classname.clone_into(&mut s.classname);
        s
    }

    /// Create a camera initialized from default class `classname`.
    #[must_use]
    pub fn default_camera(&self, classname: &str) -> CameraSpec {
        let mut c = self.defaults.resolve_or_main(classname).camera.clone();
        classname.clone_into(&mut c.classname);
        c
    }

    /// Create a light initialized from default class `classname`.
    #[must_use]
    pub fn default_light(&self, classname: &str) -> LightSpec {
        let mut l = self.defaults.resolve_or_main(classname).light.clone();
        classname.clone_into(&mut l.classname);
        l
    }

    /// Create a flex initialized from default class `classname`.
    #[must_use]
    pub fn default_flex(&self, classname: &str) -> FlexSpec {
        let mut f = self.defaults.resolve_or_main(classname).flex.clone();
        classname.clone_into(&mut f.classname);
        f
    }

    /// Create a mesh initialized from default class `classname`.
    #[must_use]
    pub fn default_mesh(&self, classname: &str) -> MeshSpec {
        let mut m = self.defaults.resolve_or_main(classname).mesh.clone();
        classname.clone_into(&mut m.classname);
        m
    }

    /// Create a texture initialized from default class `classname`.
    #[must_use]
    pub fn default_texture(&self, classname: &str) -> TextureSpec {
        let mut t = self.defaults.resolve_or_main(classname).texture.clone();
        classname.clone_into(&mut t.classname);
        t
    }

    /// Create a material initialized from default class `classname`.
    #[must_use]
    pub fn default_material(&self, classname: &str) -> MaterialSpec {
        let mut m = self.defaults.resolve_or_main(classname).material.clone();
        classname.clone_into(&mut m.classname);
        m
    }

    /// Create a pair initialized from default class `classname`.
    #[must_use]
    pub fn default_pair(&self, classname: &str) -> PairSpec {
        let mut p = self.defaults.resolve_or_main(classname).pair.clone();
        classname.clone_into(&mut p.classname);
        p
    }

    /// Create an equality initialized from default class `classname`.
    #[must_use]
    pub fn default_equality(&self, classname: &str) -> EqualitySpec {
        let mut e = self.defaults.resolve_or_main(classname).equality.clone();
        classname.clone_into(&mut e.classname);
        e
    }

    /// Create a tendon initialized from default class `classname`.
    #[must_use]
    pub fn default_tendon(&self, classname: &str) -> TendonSpec {
        let mut t = self.defaults.resolve_or_main(classname).tendon.clone();
        classname.clone_into(&mut t.classname);
        t
    }

    /// Create an actuator initialized from default class `classname`.
    #[must_use]
    pub fn default_actuator(&self, classname: &str) -> ActuatorSpec {
        let mut a = self.defaults.resolve_or_main(classname).actuator.clone();
        classname.clone_into(&mut a.classname);
        a
    }
}

// --------------------------------- User-Layer Math & Orientation ---------------------------------

/// Return `true` when `x` is not `NaN` (`mjuu_defined`).
#[inline]
#[must_use]
pub fn is_defined(x: f64) -> bool {
    !x.is_nan()
}

/// Normalize a double slice in place matching `mjuu_normvec`, returning previous norm (`0.0` if `< USER_EPS`).
#[inline]
pub fn norm_vec(vec: &mut [f64]) -> f64 {
    let mut nrm = 0.0_f64;
    for &v in vec.iter() {
        nrm += v * v;
    }
    if nrm < USER_EPS {
        return 0.0;
    }
    nrm = nrm.sqrt();
    if (nrm - 1.0).abs() > USER_EPS {
        for v in vec.iter_mut() {
            *v /= nrm;
        }
    }
    nrm
}

/// 3D dot product (`mjuu_dot3`).
#[inline]
#[must_use]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 3D cross product (`mjuu_crossvec`).
#[inline]
#[must_use]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean distance between two 3D points (`mjuu_dist3`).
#[inline]
#[must_use]
pub fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Convert unit quaternion `[w, x, y, z]` to row-major 3x3 rotation matrix (`mjuu_quat2mat`).
#[inline]
#[must_use]
pub fn quat2mat(quat: [f64; 4]) -> [f64; 9] {
    if quat[0].to_bits() == 1.0_f64.to_bits() && quat[1] == 0.0 && quat[2] == 0.0 && quat[3] == 0.0
    {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let q00 = quat[0] * quat[0];
    let q01 = quat[0] * quat[1];
    let q02 = quat[0] * quat[2];
    let q03 = quat[0] * quat[3];
    let q11 = quat[1] * quat[1];
    let q12 = quat[1] * quat[2];
    let q13 = quat[1] * quat[3];
    let q22 = quat[2] * quat[2];
    let q23 = quat[2] * quat[3];
    let q33 = quat[3] * quat[3];
    [
        q00 + q11 - q22 - q33,
        2.0 * (q12 - q03),
        2.0 * (q13 + q02),
        2.0 * (q12 + q03),
        q00 - q11 + q22 - q33,
        2.0 * (q23 - q01),
        2.0 * (q13 - q02),
        2.0 * (q23 + q01),
        q00 - q11 - q22 + q33,
    ]
}

/// Multiply two unit quaternions and renormalize (`mjuu_mulquat`).
#[inline]
#[must_use]
pub fn mul_quat(qa: [f64; 4], qb: [f64; 4]) -> [f64; 4] {
    let mut tmp = [
        qa[0] * qb[0] - qa[1] * qb[1] - qa[2] * qb[2] - qa[3] * qb[3],
        qa[0] * qb[1] + qa[1] * qb[0] + qa[2] * qb[3] - qa[3] * qb[2],
        qa[0] * qb[2] - qa[1] * qb[3] + qa[2] * qb[0] + qa[3] * qb[1],
        qa[0] * qb[3] + qa[1] * qb[2] - qa[2] * qb[1] + qa[3] * qb[0],
    ];
    norm_vec(&mut tmp);
    tmp
}

/// Multiply row-major 3x3 matrix by 3D vector (`mjuu_mulvecmat`).
#[inline]
#[must_use]
pub fn mul_mat_vec(mat: [f64; 9], vec: [f64; 3]) -> [f64; 3] {
    [
        mat[0] * vec[0] + mat[1] * vec[1] + mat[2] * vec[2],
        mat[3] * vec[0] + mat[4] * vec[1] + mat[5] * vec[2],
        mat[6] * vec[0] + mat[7] * vec[1] + mat[8] * vec[2],
    ]
}

/// Rotate 3D vector by quaternion (`mjuu_rotVecQuat`).
#[inline]
#[must_use]
pub fn rot_vec_quat(vec: [f64; 3], quat: [f64; 4]) -> [f64; 3] {
    if vec[0] == 0.0 && vec[1] == 0.0 && vec[2] == 0.0 {
        return [0.0; 3];
    }
    if quat[0].to_bits() == 1.0_f64.to_bits() && quat[1] == 0.0 && quat[2] == 0.0 && quat[3] == 0.0
    {
        return vec;
    }
    let tmp = [
        quat[0] * vec[0] + quat[2] * vec[2] - quat[3] * vec[1],
        quat[0] * vec[1] + quat[3] * vec[0] - quat[1] * vec[2],
        quat[0] * vec[2] + quat[1] * vec[1] - quat[2] * vec[0],
    ];
    [
        vec[0] + 2.0 * (quat[2] * tmp[2] - quat[3] * tmp[1]),
        vec[1] + 2.0 * (quat[3] * tmp[0] - quat[1] * tmp[2]),
        vec[2] + 2.0 * (quat[1] * tmp[1] - quat[2] * tmp[0]),
    ]
}

/// Minimal rotation quaternion mapping `[0, 0, 1]` to unit `vec` (`mjuu_z2quat`).
#[inline]
#[must_use]
pub fn z2quat(vec: [f64; 3]) -> [f64; 4] {
    let mut axis = cross3([0.0, 0.0, 1.0], vec);
    let s = norm_vec(&mut axis);
    if s < 1e-10 {
        axis = [1.0, 0.0, 0.0];
    }
    let ang = s.atan2(vec[2]);
    let half = 0.5 * ang;
    let sh = half.sin();
    [half.cos(), axis[0] * sh, axis[1] * sh, axis[2] * sh]
}

/// Convert orthonormal column axes `(x, y, z)` to unit quaternion (`mjuu_frame2quat`).
#[inline]
#[must_use]
pub fn frame2quat(x: [f64; 3], y: [f64; 3], z: [f64; 3]) -> [f64; 4] {
    let mat = [x, y, z]; // mat[col][row]
    let mut q = [0.0_f64; 4];
    if mat[0][0] + mat[1][1] + mat[2][2] > 0.0 {
        q[0] = 0.5 * (1.0 + mat[0][0] + mat[1][1] + mat[2][2]).sqrt();
        q[1] = 0.25 * (mat[1][2] - mat[2][1]) / q[0];
        q[2] = 0.25 * (mat[2][0] - mat[0][2]) / q[0];
        q[3] = 0.25 * (mat[0][1] - mat[1][0]) / q[0];
    } else if mat[0][0] > mat[1][1] && mat[0][0] > mat[2][2] {
        q[1] = 0.5 * (1.0 + mat[0][0] - mat[1][1] - mat[2][2]).sqrt();
        q[0] = 0.25 * (mat[1][2] - mat[2][1]) / q[1];
        q[2] = 0.25 * (mat[1][0] + mat[0][1]) / q[1];
        q[3] = 0.25 * (mat[2][0] + mat[0][2]) / q[1];
    } else if mat[1][1] > mat[2][2] {
        q[2] = 0.5 * (1.0 - mat[0][0] + mat[1][1] - mat[2][2]).sqrt();
        q[0] = 0.25 * (mat[2][0] - mat[0][2]) / q[2];
        q[1] = 0.25 * (mat[1][0] + mat[0][1]) / q[2];
        q[3] = 0.25 * (mat[2][1] + mat[1][2]) / q[2];
    } else {
        q[3] = 0.5 * (1.0 - mat[0][0] - mat[1][1] + mat[2][2]).sqrt();
        q[0] = 0.25 * (mat[0][1] - mat[1][0]) / q[3];
        q[1] = 0.25 * (mat[2][0] + mat[0][2]) / q[3];
        q[2] = 0.25 * (mat[2][1] + mat[1][2]) / q[3];
    }
    norm_vec(&mut q);
    q
}

/// Accumulate rigid frame transformation `(pos, quat) = (pos, quat) * (child_pos, child_quat)` (`mjuu_frameaccum`).
#[inline]
pub fn frame_accum(
    pos: &mut [f64; 3],
    quat: &mut [f64; 4],
    child_pos: [f64; 3],
    child_quat: [f64; 4],
) {
    let mat = quat2mat(*quat);
    let vec = mul_mat_vec(mat, child_pos);
    pos[0] += vec[0];
    pos[1] += vec[1];
    pos[2] += vec[2];
    *quat = mul_quat(*quat, child_quat);
}

/// Invert rigid frame transformation (`mjuu_frameinvert`).
#[inline]
#[must_use]
pub fn frame_invert(pos: [f64; 3], quat: [f64; 4]) -> ([f64; 3], [f64; 4]) {
    let qneg = [quat[0], -quat[1], -quat[2], -quat[3]];
    let mat = quat2mat(qneg);
    let p = mul_mat_vec(mat, pos);
    ([-p[0], -p[1], -p[2]], qneg)
}

/// Invert frame accumulation `(pos, quat) = (pos, quat) * inv(child_pos, child_quat)` (`mjuu_frameaccuminv`).
#[inline]
pub fn frame_accum_inv(
    pos: &mut [f64; 3],
    quat: &mut [f64; 4],
    child_pos: [f64; 3],
    child_quat: [f64; 4],
) {
    let qneg = [
        child_quat[0],
        -child_quat[1],
        -child_quat[2],
        -child_quat[3],
    ];
    *quat = mul_quat(*quat, qneg);
    let mat = quat2mat(*quat);
    let vec = mul_mat_vec(mat, child_pos);
    pos[0] -= vec[0];
    pos[1] -= vec[1];
    pos[2] -= vec[2];
}

/// Convert diagonal local inertia `[Ix, Iy, Iz]` rotated by `quat` to symmetric 6-element global inertia `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` (`mjuu_globalinertia`).
#[inline]
#[must_use]
pub fn global_inertia(local: [f64; 3], quat: [f64; 4]) -> [f64; 6] {
    let m = quat2mat(quat);
    let t = [
        m[0] * local[0],
        m[3] * local[0],
        m[6] * local[0],
        m[1] * local[1],
        m[4] * local[1],
        m[7] * local[1],
        m[2] * local[2],
        m[5] * local[2],
        m[8] * local[2],
    ];
    [
        m[0] * t[0] + m[1] * t[3] + m[2] * t[6],
        m[3] * t[1] + m[4] * t[4] + m[5] * t[7],
        m[6] * t[2] + m[7] * t[5] + m[8] * t[8],
        m[0] * t[1] + m[1] * t[4] + m[2] * t[7],
        m[0] * t[2] + m[1] * t[5] + m[2] * t[8],
        m[3] * t[2] + m[4] * t[5] + m[5] * t[8],
    ]
}

/// Parallel-axis off-center inertia correction `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` (`mjuu_offcenter`).
#[inline]
#[must_use]
pub fn offcenter_inertia(mass: f64, vec: [f64; 3]) -> [f64; 6] {
    [
        mass * (vec[1] * vec[1] + vec[2] * vec[2]),
        mass * (vec[0] * vec[0] + vec[2] * vec[2]),
        mass * (vec[0] * vec[0] + vec[1] * vec[1]),
        -mass * vec[0] * vec[1],
        -mass * vec[0] * vec[2],
        -mass * vec[1] * vec[2],
    ]
}

/// Resolve alternative orientation specifier into `quat` matching `ResolveOrientation`.
///
/// # Errors
/// Returns a static error string when an axis is zero/collinear or `sequence` contains an invalid letter.
pub fn resolve_orientation(
    quat: &mut [f64; 4],
    degree: bool,
    sequence: [u8; 3],
    orient: &Orientation,
) -> Result<(), &'static str> {
    match orient.kind {
        OrientationType::Quat => Ok(()),
        OrientationType::AxisAngle => {
            let mut axis = [
                orient.axisangle[0],
                orient.axisangle[1],
                orient.axisangle[2],
            ];
            let mut angle = orient.axisangle[3];
            if degree {
                angle = angle / 180.0 * core::f64::consts::PI;
            }
            if norm_vec(&mut axis) < USER_EPS {
                return Err("axisangle too small");
            }
            let ang2 = 0.5 * angle;
            let s = ang2.sin();
            *quat = [ang2.cos(), s * axis[0], s * axis[1], s * axis[2]];
            Ok(())
        }
        OrientationType::XyAxes => {
            let mut x = [orient.xyaxes[0], orient.xyaxes[1], orient.xyaxes[2]];
            if norm_vec(&mut x) < USER_EPS {
                return Err("xaxis too small");
            }
            let mut y = [orient.xyaxes[3], orient.xyaxes[4], orient.xyaxes[5]];
            let d = dot3(x, y);
            y[0] -= x[0] * d;
            y[1] -= x[1] * d;
            y[2] -= x[2] * d;
            if norm_vec(&mut y) < USER_EPS {
                return Err("yaxis too small");
            }
            let mut z = cross3(x, y);
            if norm_vec(&mut z) < USER_EPS {
                return Err("cross(xaxis, yaxis) too small");
            }
            *quat = frame2quat(x, y, z);
            Ok(())
        }
        OrientationType::ZAxis => {
            let mut z = orient.zaxis;
            if norm_vec(&mut z) < USER_EPS {
                return Err("zaxis too small");
            }
            *quat = z2quat(z);
            Ok(())
        }
        OrientationType::Euler => {
            let mut euler = orient.euler;
            if degree {
                for a in &mut euler {
                    *a = *a / 180.0 * core::f64::consts::PI;
                }
            }
            let mut q = [1.0, 0.0, 0.0, 0.0];
            for i in 0..3 {
                let half = 0.5 * euler[i];
                let mut qrot = [half.cos(), 0.0, 0.0, 0.0];
                let sa = half.sin();
                match sequence[i] {
                    b'x' | b'X' => qrot[1] = sa,
                    b'y' | b'Y' => qrot[2] = sa,
                    b'z' | b'Z' => qrot[3] = sa,
                    _ => return Err("euler sequence can only contain x, y, z, X, Y, Z"),
                }
                q = if matches!(sequence[i], b'x' | b'y' | b'z') {
                    mul_quat(q, qrot)
                } else {
                    mul_quat(qrot, q)
                };
            }
            norm_vec(&mut q);
            *quat = q;
            Ok(())
        }
    }
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! MJCF 4.1.1 XML schema validator, enum keyword maps, and typed attribute parsers
//! (`src/xml/generated/mjcf_table.inc`, `src/xml/generated/mjcf_map.h`, `src/xml/xml_util.cc`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::missing_errors_doc,
    clippy::too_many_lines
)]

use std::collections::HashSet;
use std::sync::OnceLock;

use mujoco_types::{
    BiasType, CamLightMode, ColorSpace, ConeType, CtrlChart, DataType, DisableFlags, DynType,
    EnableFlags, EqualityType, FlexSelf, FricMix, GainType, GeomType, Integrator, JacobianType,
    JointType, LightType, LrMode, ObjType, ProjectionType, Real, SensorType, SleepPolicy, SolMix,
    SolverType, Stage, TextureRole, TextureType, ctrl_input, f64_to_real,
};

use crate::asset::{BuiltinType, MarkType};
use crate::flex::{FlexcompDof, FlexcompType};
use crate::mesh::{MeshBuiltin, MeshInertia};
use crate::spec::{
    ActuatorKind, AlignFree, Conflict, Embed, FlexSection, InertiaFromGeom, Limited, Orientation,
    OrientationType, Scaling, passthrough,
};
use crate::xml::dom::{XmlElement, XmlError};

// ------------------------------------ Keyword Maps (`mjcf_map.h`) --------------------------------

/// Look up a keyword in a static `(key, value)` slice.
#[must_use]
pub(crate) fn find_key<T: Copy>(map: &[(&str, T)], key: &str) -> Option<T> {
    map.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// Look up the canonical keyword string in a static keyword table.
#[must_use]
pub(crate) fn find_static_value<T: PartialEq>(
    map: &'static [(&'static str, T)],
    val: &T,
) -> Option<&'static str> {
    map.iter().find(|(_, v)| v == val).map(|(k, _)| *k)
}

pub(crate) const BOOL_MAP: &[(&str, bool)] = &[("false", false), ("true", true)];
pub(crate) const COORDINATE_MAP: &[(&str, i32)] = &[("local", 0), ("global", 1)];
pub(crate) const ANGLE_MAP: &[(&str, bool)] = &[("radian", false), ("degree", true)];
pub(crate) const FLUIDSHAPE_MAP: &[(&str, bool)] = &[("none", false), ("ellipsoid", true)];
pub(crate) const ENABLE_MAP: &[(&str, bool)] = &[("disable", false), ("enable", true)];
pub(crate) const FALSE_TRUE_AUTO_MAP: &[(&str, i32)] = &[("false", 0), ("true", 1), ("auto", 2)];
pub(crate) const LIMITED_MAP: &[(&str, Limited)] = &[
    ("false", Limited::False),
    ("true", Limited::True),
    ("auto", Limited::Auto),
];
pub(crate) const ALIGNFREE_MAP: &[(&str, AlignFree)] = &[
    ("false", AlignFree::False),
    ("true", AlignFree::True),
    ("auto", AlignFree::Auto),
];
pub(crate) const EMBED_MAP: &[(&str, Embed)] = &[
    ("false", Embed::False),
    ("true", Embed::True),
    ("auto", Embed::Auto),
];
pub(crate) const INERTIAFROMGEOM_MAP: &[(&str, InertiaFromGeom)] = &[
    ("false", InertiaFromGeom::False),
    ("true", InertiaFromGeom::True),
    ("auto", InertiaFromGeom::Auto),
];
pub(crate) const FALSE_AUTO_MAP: &[(&str, u8)] = &[("false", 0), ("auto", 1)];
pub(crate) const BODYSLEEP_MAP: &[(&str, SleepPolicy)] = &[
    ("auto", SleepPolicy::Auto),
    ("never", SleepPolicy::Never),
    ("allowed", SleepPolicy::Allowed),
    ("init", SleepPolicy::Init),
];
pub(crate) const JOINTTYPE_MAP: &[(&str, JointType)] = &[
    ("free", JointType::Free),
    ("ball", JointType::Ball),
    ("slide", JointType::Slide),
    ("hinge", JointType::Hinge),
];
pub(crate) const GEOMTYPE_MAP: &[(&str, GeomType)] = &[
    ("plane", GeomType::Plane),
    ("hfield", GeomType::Hfield),
    ("sphere", GeomType::Sphere),
    ("capsule", GeomType::Capsule),
    ("ellipsoid", GeomType::Ellipsoid),
    ("cylinder", GeomType::Cylinder),
    ("box", GeomType::Box),
    ("mesh", GeomType::Mesh),
    ("sdf", GeomType::Sdf),
];
pub(crate) const PROJECTION_MAP: &[(&str, ProjectionType)] = &[
    ("perspective", ProjectionType::Perspective),
    ("orthographic", ProjectionType::Orthographic),
    ("fisheye", ProjectionType::Fisheye),
];
pub(crate) const CAMLIGHT_MAP: &[(&str, CamLightMode)] = &[
    ("fixed", CamLightMode::Fixed),
    ("track", CamLightMode::Track),
    ("trackcom", CamLightMode::TrackCom),
    ("targetbody", CamLightMode::TargetBody),
    ("targetbodycom", CamLightMode::TargetBodyCom),
];
pub(crate) const LIGHTTYPE_MAP: &[(&str, LightType)] = &[
    ("spot", LightType::Spot),
    ("directional", LightType::Directional),
    ("point", LightType::Point),
    ("image", LightType::Image),
];
pub(crate) const TEXROLE_MAP: &[(&str, TextureRole)] = &[
    ("rgb", TextureRole::Rgb),
    ("occlusion", TextureRole::Occlusion),
    ("roughness", TextureRole::Roughness),
    ("metallic", TextureRole::Metallic),
    ("normal", TextureRole::Normal),
    ("opacity", TextureRole::Opacity),
    ("emissive", TextureRole::Emissive),
    ("rgba", TextureRole::Rgba),
    ("orm", TextureRole::Orm),
];
pub(crate) const INTEGRATOR_MAP: &[(&str, Integrator)] = &[
    ("Euler", Integrator::Euler),
    ("RK4", Integrator::Rk4),
    ("implicit", Integrator::Implicit),
    ("implicitfast", Integrator::ImplicitFast),
    ("discrete", Integrator::Discrete),
];
pub(crate) const CONE_MAP: &[(&str, ConeType)] = &[
    ("pyramidal", ConeType::Pyramidal),
    ("elliptic", ConeType::Elliptic),
];
pub(crate) const JACOBIAN_MAP: &[(&str, JacobianType)] = &[
    ("dense", JacobianType::Dense),
    ("sparse", JacobianType::Sparse),
    ("auto", JacobianType::Auto),
];
pub(crate) const SOLVER_MAP: &[(&str, SolverType)] = &[
    ("PGS", SolverType::Pgs),
    ("CG", SolverType::Cg),
    ("Newton", SolverType::Newton),
];
pub(crate) const SOLMIX_MAP: &[(&str, SolMix)] =
    &[("average", SolMix::Average), ("series", SolMix::Series)];
pub(crate) const FRICMIX_MAP: &[(&str, FricMix)] = &[
    ("max", FricMix::Max),
    ("geometric", FricMix::Geometric),
    ("min", FricMix::Min),
];
pub(crate) const EQUALITY_MAP: &[(&str, EqualityType)] = &[
    ("connect", EqualityType::Connect),
    ("weld", EqualityType::Weld),
    ("joint", EqualityType::Joint),
    ("tendon", EqualityType::Tendon),
    ("flex", EqualityType::Flex),
    ("flexvert", EqualityType::FlexVert),
    ("flexstrain", EqualityType::FlexStrain),
    ("distance", EqualityType::Distance),
];
pub(crate) const TEXTURE_MAP: &[(&str, TextureType)] = &[
    ("2d", TextureType::Tex2d),
    ("cube", TextureType::Cube),
    ("skybox", TextureType::Skybox),
];
pub(crate) const COLORSPACE_MAP: &[(&str, ColorSpace)] = &[
    ("auto", ColorSpace::Auto),
    ("linear", ColorSpace::Linear),
    ("sRGB", ColorSpace::Srgb),
];
pub(crate) const BUILTIN_MAP: &[(&str, BuiltinType)] = &[
    ("none", BuiltinType::None),
    ("gradient", BuiltinType::Gradient),
    ("checker", BuiltinType::Checker),
    ("flat", BuiltinType::Flat),
];
pub(crate) const MARK_MAP: &[(&str, MarkType)] = &[
    ("none", MarkType::None),
    ("edge", MarkType::Edge),
    ("cross", MarkType::Cross),
    ("random", MarkType::Random),
];
pub(crate) const ACTUATORTYPE_MAP: &[(&str, ActuatorKind)] = &[
    ("general", ActuatorKind::General),
    ("motor", ActuatorKind::Motor),
    ("position", ActuatorKind::Position),
    ("velocity", ActuatorKind::Velocity),
    ("intvelocity", ActuatorKind::IntVelocity),
    ("damper", ActuatorKind::Damper),
    ("cylinder", ActuatorKind::Cylinder),
    ("muscle", ActuatorKind::Muscle),
    ("adhesion", ActuatorKind::Adhesion),
    ("pid", ActuatorKind::Pid),
    ("orientation", ActuatorKind::Orientation),
    ("dcmotor", ActuatorKind::DcMotor),
];
pub(crate) const DYN_MAP: &[(&str, DynType)] = &[
    ("none", DynType::None),
    ("integrator", DynType::Integrator),
    ("filter", DynType::Filter),
    ("filterexact", DynType::FilterExact),
    ("muscle", DynType::Muscle),
    ("dcmotor", DynType::DcMotor),
    ("pid", DynType::Pid),
    ("user", DynType::User),
];
pub(crate) const GAIN_MAP: &[(&str, GainType)] = &[
    ("fixed", GainType::Fixed),
    ("affine", GainType::Affine),
    ("muscle", GainType::Muscle),
    ("dcmotor", GainType::DcMotor),
    ("so3", GainType::So3),
    ("pid", GainType::Pid),
    ("user", GainType::User),
];
pub(crate) const BIAS_MAP: &[(&str, BiasType)] = &[
    ("none", BiasType::None),
    ("affine", BiasType::Affine),
    ("muscle", BiasType::Muscle),
    ("dcmotor", BiasType::DcMotor),
    ("so3", BiasType::So3),
    ("user", BiasType::User),
];
pub(crate) const INPUTCHART_MAP: &[(&str, i32)] = &[
    ("expmap", CtrlChart::ExpMap as i32),
    ("quat", CtrlChart::Quat as i32),
];
pub(crate) const INPUTKEYWORD_MAP: &[(&str, i32)] = &[("none", ctrl_input::NONE)];
pub(crate) const INPUTBIT_MAP: &[(&str, i32)] = &[
    ("pos", ctrl_input::POS),
    ("vel", ctrl_input::VEL),
    ("ff", ctrl_input::FF),
    ("voltage", ctrl_input::VOLTAGE),
    ("pressure", ctrl_input::PRESSURE),
];
pub(crate) const INTERP_MAP: &[(&str, i32)] = &[("zoh", 0), ("linear", 1), ("cubic", 2)];
pub(crate) const STAGE_MAP: &[(&str, Stage)] = &[
    ("none", Stage::None),
    ("pos", Stage::Pos),
    ("vel", Stage::Vel),
    ("acc", Stage::Acc),
];
pub(crate) const DATATYPE_MAP: &[(&str, DataType)] = &[
    ("real", DataType::Real),
    ("positive", DataType::Positive),
    ("axis", DataType::Axis),
    ("quaternion", DataType::Quaternion),
];
pub(crate) const FRAMEOBJ_MAP: &[(&str, ObjType)] = &[
    ("body", ObjType::Body),
    ("xbody", ObjType::XBody),
    ("geom", ObjType::Geom),
    ("site", ObjType::Site),
    ("camera", ObjType::Camera),
];
pub(crate) const CONDATA_MAP: &[(&str, i32)] = &[
    ("found", 0),
    ("force", 1),
    ("torque", 2),
    ("dist", 3),
    ("pos", 4),
    ("normal", 5),
    ("tangent", 6),
    ("linvel", 7),
    ("angvel", 8),
];
pub(crate) const RAYDATA_MAP: &[(&str, i32)] = &[
    ("dist", 0),
    ("dir", 1),
    ("origin", 2),
    ("point", 3),
    ("normal", 4),
    ("depth", 5),
];
pub(crate) const CAMOUT_MAP: &[(&str, i32)] = &[
    ("rgb", 1 << 0),
    ("depth", 1 << 1),
    ("distance", 1 << 2),
    ("normal", 1 << 3),
    ("segmentation", 1 << 4),
];
pub(crate) const REDUCE_MAP: &[(&str, i32)] = &[
    ("none", 0),
    ("mindist", 1),
    ("maxforce", 2),
    ("netforce", 3),
];
pub(crate) const CONFLICT_MAP: &[(&str, Conflict)] = &[
    ("warning", Conflict::Warning),
    ("merge", Conflict::Merge),
    ("error", Conflict::Error),
];
pub(crate) const PASSTHROUGH_MAP: &[(&str, i32)] = &[
    ("none", passthrough::NONE),
    ("textures", passthrough::TEXTURES),
];
pub(crate) const SCALING_MAP: &[(&str, Scaling)] = &[
    ("similar", Scaling::Similar),
    ("geometry", Scaling::Geometry),
];
pub(crate) const LRMODE_MAP: &[(&str, LrMode)] = &[
    ("none", LrMode::None),
    ("muscle", LrMode::Muscle),
    ("muscleuser", LrMode::MuscleUser),
    ("all", LrMode::All),
];
pub(crate) const MESHINERTIA_MAP: &[(&str, MeshInertia)] = &[
    ("convex", MeshInertia::Convex),
    ("legacy", MeshInertia::Legacy),
    ("exact", MeshInertia::Exact),
    ("shell", MeshInertia::Shell),
];
pub(crate) const MESHBUILTIN_MAP: &[(&str, Option<MeshBuiltin>)] = &[
    ("none", None),
    ("sphere", Some(MeshBuiltin::Sphere)),
    ("hemisphere", Some(MeshBuiltin::Hemisphere)),
    ("cone", Some(MeshBuiltin::Cone)),
    ("supertorus", Some(MeshBuiltin::Supertorus)),
    ("supersphere", Some(MeshBuiltin::Supersphere)),
    ("wedge", Some(MeshBuiltin::Wedge)),
    ("plate", Some(MeshBuiltin::Plate)),
];
pub(crate) const FCOMP_MAP: &[(&str, FlexcompType)] = &[
    ("grid", FlexcompType::Grid),
    ("box", FlexcompType::Box),
    ("cylinder", FlexcompType::Cylinder),
    ("ellipsoid", FlexcompType::Ellipsoid),
    ("square", FlexcompType::Square),
    ("disc", FlexcompType::Disc),
    ("circle", FlexcompType::Circle),
    ("mesh", FlexcompType::Mesh),
    ("gmsh", FlexcompType::Gmsh),
    ("direct", FlexcompType::Direct),
];
pub(crate) const FDOF_MAP: &[(&str, FlexcompDof)] = &[
    ("full", FlexcompDof::Full),
    ("radial", FlexcompDof::Radial),
    ("trilinear", FlexcompDof::Trilinear),
    ("quadratic", FlexcompDof::Quadratic),
    ("2d", FlexcompDof::Dof2d),
];
pub(crate) const FLEXSELF_MAP: &[(&str, FlexSelf)] = &[
    ("none", FlexSelf::None),
    ("narrow", FlexSelf::Narrow),
    ("bvh", FlexSelf::Bvh),
    ("sap", FlexSelf::Sap),
    ("auto", FlexSelf::Auto),
];
pub(crate) const ELASTIC2D_MAP: &[(&str, i32)] =
    &[("none", 0), ("bend", 1), ("stretch", 2), ("both", 3)];
pub(crate) const FLEXSECTION_MAP: &[(&str, FlexSection)] =
    &[("circle", FlexSection::Circle), ("box", FlexSection::Box)];
pub(crate) const FLEXEQ_MAP: &[(&str, i32)] = &[("false", 0), ("true", 1), ("strain", 3)];
pub(crate) const ADHESIONSIDE_MAP: &[(&str, i32)] = &[("both", 0), ("pos", 1), ("neg", 2)];

/// `<option><flag>` disable flag keywords (`kDisableFlags` in `xml_base.h`).
pub(crate) const DISABLE_FLAGS: &[(&str, i32)] = &[
    ("constraint", DisableFlags::CONSTRAINT.bits().cast_signed()),
    ("equality", DisableFlags::EQUALITY.bits().cast_signed()),
    (
        "frictionloss",
        DisableFlags::FRICTIONLOSS.bits().cast_signed(),
    ),
    ("limit", DisableFlags::LIMIT.bits().cast_signed()),
    ("contact", DisableFlags::CONTACT.bits().cast_signed()),
    ("spring", DisableFlags::SPRING.bits().cast_signed()),
    ("damper", DisableFlags::DAMPER.bits().cast_signed()),
    ("gravity", DisableFlags::GRAVITY.bits().cast_signed()),
    ("clampctrl", DisableFlags::CLAMPCTRL.bits().cast_signed()),
    ("warmstart", DisableFlags::WARMSTART.bits().cast_signed()),
    (
        "filterparent",
        DisableFlags::FILTERPARENT.bits().cast_signed(),
    ),
    ("actuation", DisableFlags::ACTUATION.bits().cast_signed()),
    ("refsafe", DisableFlags::REFSAFE.bits().cast_signed()),
    ("sensor", DisableFlags::SENSOR.bits().cast_signed()),
    ("midphase", DisableFlags::MIDPHASE.bits().cast_signed()),
    ("eulerdamp", DisableFlags::EULERDAMP.bits().cast_signed()),
    ("autoreset", DisableFlags::AUTORESET.bits().cast_signed()),
    ("nativeccd", DisableFlags::NATIVECCD.bits().cast_signed()),
    ("island", DisableFlags::ISLAND.bits().cast_signed()),
    ("multiccd", DisableFlags::MULTICCD.bits().cast_signed()),
];

/// `<option><flag>` enable flag keywords (`kEnableFlags` in `xml_base.h`).
pub(crate) const ENABLE_FLAGS: &[(&str, i32)] = &[
    ("override", EnableFlags::OVERRIDE.bits().cast_signed()),
    ("energy", EnableFlags::ENERGY.bits().cast_signed()),
    ("fwdinv", EnableFlags::FWDINV.bits().cast_signed()),
    ("invdiscrete", EnableFlags::INVDISCRETE.bits().cast_signed()),
    ("sleep", EnableFlags::SLEEP.bits().cast_signed()),
    ("diagexact", EnableFlags::DIAGEXACT.bits().cast_signed()),
    ("ipc", EnableFlags::IPC.bits().cast_signed()),
    ("speculative", EnableFlags::SPECULATIVE.bits().cast_signed()),
    (
        "primalnoslip",
        EnableFlags::PRIMALNOSLIP.bits().cast_signed(),
    ),
];

/// Cube-face texture file attributes (`kCubeFileAttrs` in `xml_util.h`).
pub(crate) const CUBE_FILE_ATTRS: [&str; 6] = [
    "fileright",
    "fileleft",
    "fileup",
    "filedown",
    "filefront",
    "fileback",
];

/// Convert object type keyword string to [`ObjType`] (`mju_str2Type`).
#[must_use]
pub fn objtype_from_str(name: &str) -> ObjType {
    match name {
        "body" => ObjType::Body,
        "xbody" => ObjType::XBody,
        "joint" => ObjType::Joint,
        "dof" => ObjType::Dof,
        "geom" => ObjType::Geom,
        "site" => ObjType::Site,
        "camera" => ObjType::Camera,
        "light" => ObjType::Light,
        "flex" => ObjType::Flex,
        "mesh" => ObjType::Mesh,
        "skin" => ObjType::Skin,
        "hfield" => ObjType::Hfield,
        "texture" => ObjType::Texture,
        "material" => ObjType::Material,
        "pair" => ObjType::Pair,
        "exclude" => ObjType::Exclude,
        "equality" => ObjType::Equality,
        "tendon" => ObjType::Tendon,
        "actuator" => ObjType::Actuator,
        "sensor" => ObjType::Sensor,
        "numeric" => ObjType::Numeric,
        "text" => ObjType::Text,
        "tuple" => ObjType::Tuple,
        "key" => ObjType::Key,
        "plugin" => ObjType::Plugin,
        "frame" => ObjType::Frame,
        "default" => ObjType::Default,
        "model" => ObjType::Model,
        _ => ObjType::Unknown,
    }
}

/// Convert [`ObjType`] to its canonical XML string (`mju_type2Str`).
#[must_use]
pub const fn objtype_to_str(t: ObjType) -> &'static str {
    match t {
        ObjType::Unknown => "unknown",
        ObjType::Body => "body",
        ObjType::XBody => "xbody",
        ObjType::Joint => "joint",
        ObjType::Dof => "dof",
        ObjType::Geom => "geom",
        ObjType::Site => "site",
        ObjType::Camera => "camera",
        ObjType::Light => "light",
        ObjType::Flex => "flex",
        ObjType::Mesh => "mesh",
        ObjType::Skin => "skin",
        ObjType::Hfield => "hfield",
        ObjType::Texture => "texture",
        ObjType::Material => "material",
        ObjType::Pair => "pair",
        ObjType::Exclude => "exclude",
        ObjType::Equality => "equality",
        ObjType::Tendon => "tendon",
        ObjType::Actuator => "actuator",
        ObjType::Sensor => "sensor",
        ObjType::Numeric => "numeric",
        ObjType::Text => "text",
        ObjType::Tuple => "tuple",
        ObjType::Key => "key",
        ObjType::Plugin => "plugin",
        ObjType::Frame => "frame",
        ObjType::Default => "default",
        ObjType::Model => "model",
    }
}

/// Simple sensor dispatch descriptors matching `kSensorDispatch` in `mjcf_read_table.inc`.
#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct SimpleSensorDesc {
    pub(crate) tag: &'static str,
    pub(crate) kind: SensorType,
    pub(crate) objtype: ObjType,
    pub(crate) target_attr: Option<&'static str>,
    pub(crate) frame_obj: bool,
    pub(crate) has_ref: bool,
    pub(crate) is_camproj: bool,
    pub(crate) is_insidesite: bool,
}

pub(crate) const SIMPLE_SENSORS: &[SimpleSensorDesc] = &[
    SimpleSensorDesc {
        tag: "touch",
        kind: SensorType::Touch,
        objtype: ObjType::Site,
        target_attr: Some("site"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "accelerometer",
        kind: SensorType::Accelerometer,
        objtype: ObjType::Site,
        target_attr: Some("site"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "velocimeter",
        kind: SensorType::Velocimeter,
        objtype: ObjType::Site,
        target_attr: Some("site"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "gyro",
        kind: SensorType::Gyro,
        objtype: ObjType::Site,
        target_attr: Some("site"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "force",
        kind: SensorType::Force,
        objtype: ObjType::Site,
        target_attr: Some("site"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "torque",
        kind: SensorType::Torque,
        objtype: ObjType::Site,
        target_attr: Some("site"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "magnetometer",
        kind: SensorType::Magnetometer,
        objtype: ObjType::Site,
        target_attr: Some("site"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "camprojection",
        kind: SensorType::CamProjection,
        objtype: ObjType::Site,
        target_attr: Some("site"),
        frame_obj: false,
        has_ref: false,
        is_camproj: true,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "jointpos",
        kind: SensorType::JointPos,
        objtype: ObjType::Joint,
        target_attr: Some("joint"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "jointvel",
        kind: SensorType::JointVel,
        objtype: ObjType::Joint,
        target_attr: Some("joint"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "tendonpos",
        kind: SensorType::TendonPos,
        objtype: ObjType::Tendon,
        target_attr: Some("tendon"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "tendonvel",
        kind: SensorType::TendonVel,
        objtype: ObjType::Tendon,
        target_attr: Some("tendon"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "actuatorpos",
        kind: SensorType::ActuatorPos,
        objtype: ObjType::Actuator,
        target_attr: Some("actuator"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "actuatorvel",
        kind: SensorType::ActuatorVel,
        objtype: ObjType::Actuator,
        target_attr: Some("actuator"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "actuatorfrc",
        kind: SensorType::ActuatorFrc,
        objtype: ObjType::Actuator,
        target_attr: Some("actuator"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "jointactuatorfrc",
        kind: SensorType::JointActFrc,
        objtype: ObjType::Joint,
        target_attr: Some("joint"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "tendonactuatorfrc",
        kind: SensorType::TendonActFrc,
        objtype: ObjType::Tendon,
        target_attr: Some("tendon"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "ballquat",
        kind: SensorType::BallQuat,
        objtype: ObjType::Joint,
        target_attr: Some("joint"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "ballangvel",
        kind: SensorType::BallAngVel,
        objtype: ObjType::Joint,
        target_attr: Some("joint"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "jointlimitpos",
        kind: SensorType::JointLimitPos,
        objtype: ObjType::Joint,
        target_attr: Some("joint"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "jointlimitvel",
        kind: SensorType::JointLimitVel,
        objtype: ObjType::Joint,
        target_attr: Some("joint"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "jointlimitfrc",
        kind: SensorType::JointLimitFrc,
        objtype: ObjType::Joint,
        target_attr: Some("joint"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "tendonlimitpos",
        kind: SensorType::TendonLimitPos,
        objtype: ObjType::Tendon,
        target_attr: Some("tendon"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "tendonlimitvel",
        kind: SensorType::TendonLimitVel,
        objtype: ObjType::Tendon,
        target_attr: Some("tendon"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "tendonlimitfrc",
        kind: SensorType::TendonLimitFrc,
        objtype: ObjType::Tendon,
        target_attr: Some("tendon"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "framepos",
        kind: SensorType::FramePos,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: true,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "framequat",
        kind: SensorType::FrameQuat,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: true,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "framexaxis",
        kind: SensorType::FrameXAxis,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: true,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "frameyaxis",
        kind: SensorType::FrameYAxis,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: true,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "framezaxis",
        kind: SensorType::FrameZAxis,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: true,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "framelinvel",
        kind: SensorType::FrameLinVel,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: true,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "frameangvel",
        kind: SensorType::FrameAngVel,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: true,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "framelinacc",
        kind: SensorType::FrameLinAcc,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "frameangacc",
        kind: SensorType::FrameAngAcc,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: true,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "insidesite",
        kind: SensorType::InsideSite,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: true,
    },
    SimpleSensorDesc {
        tag: "subtreecom",
        kind: SensorType::SubtreeCom,
        objtype: ObjType::Body,
        target_attr: Some("body"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "subtreelinvel",
        kind: SensorType::SubtreeLinVel,
        objtype: ObjType::Body,
        target_attr: Some("body"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "subtreeangmom",
        kind: SensorType::SubtreeAngMom,
        objtype: ObjType::Body,
        target_attr: Some("body"),
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "e_potential",
        kind: SensorType::EPotential,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "e_kinetic",
        kind: SensorType::EKinetic,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
    SimpleSensorDesc {
        tag: "clock",
        kind: SensorType::Clock,
        objtype: ObjType::Unknown,
        target_attr: None,
        frame_obj: false,
        has_ref: false,
        is_camproj: false,
        is_insidesite: false,
    },
];

// ------------------------------------ Typed Attribute Readers ------------------------------------

/// Read a string attribute, optionally returning an error when absent.
pub fn read_attr_str<'a>(
    elem: &'a XmlElement,
    attr: &str,
    required: bool,
) -> Result<Option<&'a str>, XmlError> {
    match elem.attr(attr) {
        Some(v) => Ok(Some(v)),
        None if required => Err(XmlError::at_elem(
            elem,
            format!("required attribute missing: '{attr}'"),
        )),
        None => Ok(None),
    }
}

/// Read a space-separated string vector attribute (`mjs_setStringVec`).
pub fn read_attr_string_vec(
    elem: &XmlElement,
    attr: &str,
    required: bool,
) -> Result<Option<Vec<String>>, XmlError> {
    let Some(raw) = read_attr_str(elem, attr, required)? else {
        return Ok(None);
    };
    Ok(Some(raw.split_whitespace().map(str::to_owned).collect()))
}

fn parse_f64_token(tok: &str, elem: &XmlElement, attr: &str) -> Result<f64, XmlError> {
    if let Ok(v) = tok.parse::<f64>() {
        return Ok(v);
    }
    let lower = tok.to_ascii_lowercase();
    match lower.as_str() {
        "inf" | "+inf" => Ok(f64::INFINITY),
        "-inf" => Ok(f64::NEG_INFINITY),
        "nan" | "+nan" => Ok(f64::NAN),
        "-nan" => Ok(-f64::NAN),
        _ => Err(XmlError::at_elem(
            elem,
            format!("bad format in attribute '{attr}': '{tok}'"),
        )),
    }
}

fn parse_f32_token(tok: &str, elem: &XmlElement, attr: &str) -> Result<f32, XmlError> {
    if let Ok(v) = tok.parse::<f32>() {
        return Ok(v);
    }
    let lower = tok.to_ascii_lowercase();
    match lower.as_str() {
        "inf" | "+inf" => Ok(f32::INFINITY),
        "-inf" => Ok(f32::NEG_INFINITY),
        "nan" | "+nan" => Ok(f32::NAN),
        "-nan" => Ok(-f32::NAN),
        _ => Err(XmlError::at_elem(
            elem,
            format!("bad format in attribute '{attr}': '{tok}'"),
        )),
    }
}

fn parse_i32_token(tok: &str, elem: &XmlElement, attr: &str) -> Result<i32, XmlError> {
    tok.parse::<i32>()
        .map_err(|_| XmlError::at_elem(elem, format!("bad integer in attribute '{attr}': '{tok}'")))
}

/// Read a variable-length `Vec<f64>` attribute (`ReadAttrVec<double>`).
pub fn read_vec_f64(
    elem: &XmlElement,
    attr: &str,
    required: bool,
) -> Result<Option<Vec<f64>>, XmlError> {
    let Some(raw) = elem.attr(attr) else {
        if required {
            return Err(XmlError::at_elem(
                elem,
                format!("required attribute missing: '{attr}'"),
            ));
        }
        return Ok(None);
    };
    let mut vals = Vec::new();
    for tok in raw.split_whitespace() {
        vals.push(parse_f64_token(tok, elem, attr)?);
    }
    if vals.is_empty() {
        if required {
            return Err(XmlError::at_elem(
                elem,
                format!("required attribute missing: '{attr}'"),
            ));
        }
        return Ok(None);
    }
    Ok(Some(vals))
}

/// Read a variable-length `Vec<f32>` attribute (`ReadAttrVec<float>`).
pub fn read_vec_f32(
    elem: &XmlElement,
    attr: &str,
    required: bool,
) -> Result<Option<Vec<f32>>, XmlError> {
    let Some(raw) = elem.attr(attr) else {
        if required {
            return Err(XmlError::at_elem(
                elem,
                format!("required attribute missing: '{attr}'"),
            ));
        }
        return Ok(None);
    };
    let mut vals = Vec::new();
    for tok in raw.split_whitespace() {
        vals.push(parse_f32_token(tok, elem, attr)?);
    }
    if vals.is_empty() {
        if required {
            return Err(XmlError::at_elem(
                elem,
                format!("required attribute missing: '{attr}'"),
            ));
        }
        return Ok(None);
    }
    Ok(Some(vals))
}

/// Read a variable-length `Vec<i32>` attribute (`ReadAttrVec<int>`).
pub fn read_vec_i32(
    elem: &XmlElement,
    attr: &str,
    required: bool,
) -> Result<Option<Vec<i32>>, XmlError> {
    let Some(raw) = elem.attr(attr) else {
        if required {
            return Err(XmlError::at_elem(
                elem,
                format!("required attribute missing: '{attr}'"),
            ));
        }
        return Ok(None);
    };
    let mut vals = Vec::new();
    for tok in raw.split_whitespace() {
        vals.push(parse_i32_token(tok, elem, attr)?);
    }
    if vals.is_empty() {
        if required {
            return Err(XmlError::at_elem(
                elem,
                format!("required attribute missing: '{attr}'"),
            ));
        }
        return Ok(None);
    }
    Ok(Some(vals))
}

/// Read up to `dst.len()` `f64` values into `dst`, returning the number of values read.
pub fn read_f64_slice(
    elem: &XmlElement,
    attr: &str,
    dst: &mut [f64],
    required: bool,
    exact: bool,
) -> Result<usize, XmlError> {
    let Some(vals) = read_vec_f64(elem, attr, required)? else {
        return Ok(0);
    };
    if exact && vals.len() < dst.len() {
        return Err(XmlError::at_elem(
            elem,
            format!("attribute '{attr}' does not have enough data"),
        ));
    }
    if vals.len() > dst.len() {
        return Err(XmlError::at_elem(
            elem,
            format!("attribute '{attr}' has too much data"),
        ));
    }
    dst[..vals.len()].copy_from_slice(&vals);
    Ok(vals.len())
}

/// Read up to `dst.len()` `Real` values into `dst`, returning the number of values read.
pub fn read_real_slice(
    elem: &XmlElement,
    attr: &str,
    dst: &mut [Real],
    required: bool,
    exact: bool,
) -> Result<usize, XmlError> {
    let Some(vals) = read_vec_f64(elem, attr, required)? else {
        return Ok(0);
    };
    if exact && vals.len() < dst.len() {
        return Err(XmlError::at_elem(
            elem,
            format!("attribute '{attr}' does not have enough data"),
        ));
    }
    if vals.len() > dst.len() {
        return Err(XmlError::at_elem(
            elem,
            format!("attribute '{attr}' has too much data"),
        ));
    }
    for (d, &v) in dst.iter_mut().zip(vals.iter()) {
        *d = f64_to_real(v);
    }
    Ok(vals.len())
}

/// Read up to `dst.len()` `f32` values into `dst`, returning the number of values read.
pub fn read_f32_slice(
    elem: &XmlElement,
    attr: &str,
    dst: &mut [f32],
    required: bool,
    exact: bool,
) -> Result<usize, XmlError> {
    let Some(vals) = read_vec_f32(elem, attr, required)? else {
        return Ok(0);
    };
    if exact && vals.len() < dst.len() {
        return Err(XmlError::at_elem(
            elem,
            format!("attribute '{attr}' does not have enough data"),
        ));
    }
    if vals.len() > dst.len() {
        return Err(XmlError::at_elem(
            elem,
            format!("attribute '{attr}' has too much data"),
        ));
    }
    dst[..vals.len()].copy_from_slice(&vals);
    Ok(vals.len())
}

/// Read up to `dst.len()` `i32` values into `dst`, returning the number of values read.
pub fn read_i32_slice(
    elem: &XmlElement,
    attr: &str,
    dst: &mut [i32],
    required: bool,
    exact: bool,
) -> Result<usize, XmlError> {
    let Some(vals) = read_vec_i32(elem, attr, required)? else {
        return Ok(0);
    };
    if exact && vals.len() < dst.len() {
        return Err(XmlError::at_elem(
            elem,
            format!("attribute '{attr}' does not have enough data"),
        ));
    }
    if vals.len() > dst.len() {
        return Err(XmlError::at_elem(
            elem,
            format!("attribute '{attr}' has too much data"),
        ));
    }
    dst[..vals.len()].copy_from_slice(&vals);
    Ok(vals.len())
}

/// Read a single `f64` attribute.
pub fn read_f64(
    elem: &XmlElement,
    attr: &str,
    dst: &mut f64,
    required: bool,
) -> Result<bool, XmlError> {
    let mut tmp = [*dst];
    let n = read_f64_slice(elem, attr, &mut tmp, required, true)?;
    if n > 0 {
        *dst = tmp[0];
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Read a single `Real` attribute.
pub fn read_real(
    elem: &XmlElement,
    attr: &str,
    dst: &mut Real,
    required: bool,
) -> Result<bool, XmlError> {
    let mut tmp = [*dst];
    let n = read_real_slice(elem, attr, &mut tmp, required, true)?;
    if n > 0 {
        *dst = tmp[0];
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Read a single `f32` attribute.
pub fn read_f32(
    elem: &XmlElement,
    attr: &str,
    dst: &mut f32,
    required: bool,
) -> Result<bool, XmlError> {
    let mut tmp = [*dst];
    let n = read_f32_slice(elem, attr, &mut tmp, required, true)?;
    if n > 0 {
        *dst = tmp[0];
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Read a single `i32` attribute.
pub fn read_i32(
    elem: &XmlElement,
    attr: &str,
    dst: &mut i32,
    required: bool,
) -> Result<bool, XmlError> {
    let mut tmp = [*dst];
    let n = read_i32_slice(elem, attr, &mut tmp, required, true)?;
    if n > 0 {
        *dst = tmp[0];
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Read a quaternion attribute, rejecting the identically zero quaternion (`ReadQuat`).
pub fn read_quat(elem: &XmlElement, attr: &str, dst: &mut [f64; 4]) -> Result<bool, XmlError> {
    let n = read_f64_slice(elem, attr, dst, false, true)?;
    if n == 0 {
        return Ok(false);
    }
    if dst[0] == 0.0 && dst[1] == 0.0 && dst[2] == 0.0 && dst[3] == 0.0 {
        return Err(XmlError::at_elem(elem, "zero quaternion is not allowed"));
    }
    Ok(true)
}

/// Read alternative orientation attributes (`ReadAlternative` in `xml_base.cc`).
pub fn read_alternative(elem: &XmlElement, alt: &mut Orientation) -> Result<usize, XmlError> {
    let mut numspec = usize::from(elem.has_attr("quat"));
    if numspec > 0 {
        alt.kind = OrientationType::Quat;
    }
    if read_f64_slice(elem, "axisangle", &mut alt.axisangle, false, true)? > 0 {
        numspec += 1;
        alt.kind = OrientationType::AxisAngle;
    }
    if read_f64_slice(elem, "xyaxes", &mut alt.xyaxes, false, true)? > 0 {
        numspec += 1;
        alt.kind = OrientationType::XyAxes;
    }
    if read_f64_slice(elem, "zaxis", &mut alt.zaxis, false, true)? > 0 {
        numspec += 1;
        alt.kind = OrientationType::ZAxis;
    }
    if read_f64_slice(elem, "euler", &mut alt.euler, false, true)? > 0 {
        numspec += 1;
        alt.kind = OrientationType::Euler;
    }
    if numspec > 1 {
        return Err(XmlError::at_elem(
            elem,
            "multiple orientation specifiers are not allowed",
        ));
    }
    Ok(numspec)
}

/// Map a single keyword attribute (`MapValue`).
pub fn map_value<T: Copy>(
    elem: &XmlElement,
    attr: &str,
    map: &[(&str, T)],
    required: bool,
) -> Result<Option<T>, XmlError> {
    let Some(raw) = read_attr_str(elem, attr, required)? else {
        return Ok(None);
    };
    let val = find_key(map, raw)
        .ok_or_else(|| XmlError::at_elem(elem, format!("invalid keyword: '{raw}'")))?;
    Ok(Some(val))
}

/// Map a space-separated unique keyword list (`MapValues`).
pub fn map_values<T: Copy>(
    elem: &XmlElement,
    attr: &str,
    map: &[(&str, T)],
    required: bool,
) -> Result<Vec<T>, XmlError> {
    let Some(raw) = read_attr_str(elem, attr, required)? else {
        return Ok(Vec::new());
    };
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out = Vec::new();
    for tok in raw.split_whitespace() {
        if !seen.insert(tok) {
            return Err(XmlError::at_elem(
                elem,
                format!("duplicate keyword: '{tok}'"),
            ));
        }
        let val = find_key(map, tok)
            .ok_or_else(|| XmlError::at_elem(elem, format!("invalid keyword: '{tok}'")))?;
        out.push(val);
    }
    Ok(out)
}

// ------------------------------------ MJCF 4.1.1 Schema Tree -------------------------------------

#[derive(Clone, Copy, Debug)]
enum Cardinality {
    Required,  // '!'
    Optional,  // '?'
    Many,      // '*'
    Recursive, // 'R'
}

#[derive(Clone, Copy, Debug)]
enum ConstraintKind {
    Exclusive, // 'e'
    Together,  // 't'
    OneOf,     // 'o'
}

struct Constraint {
    kind: ConstraintKind,
    bundles: Vec<Vec<&'static str>>,
    bundle_list: String,
}

impl Constraint {
    fn new(kind: ConstraintKind, spec: &'static str) -> Self {
        let bundles: Vec<Vec<&'static str>> = spec
            .split('|')
            .map(|group| group.split_whitespace().collect())
            .collect();
        let mut list = String::new();
        for (i, b) in bundles.iter().enumerate() {
            if i > 0 {
                list.push_str(", ");
            }
            if b.len() == 1 {
                list.push('\'');
                list.push_str(b[0]);
                list.push('\'');
            } else {
                list.push('(');
                for (j, a) in b.iter().enumerate() {
                    if j > 0 {
                        list.push_str(", ");
                    }
                    list.push('\'');
                    list.push_str(a);
                    list.push('\'');
                }
                list.push(')');
            }
        }
        Self {
            kind,
            bundles,
            bundle_list: list,
        }
    }
}

/// Compiled MJCF 4.1.1 validation schema (`mjXSchema`).
pub struct MjcfSchema {
    name: &'static str,
    card: Cardinality,
    attrs: Vec<&'static str>,
    constraints: Vec<Constraint>,
    children: Vec<MjcfSchema>,
}

impl MjcfSchema {
    fn node(
        name: &'static str,
        card: Cardinality,
        attrs: &[&'static str],
        constraints: &[(ConstraintKind, &'static str)],
        children: Vec<MjcfSchema>,
    ) -> Self {
        let mut sorted = attrs.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let constraints = constraints
            .iter()
            .map(|&(k, s)| Constraint::new(k, s))
            .collect();
        Self {
            name,
            card,
            attrs: sorted,
            constraints,
            children,
        }
    }

    fn leaf(
        name: &'static str,
        card: Cardinality,
        attrs: &[&'static str],
        constraints: &[(ConstraintKind, &'static str)],
    ) -> Self {
        Self::node(name, card, attrs, constraints, Vec::new())
    }

    /// Return the global singleton MJCF 4.1.1 schema instance.
    #[must_use]
    pub fn global() -> &'static Self {
        static SCHEMA: OnceLock<MjcfSchema> = OnceLock::new();
        SCHEMA.get_or_init(build_mjcf_schema)
    }

    /// Validate an XML root element against the MJCF 4.1.1 schema.
    pub fn validate(&self, root: &XmlElement) -> Result<(), XmlError> {
        self.check(root, 0)
    }

    fn name_matches(&self, elem: &XmlElement, level: usize) -> bool {
        if self.name == "body" {
            return (level == 1 && elem.tag == "worldbody")
                || (level != 1 && elem.tag == "body")
                || (level >= 1 && (elem.tag == "frame" || elem.tag == "replicate"));
        }
        self.name == elem.tag
    }

    fn allowed_attr(&self, elem: &XmlElement, attr: &str, level: usize) -> bool {
        if level == 0 && (attr.contains(':') || attr == "xmlns") {
            return true;
        }
        if self.name == "body" {
            match elem.tag.as_str() {
                "worldbody" => return false,
                "frame" => {
                    const FRAME_ATTRS: &[&str] = &[
                        "axisangle",
                        "childclass",
                        "euler",
                        "massscale",
                        "name",
                        "pos",
                        "quat",
                        "scale",
                        "scaling",
                        "xyaxes",
                        "zaxis",
                    ];
                    return FRAME_ATTRS.binary_search(&attr).is_ok();
                }
                "replicate" => {
                    const REPLICATE_ATTRS: &[&str] =
                        &["childclass", "count", "euler", "offset", "sep"];
                    return REPLICATE_ATTRS.binary_search(&attr).is_ok();
                }
                _ => {}
            }
        }
        self.attrs.binary_search(&attr).is_ok()
    }

    fn check_constraints(&self, elem: &XmlElement) -> Result<(), XmlError> {
        for con in &self.constraints {
            let mut n_any = 0_usize;
            let mut n_all = 0_usize;
            let mut n_attr = 0_usize;
            let mut n_present = 0_usize;
            for bundle in &con.bundles {
                let mut any = false;
                let mut all = true;
                for &attr in bundle {
                    let present = elem.has_attr(attr);
                    any |= present;
                    all &= present;
                    n_attr += 1;
                    n_present += usize::from(present);
                }
                n_any += usize::from(any);
                n_all += usize::from(all);
            }
            match con.kind {
                ConstraintKind::Exclusive => {
                    if n_any > 1 {
                        return Err(XmlError::at_elem(
                            elem,
                            format!(
                                "Schema violation: at most one of {} can be specified",
                                con.bundle_list
                            ),
                        ));
                    }
                }
                ConstraintKind::Together => {
                    if n_present != 0 && n_present != n_attr {
                        return Err(XmlError::at_elem(
                            elem,
                            format!(
                                "Schema violation: attributes {} must be specified together",
                                con.bundle_list
                            ),
                        ));
                    }
                }
                ConstraintKind::OneOf => {
                    if n_all == 0 {
                        return Err(XmlError::at_elem(
                            elem,
                            format!(
                                "Schema violation: one of {} must be specified",
                                con.bundle_list
                            ),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn check(&self, elem: &XmlElement, level: usize) -> Result<(), XmlError> {
        if !self.name_matches(elem, level) {
            return Err(XmlError::at_elem(
                elem,
                "Schema violation: unrecognized element",
            ));
        }

        // Validate attributes.
        for (attr, _) in &elem.attrs {
            if !self.allowed_attr(elem, attr, level) {
                if elem.tag == "worldbody" {
                    return Err(XmlError::at_elem(elem, "World body cannot have attributes"));
                }
                return Err(XmlError::at_elem(
                    elem,
                    format!("Schema violation: unrecognized attribute: '{attr}'"),
                ));
            }
        }

        // Validate presence constraints.
        self.check_constraints(elem)?;

        let mut refcnt = vec![0_usize; self.children.len()];
        for sub in elem.child_elements() {
            let mut matched = false;
            if matches!(self.card, Cardinality::Recursive) && self.name_matches(sub, level + 1) {
                self.check(sub, level + 1)?;
                matched = true;
            }
            if !matched {
                for (i, sub_schema) in self.children.iter().enumerate() {
                    if sub_schema.name_matches(sub, level + 1) {
                        sub_schema.check(sub, level + 1)?;
                        refcnt[i] += 1;
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                return Err(XmlError::at_elem(
                    sub,
                    "Schema violation: unrecognized element",
                ));
            }
        }

        for (i, sub_schema) in self.children.iter().enumerate() {
            match sub_schema.card {
                Cardinality::Required => {
                    if refcnt[i] > 1 {
                        return Err(XmlError::at_elem(
                            elem,
                            format!(
                                "Schema violation: unique element '{}' found {} times",
                                sub_schema.name, refcnt[i]
                            ),
                        ));
                    } else if refcnt[i] == 0 {
                        return Err(XmlError::at_elem(
                            elem,
                            format!(
                                "Schema violation: element '{}' is required",
                                sub_schema.name
                            ),
                        ));
                    }
                }
                Cardinality::Optional => {
                    if refcnt[i] > 1 {
                        return Err(XmlError::at_elem(
                            elem,
                            format!(
                                "Schema violation: unique element '{}' found {} times",
                                sub_schema.name, refcnt[i]
                            ),
                        ));
                    }
                }
                Cardinality::Many | Cardinality::Recursive => {}
            }
        }

        Ok(())
    }
}

fn plugin_config_node() -> MjcfSchema {
    MjcfSchema::node(
        "plugin",
        Cardinality::Many,
        &["plugin", "instance"],
        &[],
        vec![MjcfSchema::leaf(
            "config",
            Cardinality::Many,
            &["key", "value"],
            &[],
        )],
    )
}

fn build_mjcf_schema() -> MjcfSchema {
    use Cardinality::{Many, Optional, Recursive, Required};
    use ConstraintKind::{Exclusive, OneOf, Together};

    let compiler = MjcfSchema::node(
        "compiler",
        Many,
        &[
            "autolimits",
            "boundmass",
            "boundinertia",
            "settotalmass",
            "balanceinertia",
            "strippath",
            "coordinate",
            "angle",
            "fitaabb",
            "eulerseq",
            "meshdir",
            "texturedir",
            "discardvisual",
            "usethread",
            "fusestatic",
            "inertiafromgeom",
            "inertiagrouprange",
            "saveinertial",
            "savecompiled",
            "savecanonical",
            "assetdir",
            "alignfree",
            "conflict",
            "passthrough",
        ],
        &[],
        vec![MjcfSchema::leaf(
            "lengthrange",
            Optional,
            &[
                "mode",
                "useexisting",
                "uselimit",
                "accel",
                "maxforce",
                "timeconst",
                "timestep",
                "inttotal",
                "interval",
                "tolrange",
            ],
            &[],
        )],
    );

    let option = MjcfSchema::node(
        "option",
        Many,
        &[
            "timestep",
            "impratio",
            "tolerance",
            "ls_tolerance",
            "noslip_tolerance",
            "ccd_tolerance",
            "sleep_tolerance",
            "gravity",
            "wind",
            "magnetic",
            "density",
            "viscosity",
            "o_margin",
            "o_solref",
            "o_solimp",
            "o_friction",
            "integrator",
            "cone",
            "jacobian",
            "solver",
            "iterations",
            "ls_iterations",
            "noslip_iterations",
            "ccd_iterations",
            "sdf_iterations",
            "sdf_initpoints",
            "actuatorgroupdisable",
            "fricmix",
            "solmix",
        ],
        &[],
        vec![MjcfSchema::leaf(
            "flag",
            Optional,
            &[
                "constraint",
                "equality",
                "frictionloss",
                "limit",
                "contact",
                "spring",
                "damper",
                "gravity",
                "clampctrl",
                "warmstart",
                "filterparent",
                "actuation",
                "refsafe",
                "sensor",
                "midphase",
                "eulerdamp",
                "autoreset",
                "nativeccd",
                "island",
                "multiccd",
                "override",
                "energy",
                "fwdinv",
                "invdiscrete",
                "sleep",
                "diagexact",
                "ipc",
                "speculative",
                "primalnoslip",
            ],
            &[],
        )],
    );

    let size = MjcfSchema::leaf(
        "size",
        Many,
        &[
            "memory",
            "njmax",
            "nconmax",
            "nstack",
            "nuserdata",
            "nkey",
            "nuser_body",
            "nuser_jnt",
            "nuser_geom",
            "nuser_site",
            "nuser_cam",
            "nuser_tendon",
            "nuser_actuator",
            "nuser_sensor",
        ],
        &[(Exclusive, "memory|nstack"), (Exclusive, "memory|njmax")],
    );

    let statistic = MjcfSchema::leaf(
        "statistic",
        Many,
        &["meaninertia", "meanmass", "meansize", "extent", "center"],
        &[],
    );

    let visual = MjcfSchema::node(
        "visual",
        Many,
        &[],
        &[],
        vec![
            MjcfSchema::leaf(
                "global",
                Optional,
                &[
                    "cameraid",
                    "orthographic",
                    "fovy",
                    "ipd",
                    "azimuth",
                    "elevation",
                    "linewidth",
                    "glow",
                    "offwidth",
                    "offheight",
                    "realtime",
                    "ellipsoidinertia",
                    "bvactive",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "quality",
                Optional,
                &[
                    "shadowsize",
                    "offsamples",
                    "numslices",
                    "numstacks",
                    "numquads",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "headlight",
                Optional,
                &["ambient", "diffuse", "specular", "active"],
                &[],
            ),
            MjcfSchema::leaf(
                "map",
                Optional,
                &[
                    "stiffness",
                    "stiffnessrot",
                    "force",
                    "torque",
                    "alpha",
                    "fogstart",
                    "fogend",
                    "znear",
                    "zfar",
                    "haze",
                    "shadowclip",
                    "shadowscale",
                    "actuatortendon",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "scale",
                Optional,
                &[
                    "forcewidth",
                    "contactwidth",
                    "contactheight",
                    "connect",
                    "com",
                    "camera",
                    "light",
                    "selectpoint",
                    "jointlength",
                    "jointwidth",
                    "actuatorlength",
                    "actuatorwidth",
                    "framelength",
                    "framewidth",
                    "constraint",
                    "slidercrank",
                    "frustum",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "rgba",
                Optional,
                &[
                    "fog",
                    "haze",
                    "force",
                    "inertia",
                    "joint",
                    "actuator",
                    "actuatornegative",
                    "actuatorpositive",
                    "com",
                    "camera",
                    "light",
                    "selectpoint",
                    "connect",
                    "contactpoint",
                    "contactforce",
                    "contactfriction",
                    "contacttorque",
                    "contactgap",
                    "rangefinder",
                    "constraint",
                    "slidercrank",
                    "crankbroken",
                    "frustum",
                    "bv",
                    "bvactive",
                ],
                &[],
            ),
        ],
    );

    let default = MjcfSchema::node(
        "default",
        Recursive,
        &["class"],
        &[],
        vec![
            MjcfSchema::leaf("mesh", Optional, &["scale", "maxhullvert", "inertia"], &[]),
            MjcfSchema::leaf(
                "texture",
                Optional,
                &[
                    "type",
                    "colorspace",
                    "gridsize",
                    "gridlayout",
                    "builtin",
                    "rgb1",
                    "rgb2",
                    "mark",
                    "markrgb",
                    "random",
                    "width",
                    "height",
                    "hflip",
                    "vflip",
                    "nchannel",
                    "embed",
                ],
                &[],
            ),
            MjcfSchema::node(
                "material",
                Optional,
                &[
                    "texture",
                    "texrepeat",
                    "texuniform",
                    "emission",
                    "specular",
                    "shininess",
                    "reflectance",
                    "metallic",
                    "roughness",
                    "rgba",
                ],
                &[],
                vec![MjcfSchema::leaf("layer", Many, &["texture", "role"], &[])],
            ),
            MjcfSchema::leaf(
                "joint",
                Optional,
                &[
                    "type",
                    "group",
                    "pos",
                    "axis",
                    "springdamper",
                    "limited",
                    "actuatorfrclimited",
                    "solreflimit",
                    "solimplimit",
                    "solreffriction",
                    "solimpfriction",
                    "stiffness",
                    "range",
                    "actuatorfrcrange",
                    "actuatorgravcomp",
                    "margin",
                    "ref",
                    "springref",
                    "springyield",
                    "armature",
                    "damping",
                    "frictionloss",
                    "user",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "geom",
                Optional,
                &[
                    "type",
                    "contype",
                    "conaffinity",
                    "condim",
                    "group",
                    "priority",
                    "size",
                    "material",
                    "friction",
                    "mass",
                    "density",
                    "shellinertia",
                    "solmix",
                    "solref",
                    "solimp",
                    "margin",
                    "gap",
                    "surfacevel",
                    "adhesion",
                    "fromto",
                    "pos",
                    "quat",
                    "axisangle",
                    "xyaxes",
                    "zaxis",
                    "euler",
                    "hfield",
                    "mesh",
                    "fitscale",
                    "rgba",
                    "castshadow",
                    "fluidshape",
                    "fluidcoef",
                    "user",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "site",
                Optional,
                &[
                    "type",
                    "group",
                    "pos",
                    "quat",
                    "axisangle",
                    "xyaxes",
                    "zaxis",
                    "euler",
                    "material",
                    "mesh",
                    "size",
                    "fromto",
                    "rgba",
                    "user",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "camera",
                Optional,
                &[
                    "projection",
                    "fovy",
                    "ipd",
                    "resolution",
                    "output",
                    "pos",
                    "quat",
                    "axisangle",
                    "xyaxes",
                    "zaxis",
                    "euler",
                    "mode",
                    "focal",
                    "focalpixel",
                    "principal",
                    "principalpixel",
                    "sensorsize",
                    "distortion",
                    "user",
                ],
                &[(Exclusive, "fovy|sensorsize")],
            ),
            MjcfSchema::leaf(
                "light",
                Optional,
                &[
                    "directional",
                    "type",
                    "castshadow",
                    "active",
                    "pos",
                    "dir",
                    "bulbradius",
                    "intensity",
                    "range",
                    "attenuation",
                    "cutoff",
                    "softness",
                    "exponent",
                    "ambient",
                    "diffuse",
                    "specular",
                    "mode",
                ],
                &[(Exclusive, "directional|type")],
            ),
            MjcfSchema::leaf(
                "pair",
                Optional,
                &[
                    "condim",
                    "friction",
                    "solref",
                    "solreffriction",
                    "solimp",
                    "gap",
                    "margin",
                    "adhesion",
                ],
                &[],
            ),
            MjcfSchema::leaf("equality", Optional, &["active", "solref", "solimp"], &[]),
            MjcfSchema::leaf(
                "tendon",
                Optional,
                &[
                    "group",
                    "limited",
                    "actuatorfrclimited",
                    "range",
                    "actuatorfrcrange",
                    "solreflimit",
                    "solimplimit",
                    "solreffriction",
                    "solimpfriction",
                    "frictionloss",
                    "springlength",
                    "springyield",
                    "width",
                    "material",
                    "margin",
                    "stiffness",
                    "damping",
                    "armature",
                    "rgba",
                    "user",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "general",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "actlimited",
                    "forcerange",
                    "actrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "actdim",
                    "input",
                    "velrange",
                    "ffrange",
                    "inheritrange",
                    "dyntype",
                    "gaintype",
                    "biastype",
                    "dynprm",
                    "gainprm",
                    "biasprm",
                    "actearly",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "motor",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "forcerange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "position",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "inheritrange",
                    "forcerange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "kp",
                    "kv",
                    "dampratio",
                    "timeconst",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "velocity",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "forcerange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "kv",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "intvelocity",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "actlimited",
                    "forcerange",
                    "actrange",
                    "inheritrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "kp",
                    "kv",
                    "dampratio",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "orientation",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "forcelimited",
                    "forcerange",
                    "kp",
                    "kv",
                    "dampratio",
                    "input",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "pid",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "posrange",
                    "velrange",
                    "ffrange",
                    "forcerange",
                    "inheritrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "kp",
                    "kv",
                    "dampratio",
                    "ki",
                    "imax",
                    "slewmax",
                    "input",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "damper",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "forcelimited",
                    "forcerange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "kv",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "cylinder",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "forcerange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "timeconst",
                    "area",
                    "diameter",
                    "bias",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "muscle",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "forcerange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "timeconst",
                    "range",
                    "force",
                    "scale",
                    "lmin",
                    "lmax",
                    "vmax",
                    "fpmax",
                    "fvmax",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "adhesion",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "forcelimited",
                    "forcerange",
                    "gain",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "dcmotor",
                Optional,
                &[
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "motorconst",
                    "resistance",
                    "nominal",
                    "saturation",
                    "inductance",
                    "cogging",
                    "controller",
                    "thermal",
                    "lugre",
                    "input",
                ],
                &[],
            ),
        ],
    );

    let extension = MjcfSchema::node(
        "extension",
        Many,
        &[],
        &[],
        vec![MjcfSchema::node(
            "plugin",
            Many,
            &["plugin"],
            &[],
            vec![MjcfSchema::node(
                "instance",
                Many,
                &["name"],
                &[],
                vec![MjcfSchema::leaf("config", Many, &["key", "value"], &[])],
            )],
        )],
    );

    let skin_node = || {
        MjcfSchema::node(
            "skin",
            Many,
            &[
                "name", "file", "material", "rgba", "inflate", "vertex", "texcoord", "face",
                "group",
            ],
            &[],
            vec![MjcfSchema::leaf(
                "bone",
                Many,
                &["body", "bindpos", "bindquat", "vertid", "vertweight"],
                &[],
            )],
        )
    };

    let asset = MjcfSchema::node(
        "asset",
        Many,
        &[],
        &[],
        vec![
            MjcfSchema::node(
                "mesh",
                Many,
                &[
                    "name",
                    "class",
                    "content_type",
                    "file",
                    "vertex",
                    "normal",
                    "texcoord",
                    "face",
                    "facetexcoord",
                    "refpos",
                    "refquat",
                    "scale",
                    "smoothnormal",
                    "maxhullvert",
                    "inertia",
                    "builtin",
                    "params",
                    "material",
                ],
                &[(Exclusive, "builtin|file"), (Exclusive, "builtin|vertex")],
                vec![plugin_config_node()],
            ),
            MjcfSchema::leaf(
                "hfield",
                Many,
                &[
                    "name",
                    "content_type",
                    "file",
                    "nrow",
                    "ncol",
                    "size",
                    "elevation",
                ],
                &[],
            ),
            skin_node(),
            MjcfSchema::leaf(
                "texture",
                Many,
                &[
                    "name",
                    "class",
                    "type",
                    "colorspace",
                    "content_type",
                    "file",
                    "gridsize",
                    "gridlayout",
                    "fileright",
                    "fileleft",
                    "fileup",
                    "filedown",
                    "filefront",
                    "fileback",
                    "builtin",
                    "rgb1",
                    "rgb2",
                    "mark",
                    "markrgb",
                    "random",
                    "width",
                    "height",
                    "hflip",
                    "vflip",
                    "nchannel",
                    "embed",
                ],
                &[],
            ),
            MjcfSchema::node(
                "material",
                Many,
                &[
                    "name",
                    "class",
                    "texture",
                    "texrepeat",
                    "texuniform",
                    "emission",
                    "specular",
                    "shininess",
                    "reflectance",
                    "metallic",
                    "roughness",
                    "rgba",
                ],
                &[],
                vec![MjcfSchema::leaf("layer", Many, &["texture", "role"], &[])],
            ),
            MjcfSchema::leaf("model", Many, &["name", "file", "content_type"], &[]),
        ],
    );

    let body = MjcfSchema::node(
        "body",
        Recursive,
        &[
            "name",
            "childclass",
            "pos",
            "quat",
            "axisangle",
            "xyaxes",
            "zaxis",
            "euler",
            "mocap",
            "gravcomp",
            "sleep",
            "simple",
            "fuse",
            "user",
        ],
        &[],
        vec![
            MjcfSchema::leaf(
                "inertial",
                Optional,
                &[
                    "pos",
                    "quat",
                    "mass",
                    "diaginertia",
                    "axisangle",
                    "xyaxes",
                    "zaxis",
                    "euler",
                    "fullinertia",
                ],
                &[(Exclusive, "fullinertia|quat|axisangle|xyaxes|zaxis|euler")],
            ),
            MjcfSchema::leaf(
                "joint",
                Many,
                &[
                    "name",
                    "class",
                    "type",
                    "group",
                    "pos",
                    "axis",
                    "springdamper",
                    "limited",
                    "actuatorfrclimited",
                    "solreflimit",
                    "solimplimit",
                    "solreffriction",
                    "solimpfriction",
                    "stiffness",
                    "range",
                    "actuatorfrcrange",
                    "actuatorgravcomp",
                    "margin",
                    "ref",
                    "springref",
                    "springyield",
                    "armature",
                    "damping",
                    "frictionloss",
                    "user",
                ],
                &[],
            ),
            MjcfSchema::leaf("freejoint", Many, &["name", "group", "align"], &[]),
            MjcfSchema::node(
                "geom",
                Many,
                &[
                    "name",
                    "class",
                    "type",
                    "contype",
                    "conaffinity",
                    "condim",
                    "group",
                    "priority",
                    "size",
                    "material",
                    "friction",
                    "mass",
                    "density",
                    "shellinertia",
                    "solmix",
                    "solref",
                    "solimp",
                    "margin",
                    "gap",
                    "surfacevel",
                    "adhesion",
                    "fromto",
                    "pos",
                    "quat",
                    "axisangle",
                    "xyaxes",
                    "zaxis",
                    "euler",
                    "hfield",
                    "mesh",
                    "fitscale",
                    "rgba",
                    "castshadow",
                    "fluidshape",
                    "fluidcoef",
                    "user",
                ],
                &[],
                vec![plugin_config_node()],
            ),
            MjcfSchema::leaf(
                "attach",
                Many,
                &["model", "body", "frame", "prefix"],
                &[(Exclusive, "body|frame")],
            ),
            MjcfSchema::leaf(
                "site",
                Many,
                &[
                    "name",
                    "class",
                    "type",
                    "group",
                    "pos",
                    "quat",
                    "axisangle",
                    "xyaxes",
                    "zaxis",
                    "euler",
                    "material",
                    "mesh",
                    "size",
                    "fromto",
                    "rgba",
                    "user",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "camera",
                Many,
                &[
                    "name",
                    "class",
                    "projection",
                    "fovy",
                    "ipd",
                    "resolution",
                    "output",
                    "pos",
                    "quat",
                    "axisangle",
                    "xyaxes",
                    "zaxis",
                    "euler",
                    "mode",
                    "target",
                    "focal",
                    "focalpixel",
                    "principal",
                    "principalpixel",
                    "sensorsize",
                    "distortion",
                    "user",
                ],
                &[(Exclusive, "fovy|sensorsize")],
            ),
            MjcfSchema::leaf(
                "light",
                Many,
                &[
                    "name",
                    "class",
                    "directional",
                    "type",
                    "castshadow",
                    "active",
                    "pos",
                    "dir",
                    "bulbradius",
                    "intensity",
                    "range",
                    "attenuation",
                    "cutoff",
                    "softness",
                    "exponent",
                    "ambient",
                    "diffuse",
                    "specular",
                    "mode",
                    "target",
                    "texture",
                ],
                &[(Exclusive, "directional|type")],
            ),
            plugin_config_node(),
            MjcfSchema::node(
                "flexcomp",
                Many,
                &[
                    "name",
                    "type",
                    "group",
                    "dim",
                    "dof",
                    "count",
                    "cellcount",
                    "spacing",
                    "radius",
                    "rigid",
                    "mass",
                    "inertiabox",
                    "scale",
                    "file",
                    "mesh",
                    "point",
                    "element",
                    "texcoord",
                    "material",
                    "rgba",
                    "flatskin",
                    "pos",
                    "quat",
                    "axisangle",
                    "xyaxes",
                    "zaxis",
                    "euler",
                    "origin",
                ],
                &[],
                vec![
                    MjcfSchema::leaf(
                        "edge",
                        Optional,
                        &["equality", "solref", "solimp", "stiffness", "damping"],
                        &[],
                    ),
                    MjcfSchema::leaf(
                        "elasticity",
                        Optional,
                        &[
                            "young",
                            "poisson",
                            "shear",
                            "damping",
                            "thickness",
                            "yield",
                            "elastic2d",
                            "section",
                            "sectionsize",
                        ],
                        &[],
                    ),
                    MjcfSchema::leaf(
                        "contact",
                        Optional,
                        &[
                            "contype",
                            "conaffinity",
                            "condim",
                            "priority",
                            "friction",
                            "solmix",
                            "solref",
                            "solimp",
                            "margin",
                            "gap",
                            "selfcollide",
                            "activelayers",
                            "passive",
                            "adhesion",
                            "adhesionside",
                        ],
                        &[],
                    ),
                    MjcfSchema::leaf("pin", Many, &["id", "range", "grid", "gridrange"], &[]),
                    plugin_config_node(),
                ],
            ),
        ],
    );

    let deformable = MjcfSchema::node(
        "deformable",
        Many,
        &[],
        &[],
        vec![
            MjcfSchema::node(
                "flex",
                Many,
                &[
                    "name",
                    "group",
                    "dim",
                    "radius",
                    "material",
                    "rgba",
                    "flatskin",
                    "body",
                    "vertex",
                    "element",
                    "texcoord",
                    "elemtexcoord",
                    "node",
                    "nodecoord",
                    "cellcount",
                    "dof",
                ],
                &[],
                vec![
                    MjcfSchema::leaf(
                        "contact",
                        Optional,
                        &[
                            "contype",
                            "conaffinity",
                            "condim",
                            "priority",
                            "friction",
                            "solmix",
                            "solref",
                            "solimp",
                            "margin",
                            "gap",
                            "selfcollide",
                            "activelayers",
                            "passive",
                            "adhesion",
                            "adhesionside",
                        ],
                        &[],
                    ),
                    MjcfSchema::leaf("edge", Optional, &["stiffness", "damping"], &[]),
                    MjcfSchema::leaf(
                        "elasticity",
                        Optional,
                        &[
                            "young",
                            "poisson",
                            "shear",
                            "damping",
                            "thickness",
                            "yield",
                            "elastic2d",
                            "section",
                            "sectionsize",
                        ],
                        &[],
                    ),
                ],
            ),
            skin_node(),
        ],
    );

    let contact = MjcfSchema::node(
        "contact",
        Many,
        &[],
        &[],
        vec![
            MjcfSchema::leaf(
                "pair",
                Many,
                &[
                    "name",
                    "class",
                    "geom1",
                    "geom2",
                    "condim",
                    "friction",
                    "solref",
                    "solreffriction",
                    "solimp",
                    "gap",
                    "margin",
                    "adhesion",
                ],
                &[],
            ),
            MjcfSchema::leaf("exclude", Many, &["name", "body1", "body2"], &[]),
        ],
    );

    let tendon = MjcfSchema::node(
        "tendon",
        Many,
        &[],
        &[],
        vec![
            MjcfSchema::node(
                "spatial",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "limited",
                    "actuatorfrclimited",
                    "range",
                    "actuatorfrcrange",
                    "solreflimit",
                    "solimplimit",
                    "solreffriction",
                    "solimpfriction",
                    "frictionloss",
                    "springlength",
                    "springyield",
                    "width",
                    "material",
                    "margin",
                    "stiffness",
                    "damping",
                    "armature",
                    "rgba",
                    "user",
                ],
                &[],
                vec![
                    MjcfSchema::leaf("site", Many, &["site"], &[]),
                    MjcfSchema::leaf("geom", Many, &["geom", "sidesite", "turns"], &[]),
                    MjcfSchema::leaf("pulley", Many, &["divisor"], &[]),
                ],
            ),
            MjcfSchema::node(
                "fixed",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "limited",
                    "actuatorfrclimited",
                    "range",
                    "actuatorfrcrange",
                    "solreflimit",
                    "solimplimit",
                    "solreffriction",
                    "solimpfriction",
                    "frictionloss",
                    "springlength",
                    "springyield",
                    "margin",
                    "stiffness",
                    "damping",
                    "armature",
                    "user",
                ],
                &[],
                vec![MjcfSchema::leaf("joint", Many, &["joint", "coef"], &[])],
            ),
        ],
    );

    #[allow(unused_mut)]
    let mut eq_children = vec![
        MjcfSchema::leaf(
            "connect",
            Many,
            &[
                "name", "class", "active", "solref", "solimp", "body1", "body2", "anchor", "site1",
                "site2",
            ],
            &[
                (Exclusive, "site1 site2|body1 body2 anchor"),
                (OneOf, "site1 site2|body1 anchor"),
                (Together, "site1|site2"),
            ],
        ),
        MjcfSchema::leaf(
            "weld",
            Many,
            &[
                "name",
                "class",
                "active",
                "solref",
                "solimp",
                "body1",
                "body2",
                "relpose",
                "anchor",
                "site1",
                "site2",
                "torquescale",
            ],
            &[
                (Exclusive, "site1 site2|body1 body2 anchor relpose"),
                (OneOf, "site1 site2|body1"),
                (Together, "site1|site2"),
            ],
        ),
        MjcfSchema::leaf(
            "joint",
            Many,
            &[
                "name", "class", "active", "solref", "solimp", "joint1", "joint2", "polycoef",
            ],
            &[],
        ),
        MjcfSchema::leaf(
            "tendon",
            Many,
            &[
                "name", "class", "active", "solref", "solimp", "tendon1", "tendon2", "polycoef",
            ],
            &[],
        ),
        MjcfSchema::leaf(
            "flex",
            Many,
            &["name", "class", "active", "solref", "solimp", "flex"],
            &[],
        ),
        MjcfSchema::leaf(
            "flexstrain",
            Many,
            &[
                "name", "class", "active", "solref", "solimp", "flex", "cell",
            ],
            &[],
        ),
    ];
    #[cfg(feature = "extensions")]
    eq_children.push(MjcfSchema::leaf(
        "distance",
        Many,
        &[
            "name", "class", "active", "solref", "solimp", "geom1", "geom2", "distance",
        ],
        &[],
    ));
    let equality = MjcfSchema::node("equality", Many, &[], &[], eq_children);

    let actuator = MjcfSchema::node(
        "actuator",
        Many,
        &[],
        &[],
        vec![
            MjcfSchema::leaf(
                "general",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "actlimited",
                    "forcerange",
                    "actrange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                    "body",
                    "actdim",
                    "input",
                    "velrange",
                    "ffrange",
                    "inheritrange",
                    "dyntype",
                    "gaintype",
                    "biastype",
                    "dynprm",
                    "gainprm",
                    "biasprm",
                    "actearly",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "motor",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "forcerange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "position",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "inheritrange",
                    "forcerange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                    "kp",
                    "kv",
                    "dampratio",
                    "timeconst",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "velocity",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "forcerange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                    "kv",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "intvelocity",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "actlimited",
                    "forcerange",
                    "actrange",
                    "inheritrange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                    "kp",
                    "kv",
                    "dampratio",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "orientation",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "forcelimited",
                    "forcerange",
                    "joint",
                    "site",
                    "refsite",
                    "kp",
                    "kv",
                    "dampratio",
                    "input",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "pid",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "posrange",
                    "velrange",
                    "ffrange",
                    "forcerange",
                    "inheritrange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                    "kp",
                    "kv",
                    "dampratio",
                    "ki",
                    "imax",
                    "slewmax",
                    "input",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "damper",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "forcelimited",
                    "forcerange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                    "kv",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "cylinder",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "forcerange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                    "timeconst",
                    "area",
                    "diameter",
                    "bias",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "muscle",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "forcelimited",
                    "forcerange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "timeconst",
                    "tausmooth",
                    "range",
                    "force",
                    "scale",
                    "lmin",
                    "lmax",
                    "vmax",
                    "fpmax",
                    "fvmax",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "adhesion",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "forcelimited",
                    "forcerange",
                    "body",
                    "gain",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "dcmotor",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "ctrllimited",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "tendon",
                    "slidersite",
                    "cranksite",
                    "site",
                    "refsite",
                    "motorconst",
                    "resistance",
                    "nominal",
                    "saturation",
                    "inductance",
                    "cogging",
                    "controller",
                    "thermal",
                    "lugre",
                    "input",
                ],
                &[],
            ),
            MjcfSchema::node(
                "plugin",
                Many,
                &[
                    "name",
                    "class",
                    "group",
                    "nsample",
                    "interp",
                    "delay",
                    "ctrlrange",
                    "user",
                    "plugin",
                    "instance",
                    "ctrllimited",
                    "forcelimited",
                    "actlimited",
                    "forcerange",
                    "actrange",
                    "lengthrange",
                    "gear",
                    "damping",
                    "armature",
                    "cranklength",
                    "joint",
                    "jointinparent",
                    "site",
                    "actdim",
                    "dyntype",
                    "dynprm",
                    "tendon",
                    "cranksite",
                    "slidersite",
                    "actearly",
                ],
                &[],
                vec![MjcfSchema::leaf("config", Many, &["key", "value"], &[])],
            ),
        ],
    );

    let s_base = &[
        "name", "nsample", "interp", "delay", "interval", "cutoff", "noise", "user",
    ];
    let with_base = |extra: &[&'static str]| -> Vec<&'static str> {
        let mut v = s_base.to_vec();
        v.extend_from_slice(extra);
        v
    };
    let sensor = MjcfSchema::node(
        "sensor",
        Many,
        &[],
        &[],
        vec![
            MjcfSchema::leaf("touch", Many, &with_base(&["site"]), &[]),
            MjcfSchema::leaf("accelerometer", Many, &with_base(&["site"]), &[]),
            MjcfSchema::leaf("velocimeter", Many, &with_base(&["site"]), &[]),
            MjcfSchema::leaf("gyro", Many, &with_base(&["site"]), &[]),
            MjcfSchema::leaf("force", Many, &with_base(&["site"]), &[]),
            MjcfSchema::leaf("torque", Many, &with_base(&["site"]), &[]),
            MjcfSchema::leaf("magnetometer", Many, &with_base(&["site"]), &[]),
            MjcfSchema::leaf("camprojection", Many, &with_base(&["site", "camera"]), &[]),
            MjcfSchema::leaf(
                "rangefinder",
                Many,
                &with_base(&["site", "camera", "data"]),
                &[(Exclusive, "site|camera"), (OneOf, "site|camera")],
            ),
            MjcfSchema::leaf("jointpos", Many, &with_base(&["joint"]), &[]),
            MjcfSchema::leaf("jointvel", Many, &with_base(&["joint"]), &[]),
            MjcfSchema::leaf("tendonpos", Many, &with_base(&["tendon"]), &[]),
            MjcfSchema::leaf("tendonvel", Many, &with_base(&["tendon"]), &[]),
            MjcfSchema::leaf("actuatorpos", Many, &with_base(&["actuator"]), &[]),
            MjcfSchema::leaf("actuatorvel", Many, &with_base(&["actuator"]), &[]),
            MjcfSchema::leaf("actuatorfrc", Many, &with_base(&["actuator"]), &[]),
            MjcfSchema::leaf("jointactuatorfrc", Many, &with_base(&["joint"]), &[]),
            MjcfSchema::leaf("tendonactuatorfrc", Many, &with_base(&["tendon"]), &[]),
            MjcfSchema::leaf("ballquat", Many, &with_base(&["joint"]), &[]),
            MjcfSchema::leaf("ballangvel", Many, &with_base(&["joint"]), &[]),
            MjcfSchema::leaf("jointlimitpos", Many, &with_base(&["joint"]), &[]),
            MjcfSchema::leaf("jointlimitvel", Many, &with_base(&["joint"]), &[]),
            MjcfSchema::leaf("jointlimitfrc", Many, &with_base(&["joint"]), &[]),
            MjcfSchema::leaf("tendonlimitpos", Many, &with_base(&["tendon"]), &[]),
            MjcfSchema::leaf("tendonlimitvel", Many, &with_base(&["tendon"]), &[]),
            MjcfSchema::leaf("tendonlimitfrc", Many, &with_base(&["tendon"]), &[]),
            MjcfSchema::leaf(
                "framepos",
                Many,
                &with_base(&["objtype", "objname", "reftype", "refname"]),
                &[(Together, "reftype|refname")],
            ),
            MjcfSchema::leaf(
                "framequat",
                Many,
                &with_base(&["objtype", "objname", "reftype", "refname"]),
                &[(Together, "reftype|refname")],
            ),
            MjcfSchema::leaf(
                "framexaxis",
                Many,
                &with_base(&["objtype", "objname", "reftype", "refname"]),
                &[(Together, "reftype|refname")],
            ),
            MjcfSchema::leaf(
                "frameyaxis",
                Many,
                &with_base(&["objtype", "objname", "reftype", "refname"]),
                &[(Together, "reftype|refname")],
            ),
            MjcfSchema::leaf(
                "framezaxis",
                Many,
                &with_base(&["objtype", "objname", "reftype", "refname"]),
                &[(Together, "reftype|refname")],
            ),
            MjcfSchema::leaf(
                "framelinvel",
                Many,
                &with_base(&["objtype", "objname", "reftype", "refname"]),
                &[(Together, "reftype|refname")],
            ),
            MjcfSchema::leaf(
                "frameangvel",
                Many,
                &with_base(&["objtype", "objname", "reftype", "refname"]),
                &[(Together, "reftype|refname")],
            ),
            MjcfSchema::leaf(
                "framelinacc",
                Many,
                &with_base(&["objtype", "objname"]),
                &[],
            ),
            MjcfSchema::leaf(
                "frameangacc",
                Many,
                &with_base(&["objtype", "objname"]),
                &[],
            ),
            MjcfSchema::leaf("subtreecom", Many, &with_base(&["body"]), &[]),
            MjcfSchema::leaf("subtreelinvel", Many, &with_base(&["body"]), &[]),
            MjcfSchema::leaf("subtreeangmom", Many, &with_base(&["body"]), &[]),
            MjcfSchema::leaf(
                "insidesite",
                Many,
                &with_base(&["site", "objtype", "objname", "enclosed"]),
                &[],
            ),
            MjcfSchema::leaf(
                "distance",
                Many,
                &with_base(&["geom1", "geom2", "body1", "body2", "site1", "site2"]),
                &[
                    (Exclusive, "geom1|body1|site1"),
                    (OneOf, "geom1|body1|site1"),
                    (Exclusive, "geom2|body2|site2"),
                    (OneOf, "geom2|body2|site2"),
                ],
            ),
            MjcfSchema::leaf(
                "normal",
                Many,
                &with_base(&["geom1", "geom2", "body1", "body2", "site1", "site2"]),
                &[
                    (Exclusive, "geom1|body1|site1"),
                    (OneOf, "geom1|body1|site1"),
                    (Exclusive, "geom2|body2|site2"),
                    (OneOf, "geom2|body2|site2"),
                ],
            ),
            MjcfSchema::leaf(
                "fromto",
                Many,
                &with_base(&["geom1", "geom2", "body1", "body2", "site1", "site2"]),
                &[
                    (Exclusive, "geom1|body1|site1"),
                    (OneOf, "geom1|body1|site1"),
                    (Exclusive, "geom2|body2|site2"),
                    (OneOf, "geom2|body2|site2"),
                ],
            ),
            MjcfSchema::leaf(
                "contact",
                Many,
                &with_base(&[
                    "geom1", "geom2", "body1", "body2", "subtree1", "subtree2", "site", "num",
                    "data", "reduce",
                ]),
                &[
                    (Exclusive, "geom1|body1|subtree1|site"),
                    (Exclusive, "geom2|body2|subtree2"),
                ],
            ),
            MjcfSchema::leaf("e_potential", Many, s_base, &[]),
            MjcfSchema::leaf("e_kinetic", Many, s_base, &[]),
            MjcfSchema::leaf("clock", Many, s_base, &[]),
            MjcfSchema::leaf(
                "tactile",
                Many,
                &[
                    "name", "geom", "mesh", "nsample", "interp", "delay", "interval", "cutoff",
                    "user",
                ],
                &[],
            ),
            MjcfSchema::leaf(
                "user",
                Many,
                &[
                    "name",
                    "objtype",
                    "objname",
                    "datatype",
                    "needstage",
                    "dim",
                    "cutoff",
                    "noise",
                    "user",
                ],
                &[(Together, "objtype|objname")],
            ),
            MjcfSchema::node(
                "plugin",
                Many,
                &[
                    "name", "plugin", "instance", "cutoff", "objtype", "objname", "reftype",
                    "refname", "user",
                ],
                &[],
                vec![MjcfSchema::leaf("config", Many, &["key", "value"], &[])],
            ),
        ],
    );

    let custom = MjcfSchema::node(
        "custom",
        Many,
        &[],
        &[],
        vec![
            MjcfSchema::leaf("numeric", Many, &["name", "size", "data"], &[]),
            MjcfSchema::leaf("text", Many, &["name", "data"], &[]),
            MjcfSchema::node(
                "tuple",
                Many,
                &["name"],
                &[],
                vec![MjcfSchema::leaf(
                    "element",
                    Many,
                    &["objtype", "objname", "prm"],
                    &[],
                )],
            ),
        ],
    );

    let keyframe = MjcfSchema::node(
        "keyframe",
        Many,
        &[],
        &[],
        vec![MjcfSchema::leaf(
            "key",
            Many,
            &[
                "name", "time", "qpos", "qvel", "act", "mpos", "mquat", "ctrl", "plastic",
            ],
            &[],
        )],
    );

    MjcfSchema::node(
        "mujoco",
        Required,
        &["model"],
        &[],
        vec![
            compiler, option, size, statistic, visual, default, extension, asset, body, deformable,
            contact, tendon, equality, actuator, sensor, custom, keyframe,
        ],
    )
}

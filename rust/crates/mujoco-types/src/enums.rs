// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! MuJoCo 4.1.1 enumeration types (`include/mujoco/mjtype.h`) with checked `i32` conversions.

use core::fmt;

/// Number of regular physics geom types (`mjNGEOMTYPES`).
pub const MJ_NGEOMTYPES: usize = 9;

/// Number of material texture roles (`mjNTEXROLE`).
pub const MJ_NTEXROLE: usize = 10;

/// Number of `mjModel` object categories (`mjNOBJECT`).
pub const MJ_NOBJECT: usize = 26;

/// Number of contact sensor data fields (`mjNCONDATA`).
pub const MJ_NCONDATA: usize = 9;

/// Number of rangefinder ray data fields (`mjNRAYDATA`).
pub const MJ_NRAYDATA: usize = 6;

/// Number of camera output bit channels (`mjNCAMOUT`).
pub const MJ_NCAMOUT: usize = 5;

/// Number of runtime warning categories (`mjNWARNING`).
pub const MJ_NWARNING: usize = 7;

/// Number of internal profiling timers (`mjNTIMER`).
pub const MJ_NTIMER: usize = 15;

/// Number of filterable log topics (`mjNTOPIC`).
pub const MJ_NTOPIC: usize = 3;

/// Error returned when converting an out-of-range integer discriminant into a MuJoCo enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidEnumDiscriminant {
    /// Target Rust enum name.
    pub enum_name: &'static str,
    /// Raw integer value that did not match any known discriminant.
    pub value: i32,
}

impl fmt::Display for InvalidEnumDiscriminant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid `{}` discriminant: {}",
            self.enum_name, self.value
        )
    }
}

impl std::error::Error for InvalidEnumDiscriminant {}

macro_rules! mj_enum {
    (
        $(#[$meta:meta])*
        pub enum $Name:ident {
            $(
                $(#[$vmeta:meta])*
                $Variant:ident = $val:expr
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(i32)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub enum $Name {
            $(
                $(#[$vmeta])*
                $Variant = $val,
            )+
        }

        impl From<$Name> for i32 {
            #[inline]
            fn from(value: $Name) -> Self {
                value as Self
            }
        }

        impl TryFrom<i32> for $Name {
            type Error = InvalidEnumDiscriminant;

            #[inline]
            fn try_from(value: i32) -> Result<Self, InvalidEnumDiscriminant> {
                match value {
                    $( $val => Ok(Self::$Variant), )+
                    _ => Err(InvalidEnumDiscriminant {
                        enum_name: stringify!($Name),
                        value,
                    }),
                }
            }
        }
    };
}

mj_enum! {
    /// Joint degree-of-freedom type (`mjtJoint`).
    pub enum JointType {
        /// Global 3D translation + unit quaternion (`nq = 7`, `nv = 6`).
        Free = 0,
        /// Relative 3D unit quaternion (`nq = 4`, `nv = 3`).
        Ball = 1,
        /// Translation along body-fixed axis (`nq = 1`, `nv = 1`).
        Slide = 2,
        /// Rotation in radians around body-fixed axis (`nq = 1`, `nv = 1`).
        Hinge = 3,
    }
}

impl JointType {
    /// Number of generalized position coordinates (`nq`) contributed by this joint.
    #[inline]
    #[must_use]
    pub const fn nq(self) -> usize {
        match self {
            Self::Free => 7,
            Self::Ball => 4,
            Self::Slide | Self::Hinge => 1,
        }
    }

    /// Number of generalized velocity degrees of freedom (`nv`) contributed by this joint.
    #[inline]
    #[must_use]
    pub const fn nv(self) -> usize {
        match self {
            Self::Free => 6,
            Self::Ball => 3,
            Self::Slide | Self::Hinge => 1,
        }
    }
}

mj_enum! {
    /// Geometric shape type (`mjtGeom`).
    pub enum GeomType {
        /// Infinite half-space plane (`mjGEOM_PLANE`).
        Plane = 0,
        /// Elevation height field (`mjGEOM_HFIELD`).
        Hfield = 1,
        /// Sphere (`mjGEOM_SPHERE`).
        Sphere = 2,
        /// Capsule (`mjGEOM_CAPSULE`).
        Capsule = 3,
        /// Ellipsoid (`mjGEOM_ELLIPSOID`).
        Ellipsoid = 4,
        /// Cylinder (`mjGEOM_CYLINDER`).
        Cylinder = 5,
        /// Box (`mjGEOM_BOX`).
        Box = 6,
        /// Triangle/convex mesh (`mjGEOM_MESH`).
        Mesh = 7,
        /// Signed distance field (`mjGEOM_SDF`).
        Sdf = 8,
        /// Rendering-only arrow (`mjGEOM_ARROW`).
        Arrow = 100,
        /// Rendering-only single-headed arrow without wedges (`mjGEOM_ARROW1`).
        Arrow1 = 101,
        /// Rendering-only double-headed arrow (`mjGEOM_ARROW2`).
        Arrow2 = 102,
        /// Rendering-only line segment (`mjGEOM_LINE`).
        Line = 103,
        /// Rendering-only wireframe box (`mjGEOM_LINEBOX`).
        LineBox = 104,
        /// Rendering-only flex element (`mjGEOM_FLEX`).
        Flex = 105,
        /// Rendering-only skin (`mjGEOM_SKIN`).
        Skin = 106,
        /// Rendering-only text label (`mjGEOM_LABEL`).
        Label = 107,
        /// Rendering-only triangle (`mjGEOM_TRIANGLE`).
        Triangle = 108,
        /// Rendering-only disc or annulus (`mjGEOM_DISC`).
        Disc = 109,
        /// Unspecified geom type (`mjGEOM_NONE`).
        None = 1001,
    }
}

impl GeomType {
    /// True when the geom is one of the compact convex shapes (`Sphere` through `Mesh`).
    #[inline]
    #[must_use]
    pub const fn is_compact_convex(self) -> bool {
        let code = self as i32;
        code >= (Self::Sphere as i32) && code <= (Self::Mesh as i32)
    }
}

mj_enum! {
    /// Camera projection model (`mjtProjection`).
    pub enum ProjectionType {
        /// Pinhole perspective projection (`mjPROJ_PERSPECTIVE`).
        Perspective = 0,
        /// Orthographic projection (`mjPROJ_ORTHOGRAPHIC`).
        Orthographic = 1,
        /// Kannala-Brandt fisheye projection (`mjPROJ_FISHEYE`).
        Fisheye = 2,
    }
}

mj_enum! {
    /// Tracking mode for cameras and lights (`mjtCamLight`).
    pub enum CamLightMode {
        /// Position and orientation fixed in body (`mjCAMLIGHT_FIXED`).
        Fixed = 0,
        /// Position tracks body, orientation fixed in world (`mjCAMLIGHT_TRACK`).
        Track = 1,
        /// Position tracks subtree CoM, orientation fixed in world (`mjCAMLIGHT_TRACKCOM`).
        TrackCom = 2,
        /// Position fixed in body, orientation tracks target body (`mjCAMLIGHT_TARGETBODY`).
        TargetBody = 3,
        /// Position fixed in body, orientation tracks target subtree CoM (`mjCAMLIGHT_TARGETBODYCOM`).
        TargetBodyCom = 4,
    }
}

mj_enum! {
    /// Light source model (`mjtLightType`).
    pub enum LightType {
        /// Spotlight (`mjLIGHT_SPOT`).
        Spot = 0,
        /// Directional light (`mjLIGHT_DIRECTIONAL`).
        Directional = 1,
        /// Omnidirectional point light (`mjLIGHT_POINT`).
        Point = 2,
        /// Image-based environment light (`mjLIGHT_IMAGE`).
        Image = 3,
    }
}

mj_enum! {
    /// Texture geometry type (`mjtTexture`).
    pub enum TextureType {
        /// 2D texture map (`mjTEXTURE_2D`).
        Tex2d = 0,
        /// Cube map texture (`mjTEXTURE_CUBE`).
        Cube = 1,
        /// Skybox cube map (`mjTEXTURE_SKYBOX`).
        Skybox = 2,
    }
}

mj_enum! {
    /// Texture map PBR/material role (`mjtTextureRole`).
    pub enum TextureRole {
        /// Unspecified user role (`mjTEXROLE_USER`).
        User = 0,
        /// Base color / albedo (`mjTEXROLE_RGB`).
        Rgb = 1,
        /// Ambient occlusion (`mjTEXROLE_OCCLUSION`).
        Occlusion = 2,
        /// Surface roughness (`mjTEXROLE_ROUGHNESS`).
        Roughness = 3,
        /// Metallic factor (`mjTEXROLE_METALLIC`).
        Metallic = 4,
        /// Tangent-space normal map (`mjTEXROLE_NORMAL`).
        Normal = 5,
        /// Opacity map (`mjTEXROLE_OPACITY`).
        Opacity = 6,
        /// Emissive map (`mjTEXROLE_EMISSIVE`).
        Emissive = 7,
        /// Base color + opacity (`mjTEXROLE_RGBA`).
        Rgba = 8,
        /// Packed occlusion, roughness, metallic (`mjTEXROLE_ORM`).
        Orm = 9,
    }
}

mj_enum! {
    /// Color-space encoding for textures (`mjtColorSpace`).
    pub enum ColorSpace {
        /// Auto-detect color space, defaulting to linear (`mjCOLORSPACE_AUTO`).
        Auto = 0,
        /// Linear color space (`mjCOLORSPACE_LINEAR`).
        Linear = 1,
        /// Standard sRGB transfer curve (`mjCOLORSPACE_SRGB`).
        Srgb = 2,
    }
}

mj_enum! {
    /// Time-stepping integrator (`mjtIntegrator`).
    pub enum Integrator {
        /// Semi-implicit Euler (`mjINT_EULER`).
        Euler = 0,
        /// 4th-order Runge-Kutta (`mjINT_RK4`).
        Rk4 = 1,
        /// Implicit in velocity (`mjINT_IMPLICIT`).
        Implicit = 2,
        /// Implicit in velocity without RNE Coriolis derivative (`mjINT_IMPLICITFAST`).
        ImplicitFast = 3,
        /// Discrete step map in the effective metric `M + K` (`mjINT_DISCRETE`).
        Discrete = 4,
    }
}

mj_enum! {
    /// Contact friction cone model (`mjtCone`).
    pub enum ConeType {
        /// Polyhedral pyramidal cone (`mjCONE_PYRAMIDAL`).
        Pyramidal = 0,
        /// Second-order elliptic cone (`mjCONE_ELLIPTIC`).
        Elliptic = 1,
    }
}

mj_enum! {
    /// Constraint Jacobian storage policy (`mjtJacobian`).
    pub enum JacobianType {
        /// Dense matrix storage (`mjJAC_DENSE`).
        Dense = 0,
        /// Compressed sparse row storage (`mjJAC_SPARSE`).
        Sparse = 1,
        /// Automatic (`Dense` for `nv < 60`, `Sparse` for `nv >= 60`, `mjJAC_AUTO`).
        Auto = 2,
    }
}

mj_enum! {
    /// Constraint solver algorithm (`mjtSolver`).
    pub enum SolverType {
        /// Dual Projected Gauss-Seidel (`mjSOL_PGS`).
        Pgs = 0,
        /// Primal nonlinear Conjugate Gradient (`mjSOL_CG`).
        Cg = 1,
        /// Primal Newton with exact Cholesky factorization (`mjSOL_NEWTON`).
        Newton = 2,
    }
}

mj_enum! {
    /// Equality constraint type (`mjtEq`).
    pub enum EqualityType {
        /// Connect two bodies/sites at a point (`mjEQ_CONNECT`).
        Connect = 0,
        /// Weld relative pose of two bodies/sites (`mjEQ_WELD`).
        Weld = 1,
        /// Polynomial coupling of two scalar joints (`mjEQ_JOINT`).
        Joint = 2,
        /// Polynomial coupling of two tendons (`mjEQ_TENDON`).
        Tendon = 3,
        /// Constrain flex edge lengths (`mjEQ_FLEX`).
        Flex = 4,
        /// Unsupported legacy flex vertex constraint (`mjEQ_FLEXVERT`).
        FlexVert = 5,
        /// B-bar strain constraint on interpolated flex (`mjEQ_FLEXSTRAIN`).
        FlexStrain = 6,
        /// Distance equality slot (`mjEQ_DISTANCE`; unsupported in strict 4.1 mode).
        Distance = 7,
    }
}

mj_enum! {
    /// Tendon routing type (`mjtTendon`).
    pub enum TendonType {
        /// Fixed linear combination of scalar joints (`mjTENDON_FIXED`).
        Fixed = 0,
        /// Spatial path routed through sites and wrapping geoms (`mjTENDON_SPATIAL`).
        Spatial = 1,
    }
}

mj_enum! {
    /// Tendon path wrap element type (`mjtWrap`).
    pub enum WrapType {
        /// Null wrap slot (`mjWRAP_NONE`).
        None = 0,
        /// Fixed joint moment arm (`mjWRAP_JOINT`).
        Joint = 1,
        /// Pulley divisor (`mjWRAP_PULLEY`).
        Pulley = 2,
        /// Via-point site (`mjWRAP_SITE`).
        Site = 3,
        /// Sphere obstacle wrap (`mjWRAP_SPHERE`).
        Sphere = 4,
        /// Infinite cylinder obstacle wrap (`mjWRAP_CYLINDER`).
        Cylinder = 5,
        /// Multi-turn spool drum on a hinge body (`mjWRAP_SPOOL`).
        Spool = 6,
    }
}

mj_enum! {
    /// Actuator transmission target (`mjtTrn`).
    pub enum TrnType {
        /// Force/torque on joint (`mjTRN_JOINT`).
        Joint = 0,
        /// Force/torque on joint expressed in parent frame (`mjTRN_JOINTINPARENT`).
        JointInParent = 1,
        /// Force via slider-crank linkage (`mjTRN_SLIDERCRANK`).
        SliderCrank = 2,
        /// Tension force on tendon (`mjTRN_TENDON`).
        Tendon = 3,
        /// Cartesian wrench on site (`mjTRN_SITE`).
        Site = 4,
        /// Contact adhesion force on body geoms (`mjTRN_BODY`).
        Body = 5,
        /// 3-output torque on `SO(3)` relative orientation (`mjTRN_SO3`).
        So3 = 6,
        /// Undefined transmission placeholder (`mjTRN_UNDEFINED`).
        Undefined = 1000,
    }
}

mj_enum! {
    /// Actuator internal activation dynamics (`mjtDyn`).
    pub enum DynType {
        /// Stateless (`mjDYN_NONE`).
        None = 0,
        /// Pure integrator `da/dt = u` (`mjDYN_INTEGRATOR`).
        Integrator = 1,
        /// Linear first-order filter (`mjDYN_FILTER`).
        Filter = 2,
        /// Exact exponential first-order filter (`mjDYN_FILTEREXACT`).
        FilterExact = 3,
        /// Asymmetric muscle activation/deactivation filter (`mjDYN_MUSCLE`).
        Muscle = 4,
        /// Multi-state DC motor electrical/thermal/LuGre dynamics (`mjDYN_DCMOTOR`).
        DcMotor = 5,
        /// PID slew + integral states (`mjDYN_PID`).
        Pid = 6,
        /// User callback or plugin dynamics (`mjDYN_USER`).
        User = 7,
    }
}

mj_enum! {
    /// Actuator force gain model (`mjtGain`).
    pub enum GainType {
        /// Constant scalar gain (`mjGAIN_FIXED`).
        Fixed = 0,
        /// Affine `c0 + c1*length + c2*velocity` (`mjGAIN_AFFINE`).
        Affine = 1,
        /// Hill-type muscle force-length-velocity gain (`mjGAIN_MUSCLE`).
        Muscle = 2,
        /// DC motor torque constant gain (`mjGAIN_DCMOTOR`).
        DcMotor = 3,
        /// Geodesic `SO(3)` orientation servo gain (`mjGAIN_SO3`).
        So3 = 4,
        /// PID setpoint controller gain (`mjGAIN_PID`).
        Pid = 5,
        /// User callback or plugin gain (`mjGAIN_USER`).
        User = 6,
    }
}

mj_enum! {
    /// Actuator force bias model (`mjtBias`).
    pub enum BiasType {
        /// Zero bias (`mjBIAS_NONE`).
        None = 0,
        /// Affine `b0 + b1*length + b2*velocity` (`mjBIAS_AFFINE`).
        Affine = 1,
        /// Hill-type muscle passive force (`mjBIAS_MUSCLE`).
        Muscle = 2,
        /// DC motor back-EMF, cogging, and LuGre friction bias (`mjBIAS_DCMOTOR`).
        DcMotor = 3,
        /// `SO(3)` geodesic servo angular damping bias (`mjBIAS_SO3`).
        So3 = 4,
        /// User callback or plugin bias (`mjBIAS_USER`).
        User = 5,
    }
}

mj_enum! {
    /// `SO(3)` actuator control orientation chart (`mjtCtrlChart`).
    pub enum CtrlChart {
        /// 3-component exponential map (`mjCHART_EXPMAP`).
        ExpMap = 1,
        /// 4-component unit quaternion (`mjCHART_QUAT`).
        Quat = 2,
    }
}

/// Bitmask constants for `actuator_ctrlspec` input channels (`mjtCtrlInput`).
pub mod ctrl_input {
    /// Position setpoint input (`mjINPUT_POS`).
    pub const POS: i32 = 1;
    /// Velocity setpoint input (`mjINPUT_VEL`).
    pub const VEL: i32 = 2;
    /// Feedforward output-space force input (`mjINPUT_FF`).
    pub const FF: i32 = 4;
    /// Terminal voltage input for DC motor (`mjINPUT_VOLTAGE`).
    pub const VOLTAGE: i32 = 8;
    /// Explicitly zero inputs / passive actuator (`mjINPUT_NONE`).
    pub const NONE: i32 = 16;
    /// Cylinder pressure input (`mjINPUT_PRESSURE`).
    pub const PRESSURE: i32 = 32;
}

mj_enum! {
    /// MuJoCo model/spec object category (`mjtObj`).
    pub enum ObjType {
        /// Unknown object (`mjOBJ_UNKNOWN`).
        Unknown = 0,
        /// Body inertial frame (`mjOBJ_BODY`).
        Body = 1,
        /// Body regular frame (`mjOBJ_XBODY`).
        XBody = 2,
        /// Joint (`mjOBJ_JOINT`).
        Joint = 3,
        /// Degree of freedom (`mjOBJ_DOF`).
        Dof = 4,
        /// Collision/visual geom (`mjOBJ_GEOM`).
        Geom = 5,
        /// Site frame (`mjOBJ_SITE`).
        Site = 6,
        /// Camera (`mjOBJ_CAMERA`).
        Camera = 7,
        /// Light (`mjOBJ_LIGHT`).
        Light = 8,
        /// Deformable flex (`mjOBJ_FLEX`).
        Flex = 9,
        /// Mesh asset (`mjOBJ_MESH`).
        Mesh = 10,
        /// Skin asset (`mjOBJ_SKIN`).
        Skin = 11,
        /// Heightfield asset (`mjOBJ_HFIELD`).
        Hfield = 12,
        /// Texture asset (`mjOBJ_TEXTURE`).
        Texture = 13,
        /// Material asset (`mjOBJ_MATERIAL`).
        Material = 14,
        /// Explicit geom contact pair (`mjOBJ_PAIR`).
        Pair = 15,
        /// Body contact exclusion pair (`mjOBJ_EXCLUDE`).
        Exclude = 16,
        /// Equality constraint (`mjOBJ_EQUALITY`).
        Equality = 17,
        /// Fixed or spatial tendon (`mjOBJ_TENDON`).
        Tendon = 18,
        /// Actuator (`mjOBJ_ACTUATOR`).
        Actuator = 19,
        /// Sensor (`mjOBJ_SENSOR`).
        Sensor = 20,
        /// Custom numeric array (`mjOBJ_NUMERIC`).
        Numeric = 21,
        /// Custom text entry (`mjOBJ_TEXT`).
        Text = 22,
        /// Custom object tuple (`mjOBJ_TUPLE`).
        Tuple = 23,
        /// Keyframe (`mjOBJ_KEY`).
        Key = 24,
        /// Plugin instance (`mjOBJ_PLUGIN`).
        Plugin = 25,
        /// Spec coordinate frame (`mjOBJ_FRAME`, meta element).
        Frame = 100,
        /// Spec default class (`mjOBJ_DEFAULT`, meta element).
        Default = 101,
        /// Entire model (`mjOBJ_MODEL`, meta element).
        Model = 102,
    }
}

mj_enum! {
    /// Sensor measurement type (`mjtSensor`).
    pub enum SensorType {
        /// Scalar normal contact force over site zone (`mjSENS_TOUCH`).
        Touch = 0,
        /// 3D local linear acceleration including gravity (`mjSENS_ACCELEROMETER`).
        Accelerometer = 1,
        /// 3D local linear velocity (`mjSENS_VELOCIMETER`).
        Velocimeter = 2,
        /// 3D local angular velocity (`mjSENS_GYRO`).
        Gyro = 3,
        /// 3D interaction force with parent body (`mjSENS_FORCE`).
        Force = 4,
        /// 3D interaction torque with parent body (`mjSENS_TORQUE`).
        Torque = 5,
        /// 3D local magnetic flux (`mjSENS_MAGNETOMETER`).
        Magnetometer = 6,
        /// Raycast distance / depth sensor on site or camera (`mjSENS_RANGEFINDER`).
        Rangefinder = 7,
        /// 2D pixel projection of site in camera (`mjSENS_CAMPROJECTION`).
        CamProjection = 8,
        /// Scalar joint position (`mjSENS_JOINTPOS`).
        JointPos = 9,
        /// Scalar joint velocity (`mjSENS_JOINTVEL`).
        JointVel = 10,
        /// Tendon length (`mjSENS_TENDONPOS`).
        TendonPos = 11,
        /// Tendon velocity (`mjSENS_TENDONVEL`).
        TendonVel = 12,
        /// Actuator transmission length (`mjSENS_ACTUATORPOS`).
        ActuatorPos = 13,
        /// Actuator transmission velocity (`mjSENS_ACTUATORVEL`).
        ActuatorVel = 14,
        /// Actuator scalar/vector output force (`mjSENS_ACTUATORFRC`).
        ActuatorFrc = 15,
        /// Total actuator torque/force acting on scalar joint (`mjSENS_JOINTACTFRC`).
        JointActFrc = 16,
        /// Total actuator force acting on tendon (`mjSENS_TENDONACTFRC`).
        TendonActFrc = 17,
        /// 4D ball joint quaternion (`mjSENS_BALLQUAT`).
        BallQuat = 18,
        /// 3D ball joint angular velocity (`mjSENS_BALLANGVEL`).
        BallAngVel = 19,
        /// Joint limit distance minus margin (`mjSENS_JOINTLIMITPOS`).
        JointLimitPos = 20,
        /// Joint limit velocity (`mjSENS_JOINTLIMITVEL`).
        JointLimitVel = 21,
        /// Joint limit constraint force (`mjSENS_JOINTLIMITFRC`).
        JointLimitFrc = 22,
        /// Tendon limit distance minus margin (`mjSENS_TENDONLIMITPOS`).
        TendonLimitPos = 23,
        /// Tendon limit velocity (`mjSENS_TENDONLIMITVEL`).
        TendonLimitVel = 24,
        /// Tendon limit constraint force (`mjSENS_TENDONLIMITFRC`).
        TendonLimitFrc = 25,
        /// 3D frame position (`mjSENS_FRAMEPOS`).
        FramePos = 26,
        /// 4D frame unit quaternion (`mjSENS_FRAMEQUAT`).
        FrameQuat = 27,
        /// 3D frame x-axis (`mjSENS_FRAMEXAXIS`).
        FrameXAxis = 28,
        /// 3D frame y-axis (`mjSENS_FRAMEYAXIS`).
        FrameYAxis = 29,
        /// 3D frame z-axis (`mjSENS_FRAMEZAXIS`).
        FrameZAxis = 30,
        /// 3D frame linear velocity (`mjSENS_FRAMELINVEL`).
        FrameLinVel = 31,
        /// 3D frame angular velocity (`mjSENS_FRAMEANGVEL`).
        FrameAngVel = 32,
        /// 3D frame linear acceleration (`mjSENS_FRAMELINACC`).
        FrameLinAcc = 33,
        /// 3D frame angular acceleration (`mjSENS_FRAMEANGACC`).
        FrameAngAcc = 34,
        /// 3D subtree center of mass (`mjSENS_SUBTREECOM`).
        SubtreeCom = 35,
        /// 3D subtree linear velocity (`mjSENS_SUBTREELINVEL`).
        SubtreeLinVel = 36,
        /// 3D subtree angular momentum (`mjSENS_SUBTREEANGMOM`).
        SubtreeAngMom = 37,
        /// `1` if object is inside site, `0` otherwise (`mjSENS_INSIDESITE`).
        InsideSite = 38,
        /// Signed distance between two geoms (`mjSENS_GEOMDIST`).
        GeomDist = 39,
        /// Unit normal direction between two geoms (`mjSENS_GEOMNORMAL`).
        GeomNormal = 40,
        /// 6D segment endpoints between two geoms (`mjSENS_GEOMFROMTO`).
        GeomFromTo = 41,
        /// Multi-slot contact report sensor (`mjSENS_CONTACT`).
        Contact = 42,
        /// System potential energy (`mjSENS_E_POTENTIAL`).
        EPotential = 43,
        /// System kinetic energy (`mjSENS_E_KINETIC`).
        EKinetic = 44,
        /// Simulation clock `d.time` (`mjSENS_CLOCK`).
        Clock = 45,
        /// SDF mesh tactile sensor (`mjSENS_TACTILE`).
        Tactile = 46,
        /// Plugin sensor (`mjSENS_PLUGIN`).
        Plugin = 47,
        /// User callback sensor (`mjSENS_USER`).
        User = 48,
    }
}

mj_enum! {
    /// Pipeline evaluation stage (`mjtStage`).
    pub enum Stage {
        /// No stage (`mjSTAGE_NONE`).
        None = 0,
        /// Position-dependent stage (`mjSTAGE_POS`).
        Pos = 1,
        /// Velocity-dependent stage (`mjSTAGE_VEL`).
        Vel = 2,
        /// Acceleration/force-dependent stage (`mjSTAGE_ACC`).
        Acc = 3,
    }
}

mj_enum! {
    /// Sensor output value domain (`mjtDataType`).
    pub enum DataType {
        /// Unconstrained real numbers (`mjDATATYPE_REAL`).
        Real = 0,
        /// Non-negative real values; `<= 0` indicates inactive (`mjDATATYPE_POSITIVE`).
        Positive = 1,
        /// 3D unit vector (`mjDATATYPE_AXIS`).
        Axis = 2,
        /// 4D unit quaternion (`mjDATATYPE_QUATERNION`).
        Quaternion = 3,
    }
}

mj_enum! {
    /// Contact sensor data field selector (`mjtConDataField`).
    pub enum ConDataField {
        /// Contact found indicator (`1` scalar, `mjCONDATA_FOUND`).
        Found = 0,
        /// Contact 3D force (`mjCONDATA_FORCE`).
        Force = 1,
        /// Contact 3D torque (`mjCONDATA_TORQUE`).
        Torque = 2,
        /// Contact penetration distance (`1` scalar, `mjCONDATA_DIST`).
        Dist = 3,
        /// Contact 3D midpoint (`mjCONDATA_POS`).
        Pos = 4,
        /// Contact 3D normal (`mjCONDATA_NORMAL`).
        Normal = 5,
        /// Contact 3D first tangent (`mjCONDATA_TANGENT`).
        Tangent = 6,
        /// Contact 3D linear velocity (`mjCONDATA_LINVEL`).
        LinVel = 7,
        /// Contact 3D angular velocity (`mjCONDATA_ANGVEL`).
        AngVel = 8,
    }
}

/// Scalar element widths for each [`ConDataField`] (`mjCONDATA_SIZE`).
pub const MJ_CONDATA_SIZE: [usize; MJ_NCONDATA] = [1, 3, 3, 1, 3, 3, 3, 3, 3];

/// Total scalar width of a contact sensor `dataspec` bitmask (`mju_condataSize`).
#[inline]
#[must_use]
pub const fn condata_size(dataspec: i32) -> usize {
    let mut size = 0;
    let mut i = 0;
    while i < MJ_NCONDATA {
        if (dataspec & (1 << i)) != 0 {
            size += MJ_CONDATA_SIZE[i];
        }
        i += 1;
    }
    size
}

mj_enum! {
    /// Rangefinder sensor data field selector (`mjtRayDataField`).
    pub enum RayDataField {
        /// Ray distance to hit (`1` scalar, `mjRAYDATA_DIST`).
        Dist = 0,
        /// Normalized 3D ray direction (`mjRAYDATA_DIR`).
        Dir = 1,
        /// 3D ray origin (`mjRAYDATA_ORIGIN`).
        Origin = 2,
        /// 3D intersection point (`mjRAYDATA_POINT`).
        Point = 3,
        /// 3D surface normal at hit (`mjRAYDATA_NORMAL`).
        Normal = 4,
        /// Planar depth along camera z-axis (`1` scalar, `mjRAYDATA_DEPTH`).
        Depth = 5,
    }
}

/// Scalar element widths for each [`RayDataField`] (`mjRAYDATA_SIZE`).
pub const MJ_RAYDATA_SIZE: [usize; MJ_NRAYDATA] = [1, 3, 3, 3, 3, 1];

/// Total scalar width of a rangefinder `dataspec` bitmask (`mju_raydataSize`).
#[inline]
#[must_use]
pub const fn raydata_size(dataspec: i32) -> usize {
    let mut size = 0;
    let mut i = 0;
    while i < MJ_NRAYDATA {
        if (dataspec & (1 << i)) != 0 {
            size += MJ_RAYDATA_SIZE[i];
        }
        i += 1;
    }
    size
}

mj_enum! {
    /// Frame alignment shortcut between child element and parent body (`mjtSameFrame`).
    pub enum SameFrame {
        /// Arbitrary offset and rotation (`mjSAMEFRAME_NONE`).
        None = 0,
        /// Identical to body frame (`mjSAMEFRAME_BODY`).
        Body = 1,
        /// Identical to body inertial frame (`mjSAMEFRAME_INERTIA`).
        Inertia = 2,
        /// Offset translated, orientation identical to body (`mjSAMEFRAME_BODYROT`).
        BodyRot = 3,
        /// Offset translated, orientation identical to inertia (`mjSAMEFRAME_INERTIAROT`).
        InertiaRot = 4,
    }
}

mj_enum! {
    /// Per-kinematic-tree sleep policy (`mjtSleepPolicy`).
    pub enum SleepPolicy {
        /// Compiler chooses policy (`mjSLEEP_AUTO`).
        Auto = 0,
        /// Compiler-assigned never sleep (`mjSLEEP_AUTO_NEVER`).
        AutoNever = 1,
        /// Compiler-assigned sleep allowed (`mjSLEEP_AUTO_ALLOWED`).
        AutoAllowed = 2,
        /// User-specified never sleep (`mjSLEEP_NEVER`).
        Never = 3,
        /// User-specified sleep allowed (`mjSLEEP_ALLOWED`).
        Allowed = 4,
        /// User-specified initialized asleep (`mjSLEEP_INIT`).
        Init = 5,
    }
}

mj_enum! {
    /// Actuator selection mode for `mj_setLengthRange` (`mjtLRMode`).
    pub enum LrMode {
        /// Process no actuators (`mjLRMODE_NONE`).
        None = 0,
        /// Process muscle actuators (`mjLRMODE_MUSCLE`).
        Muscle = 1,
        /// Process muscle and user actuators (`mjLRMODE_MUSCLEUSER`).
        MuscleUser = 2,
        /// Process all actuators (`mjLRMODE_ALL`).
        All = 3,
    }
}

mj_enum! {
    /// Flex midphase self-collision strategy (`mjtFlexSelf`).
    pub enum FlexSelf {
        /// Self-collisions disabled (`mjFLEXSELF_NONE`).
        None = 0,
        /// Bruteforce narrowphase without midphase (`mjFLEXSELF_NARROW`).
        Narrow = 1,
        /// Bounding-volume hierarchy midphase (`mjFLEXSELF_BVH`).
        Bvh = 2,
        /// Sweep-and-prune midphase (`mjFLEXSELF_SAP`).
        Sap = 3,
        /// Automatic BVH vs SAP selection (`mjFLEXSELF_AUTO`).
        Auto = 4,
    }
}

mj_enum! {
    /// Contact friction mixing rule (`mjtFricMix`).
    pub enum FricMix {
        /// Elementwise maximum (`mjFRICMIX_MAX`).
        Max = 0,
        /// Elementwise geometric mean `sqrt(f1 * f2)` (`mjFRICMIX_GEOMETRIC`).
        Geometric = 1,
        /// Elementwise minimum (`mjFRICMIX_MIN`).
        Min = 2,
    }
}

mj_enum! {
    /// Contact solver reference/impedance mixing rule (`mjtSolMix`).
    pub enum SolMix {
        /// Priority-aware arithmetic average (`mjSOLMIX_AVERAGE`).
        Average = 0,
        /// Viscoelastic series compliance (`mjSOLMIX_SERIES`).
        Series = 1,
    }
}

mj_enum! {
    /// Signed distance field composition rule (`mjtSDFType`).
    pub enum SdfType {
        /// Single SDF (`mjSDFTYPE_SINGLE`).
        Single = 0,
        /// CSG intersection `max(A, B)` (`mjSDFTYPE_INTERSECTION`).
        Intersection = 1,
        /// Mid-surface `A - B` (`mjSDFTYPE_MIDSURFACE`).
        MidSurface = 2,
        /// Collision potential `A + B + |max(A, B)|` (`mjSDFTYPE_COLLISION`).
        Collision = 3,
    }
}

mj_enum! {
    /// Scalar/cone constraint row category (`mjtConstraint`).
    pub enum ConstraintType {
        /// Equality constraint row (`mjCNSTR_EQUALITY`).
        Equality = 0,
        /// Joint DoF dry friction row (`mjCNSTR_FRICTION_DOF`).
        FrictionDof = 1,
        /// Tendon dry friction row (`mjCNSTR_FRICTION_TENDON`).
        FrictionTendon = 2,
        /// Joint range limit row (`mjCNSTR_LIMIT_JOINT`).
        LimitJoint = 3,
        /// Tendon length limit row (`mjCNSTR_LIMIT_TENDON`).
        LimitTendon = 4,
        /// Frictionless `condim == 1` contact normal (`mjCNSTR_CONTACT_FRICTIONLESS`).
        ContactFrictionless = 5,
        /// Pyramidal friction cone facet row (`mjCNSTR_CONTACT_PYRAMIDAL`).
        ContactPyramidal = 6,
        /// Elliptic friction cone block row (`mjCNSTR_CONTACT_ELLIPTIC`).
        ContactElliptic = 7,
    }
}

mj_enum! {
    /// Active-set regime of a constraint row (`mjtConstraintState`).
    pub enum ConstraintState {
        /// Constraint satisfied with zero force/cost (`mjCNSTRSTATE_SATISFIED`).
        Satisfied = 0,
        /// Quadratic penalty regime (`mjCNSTRSTATE_QUADRATIC`).
        Quadratic = 1,
        /// Linear friction saturation on negative bound (`mjCNSTRSTATE_LINEARNEG`).
        LinearNeg = 2,
        /// Linear friction saturation on positive bound (`mjCNSTRSTATE_LINEARPOS`).
        LinearPos = 3,
        /// Second-order elliptic cone projection regime (`mjCNSTRSTATE_CONE`).
        Cone = 4,
    }
}

mj_enum! {
    /// Engine diagnostic warning slot (`mjtWarning`).
    pub enum WarningType {
        /// Near-singular inertia matrix (`mjWARN_INERTIA`).
        Inertia = 0,
        /// Contact arena capacity exhausted (`mjWARN_CONTACTFULL`).
        ContactFull = 1,
        /// Constraint arena capacity exhausted (`mjWARN_CNSTRFULL`).
        CnstrFull = 2,
        /// Non-finite or out-of-range value in `qpos` (`mjWARN_BADQPOS`).
        BadQpos = 3,
        /// Non-finite or out-of-range value in `qvel` (`mjWARN_BADQVEL`).
        BadQvel = 4,
        /// Non-finite or out-of-range value in `qacc` (`mjWARN_BADQACC`).
        BadQacc = 5,
        /// Non-finite or out-of-range value in `ctrl` (`mjWARN_BADCTRL`).
        BadCtrl = 6,
    }
}

mj_enum! {
    /// Engine profiling timer slot (`mjtTimer`).
    pub enum TimerType {
        /// Full `mj_step` (`mjTIMER_STEP`).
        Step = 0,
        /// Full `mj_forward` (`mjTIMER_FORWARD`).
        Forward = 1,
        /// Full `mj_inverse` (`mjTIMER_INVERSE`).
        Inverse = 2,
        /// `mj_fwdPosition` (`mjTIMER_POSITION`).
        Position = 3,
        /// `mj_fwdVelocity` (`mjTIMER_VELOCITY`).
        Velocity = 4,
        /// `mj_fwdActuation` (`mjTIMER_ACTUATION`).
        Actuation = 5,
        /// `mj_fwdConstraint` (`mjTIMER_CONSTRAINT`).
        Constraint = 6,
        /// Integrator advance (`mjTIMER_ADVANCE`).
        Advance = 7,
        /// Kinematics, CoM, flex, tendon, transmission (`mjTIMER_POS_KINEMATICS`).
        PosKinematics = 8,
        /// CRB + `makeM` + `factorM` (`mjTIMER_POS_INERTIA`).
        PosInertia = 9,
        /// Broadphase + narrowphase collision (`mjTIMER_POS_COLLISION`).
        PosCollision = 10,
        /// Constraint instantiation (`mjTIMER_POS_MAKE`).
        PosMake = 11,
        /// Dual `efc_AR` projection (`mjTIMER_POS_PROJECT`).
        PosProject = 12,
        /// Broadphase collision (`mjTIMER_COL_BROAD`).
        ColBroad = 13,
        /// Narrowphase collision (`mjTIMER_COL_NARROW`).
        ColNarrow = 14,
    }
}

mj_enum! {
    /// Runtime body/tree sleep state (`mjtSleepState`).
    pub enum SleepState {
        /// Immovable world/weld-to-world static body (`mjS_STATIC`).
        Static = -1,
        /// Dynamic object currently asleep (`mjS_ASLEEP`).
        Asleep = 0,
        /// Dynamic object currently awake (`mjS_AWAKE`).
        Awake = 1,
    }
}

mj_enum! {
    /// Structured log severity level (`mjtLogLevel`).
    pub enum LogLevel {
        /// Internal debug trace (`mjLOG_DEBUG`).
        Debug = 0,
        /// Informational diagnostic (`mjLOG_INFO`).
        Info = 1,
        /// Recoverable warning (`mjLOG_WARNING`).
        Warning = 2,
        /// Fatal/trapped error (`mjLOG_ERROR`).
        Error = 3,
    }
}

mj_enum! {
    /// Structured log topic (`mjtLogTopic`).
    pub enum LogTopic {
        /// Always-on topic (`mjTOPIC_NONE`).
        None = 0,
        /// Step timing breakdown (`mjTOPIC_TIME_STP`).
        TimeStp = 1,
        /// Model compilation timing (`mjTOPIC_TIME_CMP`).
        TimeCmp = 2,
        /// Island sleep/wake transitions (`mjTOPIC_SLEEP`).
        Sleep = 3,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ConDataField, GeomType, JointType, ObjType, RayDataField, SensorType, SleepState,
        condata_size, raydata_size,
    };

    #[test]
    fn enum_discriminants_and_sizes_match_4_1_1_headers() {
        assert_eq!(JointType::Free.nq(), 7);
        assert_eq!(JointType::Free.nv(), 6);
        assert_eq!(JointType::Ball.nq(), 4);
        assert_eq!(JointType::Ball.nv(), 3);
        assert_eq!(GeomType::Sdf as i32, 8);
        assert_eq!(GeomType::Disc as i32, 109);
        assert_eq!(GeomType::None as i32, 1001);
        assert!(!GeomType::Plane.is_compact_convex());
        assert!(GeomType::Sphere.is_compact_convex());
        assert!(GeomType::Mesh.is_compact_convex());
        assert!(!GeomType::Sdf.is_compact_convex());
        assert_eq!(ObjType::Plugin as i32, 25);
        assert_eq!(SensorType::User as i32, 48);
        assert_eq!(SleepState::try_from(-1), Ok(SleepState::Static));
        assert_eq!(
            condata_size((1 << (ConDataField::Found as i32)) | (1 << (ConDataField::Force as i32))),
            4
        );
        assert_eq!(
            raydata_size((1 << (RayDataField::Dist as i32)) | (1 << (RayDataField::Normal as i32))),
            4
        );
    }
}

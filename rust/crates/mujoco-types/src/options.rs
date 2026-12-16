// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! MuJoCo 4.1.1 option, visualization, statistic, and length-range configuration structs.

use crate::enums::{ConeType, FricMix, Integrator, JacobianType, LrMode, SolMix, SolverType};
use crate::scalar::{MJ_NIMP, MJ_NREF, Real};

/// Default solver reference parameters `[timeconst, dampratio]` (`mj_defaultSolRefImp`).
#[inline]
#[must_use]
pub const fn default_solref() -> [Real; MJ_NREF] {
    [0.02, 1.0]
}

/// Default solver impedance parameters `[dmin, dmax, width, midpoint, power]` (`mj_defaultSolRefImp`).
#[inline]
#[must_use]
pub const fn default_solimp() -> [Real; MJ_NIMP] {
    [0.9, 0.95, 0.001, 0.5, 2.0]
}

/// Options for actuator length-range estimation (`mjLROpt`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjLROpt {
    /// Which actuators to process (`mjtLRMode`).
    pub mode: i32,
    /// Use existing length range when available (`0` or `1`).
    pub useexisting: i32,
    /// Use joint and tendon limits when available (`0` or `1`).
    pub uselimit: i32,
    /// Target acceleration used to compute test force.
    pub accel: Real,
    /// Maximum test force (`0`: unlimited).
    pub maxforce: Real,
    /// Velocity reduction time constant (minimum `0.01`).
    pub timeconst: Real,
    /// Integration timestep (`0`: use `MjOption::timestep`).
    pub timestep: Real,
    /// Total simulation duration.
    pub inttotal: Real,
    /// Evaluation interval at the end of simulation.
    pub interval: Real,
    /// Relative convergence tolerance on estimated range.
    pub tolrange: Real,
}

impl Default for MjLROpt {
    fn default() -> Self {
        Self {
            mode: LrMode::Muscle as i32,
            useexisting: 1,
            uselimit: 0,
            accel: 20.0,
            maxforce: 0.0,
            timeconst: 1.0,
            timestep: 0.01,
            inttotal: 10.0,
            interval: 2.0,
            tolrange: 0.05,
        }
    }
}

/// Physics simulation options (`mjOption`, 31 fields matching `MJOPTION_FIELDS`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjOption {
    /// Simulation timestep in seconds.
    pub timestep: Real,
    /// Ratio of friction-to-normal contact impedance.
    pub impratio: Real,
    /// Main constraint solver convergence tolerance.
    pub tolerance: Real,
    /// CG/Newton linesearch tolerance.
    pub ls_tolerance: Real,
    /// `NoSlip` post-solver tolerance.
    pub noslip_tolerance: Real,
    /// Convex collision (GJK/EPA) solver tolerance.
    pub ccd_tolerance: Real,
    /// Tree sleep velocity tolerance.
    pub sleep_tolerance: Real,
    /// Global gravitational acceleration `[gx, gy, gz]`.
    pub gravity: [Real; 3],
    /// Medium wind velocity `[wx, wy, wz]`.
    pub wind: [Real; 3],
    /// Global magnetic flux `[mx, my, mz]`.
    pub magnetic: [Real; 3],
    /// Medium density.
    pub density: Real,
    /// Medium dynamic viscosity.
    pub viscosity: Real,
    /// Global contact margin override.
    pub o_margin: Real,
    /// Global contact `solref` override.
    pub o_solref: [Real; MJ_NREF],
    /// Global contact `solimp` override.
    pub o_solimp: [Real; MJ_NIMP],
    /// Global contact 5D friction override.
    pub o_friction: [Real; 5],
    /// Time integrator (`mjtIntegrator`).
    pub integrator: i32,
    /// Friction cone model (`mjtCone`).
    pub cone: i32,
    /// Constraint Jacobian representation (`mjtJacobian`).
    pub jacobian: i32,
    /// Main constraint solver (`mjtSolver`).
    pub solver: i32,
    /// Maximum main solver iterations.
    pub iterations: i32,
    /// Maximum CG/Newton linesearch iterations.
    pub ls_iterations: i32,
    /// Maximum `NoSlip` post-solver iterations.
    pub noslip_iterations: i32,
    /// Maximum convex collision iterations.
    pub ccd_iterations: i32,
    /// Bitmask of disabled standard features (`mjtDisableBit`).
    pub disableflags: i32,
    /// Bitmask of enabled optional features (`mjtEnableBit`).
    pub enableflags: i32,
    /// Bitmask of disabled actuator groups (`0..=30`).
    pub disableactuator: i32,
    /// Deprecated SDF initial sample count (`sdf_initpoints`).
    pub sdf_initpoints: i32,
    /// Maximum local polish iterations per SDF contact (`sdf_iterations`).
    pub sdf_iterations: i32,
    /// Contact pair friction mixing rule (`mjtFricMix`).
    pub fricmix: i32,
    /// Contact pair solver parameter mixing rule (`mjtSolMix`).
    pub solmix: i32,
}

impl Default for MjOption {
    fn default() -> Self {
        Self {
            timestep: 0.002,
            impratio: 1.0,
            tolerance: 1e-8,
            ls_tolerance: 0.01,
            noslip_tolerance: 1e-6,
            ccd_tolerance: 1e-6,
            sleep_tolerance: 1e-3,
            gravity: [0.0, 0.0, -9.81],
            wind: [0.0, 0.0, 0.0],
            magnetic: [0.0, -0.5, 0.0],
            density: 0.0,
            viscosity: 0.0,
            o_margin: 0.0,
            o_solref: default_solref(),
            o_solimp: default_solimp(),
            o_friction: [1.0, 1.0, 0.005, 0.0001, 0.0001],
            integrator: Integrator::Euler as i32,
            cone: ConeType::Pyramidal as i32,
            jacobian: JacobianType::Auto as i32,
            solver: SolverType::Newton as i32,
            iterations: 100,
            ls_iterations: 50,
            noslip_iterations: 0,
            ccd_iterations: 35,
            disableflags: 0,
            enableflags: 0,
            disableactuator: 0,
            sdf_initpoints: 40,
            sdf_iterations: 10,
            fricmix: FricMix::Max as i32,
            solmix: SolMix::Average as i32,
        }
    }
}

/// Global visualization parameters (`mjVisual::global`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjVisualGlobal {
    /// Initial camera id (`-1`: free camera).
    pub cameraid: i32,
    /// Free camera orthographic toggle (`0` or `1`).
    pub orthographic: i32,
    /// Free camera vertical field of view (degrees or orthographic height).
    pub fovy: f32,
    /// Inter-pupillary distance.
    pub ipd: f32,
    /// Initial free-camera azimuth in degrees.
    pub azimuth: f32,
    /// Initial free-camera elevation in degrees.
    pub elevation: f32,
    /// Wireframe and ray line width.
    pub linewidth: f32,
    /// Selected-body glow coefficient.
    pub glow: f32,
    /// Target real-time factor.
    pub realtime: f32,
    /// Offscreen framebuffer width.
    pub offwidth: i32,
    /// Offscreen framebuffer height.
    pub offheight: i32,
    /// Inertia visualization shape (`0`: box, `1`: ellipsoid).
    pub ellipsoidinertia: i32,
    /// Visualize active bounding volumes (`0` or `1`).
    pub bvactive: i32,
}

/// Rendering quality parameters (`mjVisual::quality`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjVisualQuality {
    /// Shadowmap texture resolution.
    pub shadowsize: i32,
    /// Multisample count for offscreen rendering.
    pub offsamples: i32,
    ///Procedural geom slice count.
    pub numslices: i32,
    /// Procedural geom stack count.
    pub numstacks: i32,
    /// Box subdivision quad count.
    pub numquads: i32,
}

/// Headlight parameters (`mjVisual::headlight`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjVisualHeadlight {
    /// Ambient RGB color.
    pub ambient: [f32; 3],
    /// Diffuse RGB color.
    pub diffuse: [f32; 3],
    /// Specular RGB color.
    pub specular: [f32; 3],
    /// Active flag (`0`: off, `1`: on, `2`: auto).
    pub active: i32,
}

/// Visualization scaling and clipping map (`mjVisual::map`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjVisualMap {
    /// Mouse translational perturbation stiffness.
    pub stiffness: f32,
    /// Mouse rotational perturbation stiffness.
    pub stiffnessrot: f32,
    /// Force arrow visualization scale.
    pub force: f32,
    /// Torque arrow visualization scale.
    pub torque: f32,
    /// Transparency alpha multiplier.
    pub alpha: f32,
    /// Fog start factor (`* stat.extent`).
    pub fogstart: f32,
    /// Fog end factor (`* stat.extent`).
    pub fogend: f32,
    /// Near clip factor (`* stat.extent`).
    pub znear: f32,
    /// Far clip factor (`* stat.extent`).
    pub zfar: f32,
    /// Horizon haze ratio.
    pub haze: f32,
    /// Directional light shadow clip factor (`* stat.extent`).
    pub shadowclip: f32,
    /// Spotlight shadow scale factor.
    pub shadowscale: f32,
    /// Tendon actuator width scale.
    pub actuatortendon: f32,
}

/// Relative decorative element scales (`mjVisual::scale`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjVisualScale {
    /// Force arrow shaft width.
    pub forcewidth: f32,
    /// Contact cylinder radius scale.
    pub contactwidth: f32,
    /// Contact cylinder height scale.
    pub contactheight: f32,
    /// Auto-connect capsule width.
    pub connect: f32,
    /// Center-of-mass sphere radius.
    pub com: f32,
    /// Camera glyph size.
    pub camera: f32,
    /// Light glyph size.
    pub light: f32,
    /// Selection point radius.
    pub selectpoint: f32,
    /// Joint arrow length.
    pub jointlength: f32,
    /// Joint arrow width.
    pub jointwidth: f32,
    /// Actuator glyph length.
    pub actuatorlength: f32,
    /// Actuator glyph width.
    pub actuatorwidth: f32,
    /// Coordinate frame axis length.
    pub framelength: f32,
    /// Coordinate frame axis width.
    pub framewidth: f32,
    /// Equality constraint glyph width.
    pub constraint: f32,
    /// Slider-crank glyph width.
    pub slidercrank: f32,
    /// Camera frustum far plane distance.
    pub frustum: f32,
}

/// Decorative RGBA colors (`mjVisual::rgba`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjVisualRgba {
    /// Fog color.
    pub fog: [f32; 4],
    /// Horizon haze color.
    pub haze: [f32; 4],
    /// External force arrow color.
    pub force: [f32; 4],
    /// Inertia box/ellipsoid color.
    pub inertia: [f32; 4],
    /// Joint axis color.
    pub joint: [f32; 4],
    /// Neutral actuator color.
    pub actuator: [f32; 4],
    /// Negative-limit actuator color.
    pub actuatornegative: [f32; 4],
    /// Positive-limit actuator color.
    pub actuatorpositive: [f32; 4],
    /// Center-of-mass color.
    pub com: [f32; 4],
    /// Camera glyph color.
    pub camera: [f32; 4],
    /// Light glyph color.
    pub light: [f32; 4],
    /// Selection point color.
    pub selectpoint: [f32; 4],
    /// Auto-connect capsule color.
    pub connect: [f32; 4],
    /// Contact point color.
    pub contactpoint: [f32; 4],
    /// Contact normal force color.
    pub contactforce: [f32; 4],
    /// Contact friction force color.
    pub contactfriction: [f32; 4],
    /// Contact torque color.
    pub contacttorque: [f32; 4],
    /// In-gap contact point color.
    pub contactgap: [f32; 4],
    /// Rangefinder ray color.
    pub rangefinder: [f32; 4],
    /// Constraint glyph color.
    pub constraint: [f32; 4],
    /// Slider-crank glyph color.
    pub slidercrank: [f32; 4],
    /// Stretched/broken slider-crank color.
    pub crankbroken: [f32; 4],
    /// Camera frustum color.
    pub frustum: [f32; 4],
    /// Bounding-volume wireframe color.
    pub bv: [f32; 4],
    /// Active bounding-volume wireframe color.
    pub bvactive: [f32; 4],
}

/// Complete visualization settings (`mjVisual`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjVisual {
    /// Global camera and offscreen settings.
    pub global: MjVisualGlobal,
    /// Mesh/shadow quality settings.
    pub quality: MjVisualQuality,
    /// Scene headlight settings.
    pub headlight: MjVisualHeadlight,
    /// Stiffness, clip, and fog scales.
    pub map: MjVisualMap,
    /// Decorative glyph relative sizes.
    pub scale: MjVisualScale,
    /// Decorative glyph RGBA colors.
    pub rgba: MjVisualRgba,
}

impl Default for MjVisual {
    fn default() -> Self {
        Self {
            global: MjVisualGlobal {
                cameraid: -1,
                orthographic: 0,
                fovy: 45.0,
                ipd: 0.068,
                azimuth: 90.0,
                elevation: -45.0,
                linewidth: 1.0,
                glow: 0.3,
                realtime: 1.0,
                offwidth: 640,
                offheight: 480,
                ellipsoidinertia: 0,
                bvactive: 0,
            },
            quality: MjVisualQuality {
                shadowsize: 4096,
                offsamples: 4,
                numslices: 28,
                numstacks: 16,
                numquads: 4,
            },
            headlight: MjVisualHeadlight {
                ambient: [0.1, 0.1, 0.1],
                diffuse: [0.4, 0.4, 0.4],
                specular: [0.5, 0.5, 0.5],
                active: 2,
            },
            map: MjVisualMap {
                stiffness: 100.0,
                stiffnessrot: 500.0,
                force: 0.005,
                torque: 0.1,
                alpha: 0.3,
                fogstart: 3.0,
                fogend: 10.0,
                znear: 0.01,
                zfar: 50.0,
                haze: 0.3,
                shadowclip: 1.0,
                shadowscale: 0.6,
                actuatortendon: 2.0,
            },
            scale: MjVisualScale {
                forcewidth: 0.1,
                contactwidth: 0.3,
                contactheight: 0.1,
                connect: 0.2,
                com: 0.4,
                camera: 0.3,
                light: 0.3,
                selectpoint: 0.2,
                jointlength: 1.0,
                jointwidth: 0.1,
                actuatorlength: 0.7,
                actuatorwidth: 0.2,
                framelength: 1.0,
                framewidth: 0.1,
                constraint: 0.1,
                slidercrank: 0.2,
                frustum: 10.0,
            },
            rgba: MjVisualRgba {
                fog: [0.0, 0.0, 0.0, 1.0],
                haze: [1.0, 1.0, 1.0, 1.0],
                force: [1.0, 0.5, 0.5, 1.0],
                inertia: [0.8, 0.2, 0.2, 0.6],
                joint: [0.2, 0.6, 0.8, 1.0],
                actuator: [0.2, 0.25, 0.2, 1.0],
                actuatornegative: [0.2, 0.6, 0.9, 1.0],
                actuatorpositive: [0.9, 0.4, 0.2, 1.0],
                com: [0.9, 0.9, 0.9, 1.0],
                camera: [0.6, 0.9, 0.6, 1.0],
                light: [0.6, 0.6, 0.9, 1.0],
                selectpoint: [0.9, 0.9, 0.1, 1.0],
                connect: [0.2, 0.2, 0.8, 1.0],
                contactpoint: [0.9, 0.6, 0.2, 1.0],
                contactforce: [0.7, 0.9, 0.9, 1.0],
                contactfriction: [0.9, 0.8, 0.4, 1.0],
                contacttorque: [0.9, 0.7, 0.9, 1.0],
                contactgap: [0.5, 0.8, 0.9, 1.0],
                rangefinder: [1.0, 1.0, 0.1, 1.0],
                constraint: [0.9, 0.0, 0.0, 1.0],
                slidercrank: [0.5, 0.3, 0.8, 1.0],
                crankbroken: [0.9, 0.0, 0.0, 1.0],
                frustum: [1.0, 1.0, 0.0, 0.2],
                bv: [0.0, 1.0, 0.0, 0.5],
                bvactive: [1.0, 0.0, 0.0, 0.5],
            },
        }
    }
}

/// Model summary statistics evaluated in `qpos0` (`mjStatistic`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjStatistic {
    /// Mean diagonal body inertia.
    pub meaninertia: Real,
    /// Mean body mass.
    pub meanmass: Real,
    /// Mean body characteristic size.
    pub meansize: Real,
    /// Spatial bounding extent of the model.
    pub extent: Real,
    /// Spatial center of the model `[cx, cy, cz]`.
    pub center: [Real; 3],
}

impl Default for MjStatistic {
    fn default() -> Self {
        Self {
            meaninertia: 1.0,
            meanmass: 1.0,
            meansize: 0.2,
            extent: 2.0,
            center: [0.0, 0.0, 0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;

    use super::{MjOption, MjStatistic, MjVisual};
    use crate::scalar::Real;

    #[test]
    fn c_abi_struct_sizes_match_mjb_binary_layout() {
        assert_eq!(size_of::<MjVisual>(), 632);
        assert_eq!(size_of::<MjStatistic>(), 7 * size_of::<Real>());
        if size_of::<Real>() == 8 {
            // 31 * 8 (248) + 15 * 4 (60) + 4 bytes trailing alignment pad = 312
            assert_eq!(size_of::<MjOption>(), 312);
        } else {
            // 31 * 4 (124) + 15 * 4 (60) = 184
            assert_eq!(size_of::<MjOption>(), 184);
        }
    }
}

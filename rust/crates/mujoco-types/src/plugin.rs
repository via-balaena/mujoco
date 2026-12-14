//! Safe Rust extension seams (`SdfPlugin`, `ActuatorPlugin`, and per-model `ModelCallbacks`).
//!
//! Replaces C MuJoCo's process-global `mjcb_*` function pointers with thread-safe (`Send + Sync`),
//! `Arc`-clonable per-model hooks so downstream systems (thermostats, external muscle models,
//! analytic CSG SDFs, and parallel batch environments) run without global mutable state.

use core::fmt;
use std::sync::Arc;

use crate::enums::Stage;
use crate::scalar::Real;

/// Axis-aligned 3D bounding box in local geom coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    /// Minimum corner `[x, y, z]`.
    pub min: [Real; 3],
    /// Maximum corner `[x, y, z]`.
    pub max: [Real; 3],
}

impl Aabb {
    /// Construct a bounding box from `min` and `max` corners.
    pub const fn new(min: [Real; 3], max: [Real; 3]) -> Self {
        Self { min, max }
    }
}

/// Custom signed distance field geom plugin (`mjPLUGIN_SDF` + optional interval pruning).
pub trait SdfPlugin: Send + Sync + fmt::Debug {
    /// Signed distance at `point` in the geom's local frame (negative inside solid).
    fn distance(&self, point: [Real; 3]) -> Real;

    /// Unit outward gradient of the signed distance field at `point`.
    fn gradient(&self, point: [Real; 3]) -> [Real; 3];

    /// Local-frame axis-aligned bounding box enclosing the zero isosurface.
    fn aabb(&self) -> Aabb;

    /// Optional conservative interval `[min_dist, max_dist]` over `box_region` for octree pruning.
    fn evaluate_interval(&self, _box_region: &Aabb) -> Option<(Real, Real)> {
        None
    }
}

/// Read-only view of an actuator instance passed to [`ActuatorPlugin`].
#[derive(Clone, Copy, Debug)]
pub struct ActuatorView<'a> {
    /// Actuator index in `0..nu`.
    pub actuator_id: usize,
    /// Transmission length (`actuator_length[id]`).
    pub length: Real,
    /// Transmission velocity (`actuator_velocity[id]`).
    pub velocity: Real,
    /// Clamped or raw control input (`ctrl[id]`).
    pub ctrl: Real,
    /// Slice of this actuator's activation variables (`act[act_adr..act_adr + act_num]`).
    pub act: &'a [Real],
}

/// Custom stateful or stateless actuator plugin (`mjPLUGIN_ACTUATOR`).
///
/// Hosts external domain actuators (such as Hill-type or Millard equilibrium muscles) outside
/// the core engine without coupling external licenses into `mujoco-engine`.
pub trait ActuatorPlugin: Send + Sync + fmt::Debug {
    /// Number of activation state variables owned by each instance (`actdim`).
    fn act_dim(&self) -> usize {
        0
    }

    /// Compute time derivatives `act_dot` for stateful actuators.
    fn act_dot(&self, _view: ActuatorView<'_>, act_dot_out: &mut [Real]) {
        act_dot_out.fill(0.0);
    }

    /// Compute scalar actuator transmission force (`actuator_force[id]`).
    fn compute_force(&self, view: ActuatorView<'_>) -> Real;
}

/// Contact candidate metadata passed to [`ContactFilterCallback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactPairCandidate {
    /// First geom index.
    pub geom1: usize,
    /// Second geom index.
    pub geom2: usize,
    /// Body owning `geom1`.
    pub body1: usize,
    /// Body owning `geom2`.
    pub body2: usize,
}

/// Per-model passive force callback (`&[Real]` `qpos`, `&[Real]` `qvel`, `&mut [Real]` `qfrc_passive`).
pub type PassiveCallback = Arc<dyn Fn(&[Real], &[Real], &mut [Real]) + Send + Sync>;

/// Per-model control callback (`Real` `time`, `&[Real]` `qpos`, `&[Real]` `qvel`, `&mut [Real]` `ctrl`).
pub type ControlCallback = Arc<dyn Fn(Real, &[Real], &[Real], &mut [Real]) + Send + Sync>;

/// Per-model contact filter callback; returns `true` to **keep** the contact, `false` to reject it.
pub type ContactFilterCallback = Arc<dyn Fn(ContactPairCandidate) -> bool + Send + Sync>;

/// Per-model user sensor callback (`Stage` `stage`, `&[Real]` `qpos`, `&[Real]` `qvel`,
/// `&[Real]` `qacc`, `&mut [Real]` `sensordata`).
pub type SensorCallback = Arc<dyn Fn(Stage, &[Real], &[Real], &[Real], &mut [Real]) + Send + Sync>;

/// Thread-safe (`Send + Sync`) per-model pipeline callbacks replacing C MuJoCo's global `mjcb_*`.
#[derive(Clone, Default)]
pub struct ModelCallbacks {
    /// Custom passive force hook invoked at the end of `mj_passive`.
    pub passive: Option<PassiveCallback>,
    /// Custom control law invoked at the start of `mj_forward` / `mj_step`.
    pub control: Option<ControlCallback>,
    /// Custom geom-pair contact filter.
    pub contact_filter: Option<ContactFilterCallback>,
    /// Custom user sensor evaluator invoked during `mj_sensorPos` / `mj_sensorVel` / `mj_sensorAcc`.
    pub sensor: Option<SensorCallback>,
}

impl ModelCallbacks {
    /// Return `true` if no callbacks are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.passive.is_none()
            && self.control.is_none()
            && self.contact_filter.is_none()
            && self.sensor.is_none()
    }
}

impl fmt::Debug for ModelCallbacks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelCallbacks")
            .field("passive", &self.passive.is_some())
            .field("control", &self.control.is_some())
            .field("contact_filter", &self.contact_filter.is_some())
            .field("sensor", &self.sensor.is_some())
            .finish()
    }
}

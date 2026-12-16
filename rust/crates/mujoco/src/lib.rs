// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust MuJoCo 4.1+ umbrella crate.
//!
//! Not affiliated with or endorsed by Google DeepMind.

pub use mujoco_batch as batch;
pub use mujoco_batch::{BatchConfig, BatchError, BatchRecord, FieldData, FieldKind, MjBatch};
pub use mujoco_compile as compile;
pub use mujoco_compile::{
    CompileOutput, DefaultClass, DefaultTree, FlexcompDof, FlexcompSpec, FlexcompType, MjSpec,
    MjVfs, ModelFormat, SpecError, UrdfOptions, XmlError, compile_spec, compile_spec_with_warnings,
    detect_format, load_model_mjz, load_model_mjz_bytes, load_model_urdf, load_model_urdf_str,
    load_model_xml, load_model_xml_str, make_flexcomp, parse_mjcf_file, parse_mjcf_str,
    parse_mjz_bytes, parse_mjz_file, parse_urdf_file, parse_urdf_str, parse_urdf_str_with_options,
    parse_xml_file, parse_xml_str, save_mjz_bytes, save_mjz_file, save_xml_file, save_xml_string,
};
pub use mujoco_engine as engine;
pub use mujoco_engine::collision::collide_geoms;
pub use mujoco_engine::derivative::{
    actuator_vel, passive_vel, quat_integrate_deriv, rne_vel_dense, smooth_vel, sub_quat_deriv,
};
pub use mujoco_engine::derivative_fd::{
    DerivativeFdError, InverseFdOut, StepFdOut, inverse_fd, passive_vel_fd, smooth_vel_fd, step_fd,
    transition_fd,
};
pub use mujoco_engine::forward::{
    advance, check_acc, check_pos, check_vel, commit, discrete, euler, euler_skip, forward,
    forward_skip, fwd_acceleration, fwd_actuation, fwd_constraint, fwd_constraint_stage,
    fwd_kinematics, fwd_metric_acc, fwd_position, fwd_velocity, implicit, implicit_matrix,
    implicit_skip, next_activation, runge_kutta,
};
pub use mujoco_engine::inverse::{
    compare_fwd_inv, inv_constraint, inv_position, inv_velocity, inverse, inverse_skip,
};
pub use mujoco_engine::lengthrange::{LengthRangeError, set_length_range};
pub use mujoco_engine::passive::{energy_pos, energy_vel, passive};
pub use mujoco_engine::sensor::{compute_sensor, sensor_acc, sensor_pos, sensor_vel};
pub use mujoco_engine::setconst::{
    SCGROUP_ALL, SCGROUP_FIXED, SCGROUP_INERT0, SCGROUP_KIN0, SCGROUP_SPRING, set_compiled_const,
    set_const, set_const_groups,
};
pub use mujoco_engine::smooth::{
    camlight, com_pos, com_vel, crb, factor_m, flex, kinematics, make_m, rne, rne_post_constraint,
    solve_m, solve_m2, subtree_vel, tendon, tendon_bias, tendon_dot, transmission,
};
pub use mujoco_engine::step::{step, step_skip, step1, step2};
pub use mujoco_engine::support::{
    load_model_mjb, make_data, reset_data, reset_data_keyframe, save_model_mjb, size_model_mjb,
    try_make_data,
};
pub use mujoco_engine::{
    collision, constraint, contact_param, core_util, derivative, derivative_fd, flex_util,
    forward as forward_pipeline, inverse as inverse_pipeline, ipc, island, lengthrange, math,
    metric, passive as passive_forces, ray, sensor, setconst, sleep, smooth, solve, solver, sort,
    sparse, spatial, step as step_pipeline, support, wrap,
};
pub use mujoco_types as types;
pub use mujoco_types::enums::*;
pub use mujoco_types::{
    Aabb, ActuatorPlugin, ActuatorView, Arena, ArenaError, ArenaSpan, ContactFilterCallback,
    ContactPairCandidate, ControlCallback, DisableFlags, EnableFlags, MJ_MAXVAL, MJ_MINVAL, MJ_PI,
    MJ_VERSION_HEADER, MJ_VERSION_STRING, MJDATA_NARENA_PTR, MJDATA_NPTR, MJMODEL_NPTR,
    MJMODEL_NSIZE, MjByte, MjContact, MjData, MjLROpt, MjModel, MjModelSizes, MjOption,
    MjPreContact, MjSize, MjSolverStat, MjStatistic, MjTimerStat, MjVisual, MjWarningStat,
    MjbError, ModelCallbacks, ModelLayoutError, PassiveCallback, Real, SdfPlugin, SensorCallback,
    StackMark, StateError, StateSpec, default_solimp, default_solref, extract_state, f64_to_real,
    real_to_f64, state_size,
};

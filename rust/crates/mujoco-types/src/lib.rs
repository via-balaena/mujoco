// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Core types, constants, bitflags, flat SoA [`MjModel`]/[`MjData`], `.mjb` binary I/O, dual-ended [`Arena`], and extension traits for pure-Rust MuJoCo 4.1+.

pub mod arena;
pub mod compare;
pub mod data;
pub mod enums;
pub mod flags;
pub mod mjb;
pub mod model;
pub mod options;
pub mod plugin;
pub mod scalar;
pub mod xmacro;

pub use arena::{Arena, ArenaError, ArenaSpan, StackMark};
pub use compare::{
    IS_BITWISE_REFERENCE_HOST, ParityMismatch, ParityMode, Tolerance, compare_real,
    compare_real_slice,
};
pub use data::{
    MJ_NSCRATCH_SLOTS, MJ_TREE_AWAKE, MjContact, MjData, MjDataScratch, MjPreContact, MjSolverStat,
    MjTimerStat, MjWarningStat, StateError, extract_state, state_size,
};
pub use enums::*;
pub use flags::{DisableFlags, EnableFlags, StateSpec};
pub use mjb::{MJB_HEADER_ID, MJB_NHEADER, MjbError};
pub use model::{
    MJ_BUFFER_ALIGN, MJ_LOAD_MULTIPLE, MjModel, MjModelSizes, ModelLayoutError, buffer_align_skip,
    hash_string,
};
pub use options::{
    MjLROpt, MjOption, MjStatistic, MjVisual, MjVisualGlobal, MjVisualHeadlight, MjVisualMap,
    MjVisualQuality, MjVisualRgba, MjVisualScale, default_solimp, default_solref,
};
pub use plugin::{
    Aabb, ActuatorPlugin, ActuatorView, ContactFilterCallback, ContactPairCandidate,
    ControlCallback, ModelCallbacks, PassiveCallback, SdfPlugin, SensorCallback,
};
pub use scalar::*;
pub use xmacro::{MJDATA_NARENA_PTR, MJDATA_NPTR, MJMODEL_NPTR, MJMODEL_NSIZE};

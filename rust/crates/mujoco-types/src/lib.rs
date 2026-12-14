//! Core types, constants, bitflags, dual-ended [`Arena`], and extension traits for pure-Rust MuJoCo 4.1+.

pub mod arena;
pub mod compare;
pub mod flags;
pub mod plugin;
pub mod scalar;

pub use arena::{Arena, ArenaError, ArenaSpan, StackMark};
pub use compare::{
    IS_BITWISE_REFERENCE_HOST, ParityMismatch, ParityMode, Tolerance, compare_real,
    compare_real_slice,
};
pub use flags::{DisableFlags, EnableFlags, StateSpec};
pub use plugin::{
    Aabb, ActuatorPlugin, ActuatorView, ContactFilterCallback, ContactPairCandidate,
    ControlCallback, ModelCallbacks, PassiveCallback, SdfPlugin,
};
pub use scalar::*;

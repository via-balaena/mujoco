//! Pure-Rust MuJoCo 4.1+ `MjSpec` model compiler and MJCF / URDF / MJB / MJZ loaders (`src/user/` and `src/xml/`).

pub mod asset;
pub mod compile;
pub mod defaults;
pub mod flex;
pub mod mesh;
pub mod spec;
pub mod vfs;
pub mod zlib_png;

pub use compile::{CompileOutput, compile_spec, compile_spec_with_warnings};
pub use defaults::{DefaultClass, DefaultTree, SpecError};
pub use flex::{FlexcompDof, FlexcompSpec, FlexcompType, make_flexcomp};
pub use mujoco_engine as engine;
pub use mujoco_engine::setconst::{
    SCGROUP_ALL, SCGROUP_FIXED, SCGROUP_INERT0, SCGROUP_KIN0, SCGROUP_SPRING, set_compiled_const,
    set_const, set_const_groups,
};
pub use mujoco_engine::support::{load_model_mjb, save_model_mjb, size_model_mjb};
pub use mujoco_types as types;
pub use mujoco_types::{MjModel, MjbError};
pub use spec::MjSpec;

/// Supported model source formats recognized by `mujoco-compile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFormat {
    /// Native MuJoCo XML (`<mujoco>`).
    Mjcf,
    /// Unified Robot Description Format (`<robot>`).
    Urdf,
    /// Binary compiled `mjModel` buffer (`.mjb`).
    Mjb,
    /// Zipped MuJoCo archive (`.mjz`).
    Mjz,
}

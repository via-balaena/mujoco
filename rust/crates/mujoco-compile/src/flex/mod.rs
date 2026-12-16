// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust deformable flex compilation, procedural `flexcomp` builder, and GMSH decoder
//! (`src/user/user_flexcomp.cc`, `src/user/user_mesh.cc`, and `plugin/gmsh_decoder/gmsh_decoder.cc`).

#![forbid(unsafe_code)]

pub(crate) mod comp;
pub(crate) mod compile;
pub(crate) mod elastic;
pub(crate) mod gmsh;

pub use comp::{FlexcompDof, FlexcompSpec, FlexcompType, make_flexcomp};
pub(crate) use compile::{CompiledFlexes, compile_flexes};
pub(crate) use elastic::K_NUM_EDGES;
pub(crate) use gmsh::{decode_gmsh, is_gmsh_bytes};

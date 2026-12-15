# `cortenforge-mj-engine` (`mujoco_engine`)

> **Disclaimer:** Not affiliated with or endorsed by Google DeepMind.

Pure-Rust 4.1+ rigid-body and deformable physics engine implementing kinematics, tree-sparse CRB/LDL dynamics, broadphase/narrowphase collision, GJK/EPA/MultiCCD, unified octree and analytic SDF collision, constraints, constraint islands, primal/dual/noslip solvers, discrete IPC deformables, sensors, sleep islands, raycasting, and analytical/finite-difference derivatives.

- **Library crate name:** `mujoco_engine` (`use mujoco_engine::*;`)
- **Safety:** `#![forbid(unsafe_code)]`
- **Features:** `single-precision`, `extensions`
- **License:** `Apache-2.0` (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE))

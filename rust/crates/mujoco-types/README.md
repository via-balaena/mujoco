# `cortenforge-mj-types` (`mujoco_types`)

> **Disclaimer:** Not affiliated with or endorsed by Google DeepMind.

Core data types, `Real` precision alias (`f64` default, `f32` via `single-precision`), bitflags, enums, flat SoA `MjModel` / `MjData` layouts, safe dual-ended `Arena`, `.mjb` binary layout constants, and `Send + Sync` callback/plugin traits (`ModelCallbacks`, `ActuatorPlugin`, `SdfPlugin`) for the pure-Rust 4.1+ physics simulation workspace.

- **Library crate name:** `mujoco_types` (`use mujoco_types::*;`)
- **Safety:** `#![forbid(unsafe_code)]`
- **Features:** `single-precision`, `extensions`, `serde`
- **License:** `Apache-2.0` (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE))

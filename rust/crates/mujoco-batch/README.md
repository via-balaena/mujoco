# `cortenforge-mj-batch` (`mujoco_batch`)

> **Disclaimer:** Not affiliated with or endorsed by Google DeepMind.

Pure-Rust 4.1+ batched multi-environment parallel simulator and trajectory rollout recorder (`MjBatch`), supporting persistent worker thread pools (with single-threaded `wasm32-unknown-unknown` fallback), per-environment model callbacks, domain-randomization field expansion with `set_const` dependency cascades, and warning-isolated rollouts.

- **Library crate name:** `mujoco_batch` (`use mujoco_batch::*;`)
- **Safety:** `#![forbid(unsafe_code)]`
- **Features:** `single-precision`, `extensions`
- **License:** `Apache-2.0` (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE))

# Pure-Rust MuJoCo (`rust/`)

> **Disclaimer:** Not affiliated with or endorsed by Google DeepMind.

This workspace houses a standalone, memory-safe pure-Rust implementation of MuJoCo 4.1+, co-located alongside upstream's untouched `include/`, `src/`, `test/`, and `model/` trees so upstream changes can be merged cleanly and verified in-process against the same-commit C library (`../build/lib/libmujoco`).

## Workspace Crates

| Crate | License | Role |
|---|---|---|
| `mujoco-types` | `Apache-2.0` | `Real` (`mjtNum`), flags, constants, dual-ended `Arena`, `ModelCallbacks`, and `SdfPlugin` / `ActuatorPlugin` traits |
| `mujoco-qhull` | `Qhull AND Apache-2.0 AND BSD-3-Clause` | Isolated convex-hull graph builder (`COPYING.txt`), paired with optional `pure-apache-hull` feature |
| `mujoco-engine` | `Apache-2.0` | Runtime physics pipeline: kinematics, smooth dynamics, collision, GJK/EPA, SDF, constraints, solvers, sensors, and derivatives |
| `mujoco-compile` | `Apache-2.0` | `MjSpec` model builder/compiler, VFS, MJCF XML reader/writer, URDF importer, and binary `.mjb` / `.mjz` I/O |
| `mujoco-batch` | `Apache-2.0` | Multi-threaded batched simulation and rollout recorder (`MjBatch`) |
| `mujoco` | `Apache-2.0` | Top-level public facade crate |
| `xtask` | `Apache-2.0` | Upstream header and schema drift verifier (`UPSTREAM_SYNC.toml` vs `include/mujoco/*.h` and `src/xml/mjcf.schema`) |
| `mujoco-conformance` | `Apache-2.0` | Dev-only in-process differential test suite linking `../build/lib/libmujoco` via `mujoco-sys-oracle` |

## Commands (Per-Crate)

Run commands from `rust/`:

```sh
cargo run -p xtask -- check-upstream
cargo test -p mujoco-types
cargo test -p mujoco-conformance
cargo clippy -p mujoco-types --all-targets --all-features -- -D warnings
```

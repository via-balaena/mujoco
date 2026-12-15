# Pure-Rust MuJoCo (`rust/`)

> **Disclaimer:** Not affiliated with or endorsed by Google DeepMind.

This workspace houses a standalone, `#![forbid(unsafe_code)]`, pure `Apache-2.0` Rust implementation of MuJoCo 4.1+, co-located alongside upstream's untouched `include/`, `src/`, `test/`, and `model/` trees so upstream releases can be merged cleanly and verified in-process against the same-commit C library (`../build/lib/libmujoco`).

## Workspace Crates

Publishable crates use `cortenforge-mj*` package names on `crates.io` while exposing `mujoco*` Rust library names (`[lib] name`) so downstream code writes `use mujoco::*;`.

| Package (`Cargo.toml`) | Library (`use ...`) | License | Role |
|---|---|---|---|
| `cortenforge-mj-types` | `mujoco_types` | `Apache-2.0` | `Real` (`mjtNum`), flags, constants, flat SoA `MjModel`/`MjData`, dual-ended `Arena`, `ModelCallbacks`, `SdfPlugin`, and `ActuatorPlugin` |
| `cortenforge-mj-qhull` | `mujoco_qhull` | `Apache-2.0` | Clean-room pure-Rust 3D Quickhull and convex-hull half-edge graph builder |
| `cortenforge-mj-engine` | `mujoco_engine` | `Apache-2.0` | Runtime physics pipeline: kinematics, tree-sparse dynamics, collision, GJK/EPA/MultiCCD, SDF, constraints, solvers, discrete IPC, sensors, sleep islands, and derivatives |
| `cortenforge-mj-compile` | `mujoco_compile` | `Apache-2.0` | `MjSpec` builder/compiler, VFS, MJCF XML reader/writer, URDF importer, asset loaders, and `.mjb` / `.mjz` I/O |
| `cortenforge-mj-batch` | `mujoco_batch` | `Apache-2.0` | Multi-threaded batched simulation and rollout recorder (`MjBatch`) with persistent worker pool and `wasm32` single-thread fallback |
| `cortenforge-mj` | `mujoco` | `Apache-2.0` | Top-level public facade crate |
| `xtask` (`publish = false`) | — | `Apache-2.0` | Upstream header/schema drift check (`check-upstream`, `upstream-diff`) and license/packaging verifier (`check-licenses`) |
| `mujoco-conformance` (`publish = false`) | `mujoco_conformance` | `Apache-2.0` | Dev-only in-process differential test suite, divergence registry (`divergences.tsv`), and `mujoco-bench` benchmark runner linking `../build/lib/libmujoco` via `mujoco-sys-oracle` |

## Feature Flags

- `single-precision`: selects `f32` (`Real = f32`), matching upstream `mjUSESINGLE`.
- `extensions`: opt-in extended capabilities (degree-10 joint/tendon `polycoef`, `<equality><distance>`, ASCII/large binary STL, ASCII/binary PLY, `>4`-gon OBJ ear-clipping, `MjData::energy_initial`).
- `serde`: derives `Serialize` / `Deserialize` on `MjModel`, `MjData`, options, enums, flags, and `Arena` metadata.

## Commands (Per-Crate)

Run commands from the repository root (with `--manifest-path rust/Cargo.toml`) or from `rust/`:

```sh
# Upstream sync & license/packaging checks
cargo run --manifest-path rust/Cargo.toml -p xtask -- check-upstream
cargo run --manifest-path rust/Cargo.toml -p xtask -- check-licenses

# Per-crate unit tests & clippy
cargo test --manifest-path rust/Cargo.toml -p cortenforge-mj-types
cargo test --manifest-path rust/Cargo.toml -p cortenforge-mj-engine
cargo clippy --manifest-path rust/Cargo.toml -p cortenforge-mj --all-targets --all-features -- -D warnings

# Wasm check
cargo check --manifest-path rust/Cargo.toml -p cortenforge-mj --target wasm32-unknown-unknown --features extensions,serde

# Differential conformance & benchmark runner (requires CMake `build/lib/libmujoco`)
cargo test --manifest-path rust/Cargo.toml -p mujoco-conformance --release
cargo run --manifest-path rust/Cargo.toml -p mujoco-conformance --bin mujoco-bench --release
```

## Upstream Sync Runbook

This fork preserves upstream's `include/`, `src/`, `test/`, and `model/` trees untouched on disk and keeps `upstream-main` as a fast-forward-only mirror of `upstream/main`.

1. **Fast-forward the upstream mirror only:**
   ```sh
   git fetch upstream main:upstream-main
   git rev-list --count upstream/main..upstream-main   # must print 0
   git push origin upstream-main
   ```
2. **Merge upstream into a fresh feature branch:**
   ```sh
   git checkout main
   git checkout -b sync/upstream-<version-or-date>
   git merge upstream-main
   ```
3. **Inspect header/schema/engine drift:**
   ```sh
   cargo run --manifest-path rust/Cargo.toml -p xtask -- upstream-diff
   cargo run --manifest-path rust/Cargo.toml -p xtask -- check-upstream
   ```
4. **Rebuild the in-tree C differential oracle:**
   ```sh
   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DMUJOCO_BUILD_EXAMPLES=OFF -DMUJOCO_BUILD_SIMULATE=OFF \
     -DMUJOCO_BUILD_STUDIO=OFF -DMUJOCO_BUILD_TESTS=OFF \
     -DMUJOCO_BUILD_MACOS_FRAMEWORKS=OFF -DMUJOCO_TEST_PYTHON_UTIL=OFF
   cmake --build build --target mujoco
   ```
5. **Port upstream changes under `rust/` and update `rust/UPSTREAM_SYNC.toml`** (commit SHA, `mujoco_version_header`, `mujoco_version_string`, and tracked file SHA-256 digests).
6. **Verify full gates before merging to `main`:**
   - `xtask check-upstream` and `xtask check-licenses` pass.
   - `cargo fmt --all -- --check`, per-crate `cargo clippy --all-targets --all-features -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`, and `wasm32-unknown-unknown` check pass.
   - Full `cargo test -p mujoco-conformance --release` (default & `--features extensions`) passes against the newly rebuilt C oracle.

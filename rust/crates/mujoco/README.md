# `cortenforge-mj` (`mujoco`)

> **Disclaimer:** Not affiliated with or endorsed by Google DeepMind.

Top-level pure-Rust 4.1+ physics simulation facade re-exporting `mujoco_types`, `mujoco_engine`, `mujoco_compile`, and `mujoco_batch` behind one `#![forbid(unsafe_code)]`, `Apache-2.0` crate.

## Quick Start

```toml
[dependencies]
cortenforge-mj = "0.1"
```

```rust,no_run
use mujoco::{load_model_xml_str, reset_data, step, try_make_data};

let xml = r#"
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>"#;

let model = load_model_xml_str(xml, None)?;
let mut data = try_make_data(&model)?;
reset_data(&model, &mut data);
for _ in 0..100 {
    step(&model, &mut data);
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

- **Library crate name:** `mujoco` (`use mujoco::*;`)
- **Safety:** `#![forbid(unsafe_code)]`
- **Features:** `single-precision` (`f32`), `extensions` (opt-in extended MJCF/mesh capabilities), `serde`
- **Targets:** Native (`x86_64`, `aarch64`) and `wasm32-unknown-unknown`
- **License:** `Apache-2.0` (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE))

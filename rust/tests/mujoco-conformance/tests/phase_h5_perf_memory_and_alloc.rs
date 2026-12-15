//! Phase H5 verification: zero steady-state heap allocations in `step`, `forward`, and `MjBatch`,
//! plus `O(nv)` linear `MjData` memory footprint at `nv = 750` and `nv = 1500`.

#![allow(clippy::similar_names, clippy::too_many_lines)]

use std::fmt::Write as _;
use std::path::PathBuf;

use mujoco::{
    BatchConfig, BatchRecord, FieldData, MjBatch, MjModel, Real, Stage, forward, load_model_xml,
    load_model_xml_str, reset_data, step, try_make_data,
};
use mujoco_sys_oracle::{CountingAlloc, OracleModel};

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .expect("canonical repo root")
}

/// Generate a 3-DOF ball-joint cable model with `n_bodies` dynamic bodies (`nv = 3 * n_bodies`).
/// Splits into chains of at most 250 nested bodies so C `TinyXML2`'s 500-level nesting cap is never hit.
fn make_ball_cable_xml(n_bodies: usize) -> String {
    let mut xml = String::with_capacity(n_bodies * 160 + 256);
    xml.push_str(
        "<mujoco model=\"cable_chain\">\n\
         <size memory=\"2M\"/>\n\
         <option timestep=\"0.002\" gravity=\"0 0 -9.81\"/>\n\
         <worldbody>\n",
    );
    let max_chain = 250_usize;
    let mut idx = 0_usize;
    let mut chain = 0_usize;
    while idx < n_bodies {
        let len = (n_bodies - idx).min(max_chain);
        for k in 0..len {
            let pos = if k == 0 {
                format!("0 {chain} 2")
            } else {
                "0.05 0 0".to_owned()
            };
            let _ = writeln!(
                xml,
                "<body name=\"b{idx}\" pos=\"{pos}\">\
                 <joint name=\"j{idx}\" type=\"ball\" damping=\"0.01\" stiffness=\"0.1\"/>\
                 <geom type=\"capsule\" fromto=\"0 0 0 0.05 0 0\" size=\"0.005\" mass=\"0.01\" contype=\"0\" conaffinity=\"0\"/>"
            );
            idx += 1;
        }
        for _ in 0..len {
            xml.push_str("</body>\n");
        }
        chain += 1;
    }
    xml.push_str("</worldbody>\n</mujoco>\n");
    xml
}

/// Build an XML scene using built-in mesh octree SDF (`model/mug/mug.obj`) colliding with a dynamic
/// sphere — exercises built-in SDF octree collision in both pure Rust and C without C++ plugins.
fn make_mug_sdf_xml() -> String {
    let mug_obj = repo_root().join("model/mug/mug.obj");
    format!(
        "<mujoco model=\"mug_sdf_bench\">\n\
           <option timestep=\"0.002\"/>\n\
           <asset>\n\
             <mesh name=\"mug\" file=\"{}\"/>\n\
           </asset>\n\
           <worldbody>\n\
             <geom type=\"plane\" size=\"2 2 0.1\"/>\n\
             <geom type=\"sdf\" mesh=\"mug\" pos=\"0 0 0.05\"/>\n\
             <body name=\"ball\" pos=\"0.01 0.0 0.16\">\n\
               <freejoint/>\n\
               <geom type=\"sphere\" size=\"0.025\" mass=\"0.1\"/>\n\
             </body>\n\
           </worldbody>\n\
         </mujoco>",
        mug_obj.display()
    )
}

fn verify_single_env_zero_alloc(label: &str, model: &MjModel, warmup: usize, measured: usize) {
    let mut data = try_make_data(model).unwrap_or_else(|e| panic!("{label}: try_make_data: {e}"));
    reset_data(model, &mut data);

    // Warm up one full trajectory envelope (longer than the measured window) so lazy high-water
    // capacities in `MjData` arena vectors and `MjDataScratch` settle, then reset and replay the
    // exact dynamic trajectory (preserving all Vec capacities) to assert literal 0 heap allocs.
    for _ in 0..warmup.max(measured + 10) {
        step(model, &mut data);
    }
    reset_data(model, &mut data);
    for _ in 0..10 {
        step(model, &mut data);
    }

    let ((), fwd_delta) = CountingAlloc::measure(|| {
        for _ in 0..measured {
            forward(model, &mut data);
        }
    });
    assert_eq!(
        fwd_delta.alloc_count, 0,
        "{label}: steady-state forward() performed {} heap allocs ({} bytes) over {measured} calls",
        fwd_delta.alloc_count, fwd_delta.alloc_bytes
    );

    let ((), step_delta) = CountingAlloc::measure(|| {
        for _ in 0..measured {
            step(model, &mut data);
        }
    });
    assert_eq!(
        step_delta.alloc_count, 0,
        "{label}: steady-state step() performed {} heap allocs ({} bytes) over {measured} calls",
        step_delta.alloc_count, step_delta.alloc_bytes
    );
}

#[test]
fn phase_h5_zero_steady_state_alloc_and_linear_memory() {
    let root = repo_root();

    // 1. Single-environment steady-state zero-allocation check across diverse physics regimes:
    //    rigid-body contact, 2D cloth flex, multi-body contact chain, discrete IPC, and mesh SDF.
    let single_models: Vec<(&str, MjModel, usize, usize)> = vec![
        (
            "humanoid",
            load_model_xml(root.join("model/humanoid/humanoid.xml"), None).expect("humanoid"),
            20,
            50,
        ),
        (
            "flex_flag",
            load_model_xml(root.join("model/flex/flag.xml"), None).expect("flag"),
            10,
            20,
        ),
        (
            "newton_cradle",
            load_model_xml(root.join("model/replicate/newton_cradle.xml"), None)
                .expect("newton_cradle"),
            20,
            50,
        ),
        (
            "ipc_tape_lift",
            load_model_xml(root.join("model/flex/tape_lift.xml"), None).expect("tape_lift"),
            20,
            10,
        ),
        (
            "mesh_octree_sdf",
            load_model_xml_str(&make_mug_sdf_xml(), None).expect("mug_sdf"),
            20,
            50,
        ),
    ];

    for (label, model, warmup, measured) in &single_models {
        verify_single_env_zero_alloc(label, model, *warmup, *measured);
    }

    // 2. Batched `MjBatch::step` and `MjBatch::rollout` steady-state zero-allocation check
    //    (both single-threaded and multi-threaded).
    let humanoid = &single_models[0].1;
    let nsim = 64_usize;
    let nq = usize::try_from(humanoid.nq).expect("nq >= 0");
    let rollout_steps = 5_usize;
    let mut rec_qpos = FieldData::Real(vec![0.0 as Real; nsim * rollout_steps * nq]);

    for nthread in [1_i32, 4_i32] {
        let mut batch = MjBatch::new(
            humanoid,
            nsim,
            BatchConfig {
                nthread,
                persistent: true,
            },
        )
        .expect("MjBatch::new");
        batch.reset(None, None, Stage::Acc).expect("reset");
        // Warmup a full 25-step episode + rollout so per-env scratch & arena capacities settle,
        // then reset and measure exact steady-state step() and rollout() with 0 heap allocations.
        assert_eq!(batch.step(None, 25, Stage::Acc).expect("warmup step"), 0);
        {
            let mut records = [BatchRecord::Field {
                name: "qpos",
                buf: &mut rec_qpos,
            }];
            assert_eq!(
                batch
                    .rollout(None, rollout_steps, None, &mut records)
                    .expect("warmup rollout"),
                0
            );
        }
        batch
            .reset(None, None, Stage::Acc)
            .expect("reset after warmup");

        let (step_res, step_delta) = CountingAlloc::measure(|| {
            for _ in 0..10 {
                let nfail = batch.step(None, 1, Stage::Acc).expect("step");
                assert_eq!(nfail, 0);
            }
        });
        let () = step_res;
        assert_eq!(
            step_delta.alloc_count, 0,
            "MjBatch::step (nsim={nsim}, nthread={nthread}) performed {} heap allocs ({} bytes)",
            step_delta.alloc_count, step_delta.alloc_bytes
        );

        let ((), rollout_delta) = CountingAlloc::measure(|| {
            let mut records = [BatchRecord::Field {
                name: "qpos",
                buf: &mut rec_qpos,
            }];
            let nfail = batch
                .rollout(None, rollout_steps, None, &mut records)
                .expect("rollout");
            assert_eq!(nfail, 0);
        });
        assert_eq!(
            rollout_delta.alloc_count, 0,
            "MjBatch::rollout (nsim={nsim}, nthread={nthread}) performed {} heap allocs ({} bytes)",
            rollout_delta.alloc_count, rollout_delta.alloc_bytes
        );
    }

    // 3. `O(nv)` linear `MjData` memory footprint verification at `nv = 750` and `nv = 1500`.
    let xml_750 = make_ball_cable_xml(250);
    let xml_1500 = make_ball_cable_xml(500);

    let m750 = load_model_xml_str(&xml_750, None).expect("compile nv=750");
    let m1500 = load_model_xml_str(&xml_1500, None).expect("compile nv=1500");
    assert_eq!(m750.nv, 750);
    assert_eq!(m1500.nv, 1500);

    let (d750, delta_750) = CountingAlloc::measure(|| try_make_data(&m750).expect("make_data 750"));
    let (d1500, delta_1500) =
        CountingAlloc::measure(|| try_make_data(&m1500).expect("make_data 1500"));

    // Compare against C oracle's `narena + nbuffer` sizing as well.
    let c750 = OracleModel::from_xml(&xml_750).expect("c nv=750");
    let cd750 = c750.make_data().expect("c data 750");
    let c1500 = OracleModel::from_xml(&xml_1500).expect("c nv=1500");
    let cd1500 = c1500.make_data().expect("c data 1500");

    assert_eq!(m750.narena, cd750.narena(), "nv=750 narena matches C");
    assert_eq!(m1500.narena, cd1500.narena(), "nv=1500 narena matches C");

    let bytes_750 = delta_750.net_live_bytes;
    let bytes_1500 = delta_1500.net_live_bytes;
    assert!(bytes_750 > 0 && bytes_1500 > 0);

    // Tree-sparse `O(nv)` footprint must match C's `narena + nbuffer` closely and scale linearly
    // (~2x) when doubling `nv` from 750 -> 1500, nowhere near quadratic (4x).
    assert!(
        bytes_750 < 20 * 1024 * 1024,
        "nv=750 MjData heap footprint too large: {bytes_750} bytes"
    );
    assert!(
        bytes_1500 < 38 * 1024 * 1024,
        "nv=1500 MjData heap footprint too large: {bytes_1500} bytes"
    );
    #[allow(clippy::cast_precision_loss)]
    let scale_ratio = (bytes_1500 as f64) / (bytes_750 as f64);
    assert!(
        scale_ratio < 2.1,
        "MjData memory scaled super-linearly: nv=750 -> {bytes_750} B, nv=1500 -> {bytes_1500} B (ratio {scale_ratio:.2}x)"
    );

    // Also verify a 1D `<flexcomp>` cable (`count=189` -> `nv=750`, `count=376` -> `nv=1498`) with
    // `<size memory="2M"/>` stays ~3 MB total (confirming O(nv) tree-sparse footprint vs 567 MB
    // dense matrices).
    let flex_cable_xml = |count: usize| {
        format!(
            "<mujoco model=\"flex_cable_{count}\">\n\
               <size memory=\"2M\"/>\n\
               <option timestep=\"0.002\" integrator=\"discrete\"/>\n\
               <worldbody>\n\
                 <flexcomp name=\"cable\" type=\"grid\" dim=\"1\" count=\"{count} 1 1\" spacing=\"0.02 1 1\" pos=\"0 0 1\" radius=\"0.004\" mass=\"0.1\">\n\
                   <contact condim=\"1\" selfcollide=\"none\"/>\n\
                   <edge equality=\"true\"/>\n\
                   <elasticity young=\"1e6\" shear=\"1e6\" damping=\"0.005\"/>\n\
                   <pin id=\"0 1\"/>\n\
                 </flexcomp>\n\
               </worldbody>\n\
             </mujoco>"
        )
    };
    let fm750 = load_model_xml_str(&flex_cable_xml(189), None).expect("flex cable ~750");
    let fm1500 = load_model_xml_str(&flex_cable_xml(376), None).expect("flex cable ~1500");
    assert!(fm750.nv >= 740 && fm750.nv <= 760, "nv={}", fm750.nv);
    assert!(fm1500.nv >= 1490 && fm1500.nv <= 1510, "nv={}", fm1500.nv);
    let (fd750, fdelta_750) =
        CountingAlloc::measure(|| try_make_data(&fm750).expect("flex make_data 750"));
    let (fd1500, fdelta_1500) =
        CountingAlloc::measure(|| try_make_data(&fm1500).expect("flex make_data 1500"));
    assert!(
        fdelta_750.net_live_bytes < 4 * 1024 * 1024,
        "flex cable nv={} MjData live bytes too large: {}",
        fm750.nv,
        fdelta_750.net_live_bytes
    );
    assert!(
        fdelta_1500.net_live_bytes < 6 * 1024 * 1024,
        "flex cable nv={} MjData live bytes too large: {}",
        fm1500.nv,
        fdelta_1500.net_live_bytes
    );
    assert_eq!(fd750.qpos.len(), usize::try_from(fm750.nq).expect("nq"));
    assert_eq!(fd1500.qpos.len(), usize::try_from(fm1500.nq).expect("nq"));

    // Keep data alive until after measurements.
    assert_eq!(d750.qpos.len(), usize::try_from(m750.nq).expect("nq"));
    assert_eq!(d1500.qpos.len(), usize::try_from(m1500.nq).expect("nq"));
}

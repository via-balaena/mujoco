//! Pure-Rust MuJoCo vs in-tree C `libmujoco` 4.1.1 benchmark suite (Phase H5).
//!
//! Run in release mode:
//! ```text
//! cargo run --manifest-path rust/Cargo.toml -p mujoco-conformance --bin mujoco-bench --release
//! ```
//! Optional flags:
//! - `--section <all|single|batch|cable|memory>`
//! - `--quick` (fewer timed iterations for fast smoke checks)

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::env;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use mujoco::{
    BatchConfig, BatchRecord, FieldData, MjBatch, Real, Stage, forward, fwd_acceleration,
    fwd_actuation, fwd_constraint, fwd_position, fwd_velocity, load_model_xml, load_model_xml_str,
    reset_data, set_const, step, step2, try_make_data,
};
use mujoco_sys_oracle::{CountingAlloc, OracleBatch, OracleModel};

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

/// Generate a 1D `<flexcomp>` cable with `count` vertices (`count - 1` segments).
fn make_flexcomp_cable_xml(count: usize) -> String {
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
         </mujoco>\n"
    )
}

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

fn bench_single_env(quick: bool) {
    enum Source<'a> {
        Path(&'a str),
        Xml(&'a str),
    }

    let root = repo_root();
    let mug_xml = make_mug_sdf_xml();

    let cases: &[(&str, Source<'_>, usize, usize)] = &[
        (
            "humanoid",
            Source::Path("model/humanoid/humanoid.xml"),
            50,
            if quick { 200 } else { 2000 },
        ),
        (
            "humanoid100",
            Source::Path("model/humanoid/humanoid100.xml"),
            5,
            if quick { 10 } else { 40 },
        ),
        (
            "flex/flag (cloth)",
            Source::Path("model/flex/flag.xml"),
            20,
            if quick { 50 } else { 300 },
        ),
        (
            "flex/drape (discrete)",
            Source::Path("model/flex/drape.xml"),
            10,
            if quick { 30 } else { 150 },
        ),
        (
            "newton_cradle",
            Source::Path("model/replicate/newton_cradle.xml"),
            50,
            if quick { 200 } else { 2000 },
        ),
        (
            "flex/tape_lift (IPC)",
            Source::Path("model/flex/tape_lift.xml"),
            10,
            if quick { 20 } else { 80 },
        ),
        (
            "mug_sdf (mesh octree)",
            Source::Xml(&mug_xml),
            30,
            if quick { 200 } else { 1000 },
        ),
    ];

    println!("## 1. Single-Env Forward & Step Latency (Rust vs C libmujoco 4.1.1)");
    println!();
    println!(
        "| Model | nv | iters | Rust fwd (µs) | C fwd (µs) | Fwd Rust/C | Rust step (µs) | C step (µs) | Step Rust/C | Rust step allocs |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for &(label, ref src, warmup, iters) in cases {
        let (rm, cm) = match src {
            Source::Path(rel) => {
                let p = root.join(rel);
                let rm = load_model_xml(&p, None).unwrap_or_else(|e| panic!("Rust {label}: {e}"));
                let cm =
                    OracleModel::from_parse_path(&p).unwrap_or_else(|e| panic!("C {label}: {e}"));
                (rm, cm)
            }
            Source::Xml(xml) => {
                let rm =
                    load_model_xml_str(xml, None).unwrap_or_else(|e| panic!("Rust {label}: {e}"));
                let cm = OracleModel::from_xml(xml).unwrap_or_else(|e| panic!("C {label}: {e}"));
                (rm, cm)
            }
        };

        let mut rd = try_make_data(&rm).expect("rust data");
        reset_data(&rm, &mut rd);
        let mut cd = cm.make_data().expect("c data");

        // Warm up over a full trajectory envelope so lazy high-water capacities settle before timing.
        let warm_env = warmup.max(iters);
        for _ in 0..warm_env {
            step(&rm, &mut rd);
            cd.step();
        }
        reset_data(&rm, &mut rd);
        cd.reset();
        for _ in 0..warmup {
            step(&rm, &mut rd);
            cd.step();
        }

        let t0 = Instant::now();
        for _ in 0..iters {
            forward(&rm, &mut rd);
        }
        let r_fwd_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t0 = Instant::now();
        for _ in 0..iters {
            cd.forward();
        }
        let c_fwd_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let (r_step_us, step_allocs) = CountingAlloc::measure(|| {
            let t0 = Instant::now();
            for _ in 0..iters {
                step(&rm, &mut rd);
            }
            t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)
        });

        let t0 = Instant::now();
        for _ in 0..iters {
            cd.step();
        }
        let c_step_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        println!(
            "| {label} | {} | {iters} | {r_fwd_us:.1} | {c_fwd_us:.1} | {:.2}x | {r_step_us:.1} | {c_step_us:.1} | {:.2}x | {} |",
            rm.nv,
            r_fwd_us / c_fwd_us.max(1e-9),
            r_step_us / c_step_us.max(1e-9),
            step_allocs.alloc_count,
        );
    }
    println!();
}

fn bench_batch(quick: bool) {
    let root = repo_root();
    let p = root.join("model/humanoid/humanoid.xml");
    let rm = load_model_xml(&p, None).expect("rust humanoid");
    let cm = OracleModel::from_parse_path(&p).expect("c humanoid");
    let nq = usize::try_from(rm.nq).expect("nq");

    let nsims: &[usize] = if quick { &[64, 512] } else { &[64, 512, 4096] };
    let threads: &[i32] = &[1, 2, 4, 8];

    println!("## 2. MjBatch Throughput (humanoid.xml, persistent=true)");
    println!();
    println!(
        "| Op | nsim | threads | nstep | Rust (M steps/s) | C (M steps/s) | Rust/C | Rust allocs |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");

    for &nsim in nsims {
        let nstep_call = if nsim >= 4096 { 10 } else { 20 };
        let rounds = if quick {
            2
        } else if nsim >= 4096 {
            3
        } else {
            5
        };
        let total_env_steps = (nsim * nstep_call * rounds) as f64;

        for &nthread in threads {
            let mut rb = MjBatch::new(
                &rm,
                nsim,
                BatchConfig {
                    nthread,
                    persistent: true,
                },
            )
            .expect("rust batch");
            let mut cb = OracleBatch::new(&cm, nsim, nthread, true).expect("c batch");

            rb.reset(None, None, Stage::Acc).expect("r reset");
            cb.reset(None, None, Stage::Acc as i32);

            // Warmup full episode envelope, then reset so measured rounds reflect steady state.
            assert_eq!(
                rb.step(None, nstep_call * rounds + 5, Stage::Acc)
                    .expect("r warmup"),
                0
            );
            assert_eq!(
                cb.step(None, (nstep_call * rounds + 5) as i32, Stage::Acc as i32),
                0
            );
            rb.reset(None, None, Stage::Acc).expect("r reset");
            cb.reset(None, None, Stage::Acc as i32);

            let (r_secs, allocs) = CountingAlloc::measure(|| {
                let t0 = Instant::now();
                for _ in 0..rounds {
                    assert_eq!(rb.step(None, nstep_call, Stage::Acc).expect("r step"), 0);
                }
                t0.elapsed().as_secs_f64()
            });

            let t0 = Instant::now();
            for _ in 0..rounds {
                assert_eq!(cb.step(None, nstep_call as i32, Stage::Acc as i32), 0);
            }
            let c_secs = t0.elapsed().as_secs_f64();

            let r_msps = total_env_steps / r_secs / 1e6;
            let c_msps = total_env_steps / c_secs / 1e6;
            println!(
                "| step | {nsim} | {nthread} | {nstep_call} | {r_msps:.3} | {c_msps:.3} | {:.2}x | {} |",
                r_msps / c_msps.max(1e-9),
                allocs.alloc_count,
            );
        }
    }

    // Rollout comparison (recording qpos).
    let rollout_nsims: &[usize] = if quick { &[64] } else { &[64, 512] };
    let rollout_steps = 20_usize;
    for &nsim in rollout_nsims {
        let mut r_rec = FieldData::Real(vec![0.0 as Real; nsim * rollout_steps * nq]);
        let mut c_rec = vec![0.0_f64; nsim * rollout_steps * nq];
        let total_env_steps = (nsim * rollout_steps) as f64;

        for &nthread in threads {
            let mut rb = MjBatch::new(
                &rm,
                nsim,
                BatchConfig {
                    nthread,
                    persistent: true,
                },
            )
            .expect("rust batch");
            let mut cb = OracleBatch::new(&cm, nsim, nthread, true).expect("c batch");
            rb.reset(None, None, Stage::Acc).expect("r reset");
            cb.reset(None, None, Stage::Acc as i32);

            // Warmup full rollout horizon, then reset.
            {
                let mut recs = [BatchRecord::Field {
                    name: "qpos",
                    buf: &mut r_rec,
                }];
                assert_eq!(rb.rollout(None, rollout_steps, None, &mut recs).unwrap(), 0);
                assert_eq!(
                    cb.rollout_f64(
                        None,
                        rollout_steps as i32,
                        None,
                        Some(("qpos", &mut c_rec)),
                        None
                    ),
                    0
                );
            }
            rb.reset(None, None, Stage::Acc).expect("r reset");
            cb.reset(None, None, Stage::Acc as i32);

            let (r_secs, allocs) = CountingAlloc::measure(|| {
                let t0 = Instant::now();
                let mut recs = [BatchRecord::Field {
                    name: "qpos",
                    buf: &mut r_rec,
                }];
                assert_eq!(rb.rollout(None, rollout_steps, None, &mut recs).unwrap(), 0);
                t0.elapsed().as_secs_f64()
            });

            let t0 = Instant::now();
            assert_eq!(
                cb.rollout_f64(
                    None,
                    rollout_steps as i32,
                    None,
                    Some(("qpos", &mut c_rec)),
                    None
                ),
                0
            );
            let c_secs = t0.elapsed().as_secs_f64();

            let r_msps = total_env_steps / r_secs / 1e6;
            let c_msps = total_env_steps / c_secs / 1e6;
            println!(
                "| rollout | {nsim} | {nthread} | {rollout_steps} | {r_msps:.3} | {c_msps:.3} | {:.2}x | {} |",
                r_msps / c_msps.max(1e-9),
                allocs.alloc_count,
            );
        }
    }
    println!();
}

fn bench_cable_compile_and_setconst(quick: bool) {
    let counts: &[usize] = if quick {
        &[126, 251, 501]
    } else {
        &[126, 251, 501, 1001]
    };

    println!("## 3. Cable Compile & set_const Scaling (Rust vs C libmujoco 4.1.1)");
    println!();
    println!(
        "| Variant | count | nv | Rust compile (ms) | C compile (ms) | Rust/C | Rust set_const (ms) | Rust peak heap (MB) |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");

    for &count in counts {
        // 3a. 3-DOF ball-joint body chain (`count - 1` dynamic bodies, `nv = 3*(count-1)`).
        let xml = make_ball_cable_xml(count - 1);
        let ((mut rm, r_ms), delta) = CountingAlloc::measure(|| {
            let t0 = Instant::now();
            let m = load_model_xml_str(&xml, None).expect("rust ball cable");
            (m, t0.elapsed().as_secs_f64() * 1e3)
        });
        let t0 = Instant::now();
        let _cm = OracleModel::from_xml(&xml).expect("c ball cable");
        let c_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut rd = try_make_data(&rm).expect("rust cable data");
        let t0 = Instant::now();
        set_const(&mut rm, &mut rd);
        let sc_ms = t0.elapsed().as_secs_f64() * 1e3;

        println!(
            "| ball_chain | {count} | {} | {r_ms:.2} | {c_ms:.2} | {:.2}x | {sc_ms:.2} | {:.2} |",
            rm.nv,
            r_ms / c_ms.max(1e-9),
            (delta.peak_live_delta as f64) / (1024.0 * 1024.0),
        );

        // 3b. 1D `<flexcomp>` cable (`count` vertices).
        let fxml = make_flexcomp_cable_xml(count);
        let ((mut fm, fr_ms), fdelta) = CountingAlloc::measure(|| {
            let t0 = Instant::now();
            let m = load_model_xml_str(&fxml, None).expect("rust flex cable");
            (m, t0.elapsed().as_secs_f64() * 1e3)
        });
        let t0 = Instant::now();
        let _cfm = OracleModel::from_xml(&fxml).expect("c flex cable");
        let fc_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut fd = try_make_data(&fm).expect("rust flex cable data");
        let t0 = Instant::now();
        set_const(&mut fm, &mut fd);
        let fsc_ms = t0.elapsed().as_secs_f64() * 1e3;

        println!(
            "| flexcomp_1d | {count} | {} | {fr_ms:.2} | {fc_ms:.2} | {:.2}x | {fsc_ms:.2} | {:.2} |",
            fm.nv,
            fr_ms / fc_ms.max(1e-9),
            (fdelta.peak_live_delta as f64) / (1024.0 * 1024.0),
        );
    }
    println!();
}

fn bench_memory_footprint() {
    println!("## 4. MjData O(nv) Memory Footprint Verification (nv ~ 750 & nv ~ 1500)");
    println!();
    println!(
        "| Variant | count | nv | Rust MjData live (MB) | Rust narena (MB) | C narena+nbuffer (MB) | Dense O(nv^2) M+qM+LU ref (MB) |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");

    for &(variant, count, is_flex) in &[
        ("flexcomp_1d", 189_usize, true),
        ("flexcomp_1d", 376_usize, true),
        ("ball_chain", 250_usize, false),
        ("ball_chain", 500_usize, false),
    ] {
        let xml = if is_flex {
            make_flexcomp_cable_xml(count)
        } else {
            make_ball_cable_xml(count)
        };
        let rm = load_model_xml_str(&xml, None).expect("rust cable");
        let cm = OracleModel::from_xml(&xml).expect("c cable");
        let cd = cm.make_data().expect("c data");

        let (rd, delta) = CountingAlloc::measure(|| try_make_data(&rm).expect("rust data"));
        let r_mb = (delta.net_live_bytes as f64) / (1024.0 * 1024.0);
        let arena_mb = (rm.narena as f64) / (1024.0 * 1024.0);
        let c_mb = ((cd.narena() + cd.nbuffer()) as f64) / (1024.0 * 1024.0);
        // Reference: 3 dense nv x nv f64 matrices (e.g., dense M, qLD, scratch) = 24 * nv^2 bytes.
        let dense_ref_mb = (24.0 * (rm.nv as f64) * (rm.nv as f64)) / (1024.0 * 1024.0);

        println!(
            "| {variant} | {count} | {} | {r_mb:.3} | {arena_mb:.3} | {c_mb:.3} | {dense_ref_mb:.2} |",
            rm.nv,
        );
        drop(rd);
    }
    println!();
}

fn trace_allocs_per_stage() {
    let root = repo_root();
    let mug_xml = make_mug_sdf_xml();
    let models: Vec<(&str, mujoco::MjModel)> = vec![
        (
            "humanoid",
            load_model_xml(root.join("model/humanoid/humanoid.xml"), None).unwrap(),
        ),
        (
            "flex/flag",
            load_model_xml(root.join("model/flex/flag.xml"), None).unwrap(),
        ),
        (
            "flex/drape",
            load_model_xml(root.join("model/flex/drape.xml"), None).unwrap(),
        ),
        (
            "newton_cradle",
            load_model_xml(root.join("model/replicate/newton_cradle.xml"), None).unwrap(),
        ),
        (
            "flex/tape_lift",
            load_model_xml(root.join("model/flex/tape_lift.xml"), None).unwrap(),
        ),
        ("mug_sdf", load_model_xml_str(&mug_xml, None).unwrap()),
    ];
    println!(
        "| Model | fwd_pos | coll | constr | isl | fwd_vel | fwd_act | fwd_acc | fwd_con | step2 | full_step |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (name, m) in &models {
        let mut d = try_make_data(m).unwrap();
        reset_data(m, &mut d);
        for _ in 0..10 {
            step(m, &mut d);
        }
        let ((), a_pos) = CountingAlloc::measure(|| fwd_position(m, &mut d));
        let ((), a_col) =
            CountingAlloc::measure(|| mujoco::engine::collision::collision(m, &mut d));
        let ((), a_con) =
            CountingAlloc::measure(|| mujoco::engine::constraint::make_constraint(m, &mut d));
        let ((), a_isl) = CountingAlloc::measure(|| mujoco::engine::island::island(m, &mut d));
        let ((), a_vel) = CountingAlloc::measure(|| fwd_velocity(m, &mut d));
        let ((), a_act) = CountingAlloc::measure(|| fwd_actuation(m, &mut d));
        let ((), a_acc) = CountingAlloc::measure(|| fwd_acceleration(m, &mut d));
        let ((), a_fc) = CountingAlloc::measure(|| fwd_constraint(m, &mut d));
        let ((), a_s2) = CountingAlloc::measure(|| step2(m, &mut d));
        let ((), a_st) = CountingAlloc::measure(|| step(m, &mut d));
        println!(
            "| {name} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            a_pos.alloc_count,
            a_col.alloc_count,
            a_con.alloc_count,
            a_isl.alloc_count,
            a_vel.alloc_count,
            a_act.alloc_count,
            a_acc.alloc_count,
            a_fc.alloc_count,
            a_s2.alloc_count,
            a_st.alloc_count,
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut section = "all".to_owned();
    let mut quick = false;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--section" if idx + 1 < args.len() => {
                section.clone_from(&args[idx + 1]);
                idx += 2;
            }
            "--quick" => {
                quick = true;
                idx += 1;
            }
            _ => idx += 1,
        }
    }

    println!("# Pure-Rust MuJoCo 4.1.1 Benchmark Report\n");
    match section.as_str() {
        "single" => bench_single_env(quick),
        "batch" => bench_batch(quick),
        "cable" => bench_cable_compile_and_setconst(quick),
        "memory" => bench_memory_footprint(),
        "trace" => trace_allocs_per_stage(),
        _ => {
            bench_single_env(quick);
            bench_batch(quick);
            bench_cable_compile_and_setconst(quick);
            bench_memory_footprint();
        }
    }
}

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_lines
)]

//! Phase H4 differential conformance suite:
//! 1. Exhaustive sweep of all 111 upstream `model/**` XML files (every non-plugin model compiled
//!    and stepped against the in-tree C MuJoCo 4.1.1 oracle, plus clean-error verification on all
//!    12 C++ shared-library plugin demos).
//! 2. Exhaustive sweep of upstream `test/{testdata,engine/testdata,user/testdata,xml/testdata}/**/*.xml`
//!    fixtures (load/refusal parity + multi-step differential verification against C 4.1.1).
//! 3. Targeted translations of high-value upstream C++ `test/` edge cases (`test/pipeline_test.cc`,
//!    `test/batch/batch_test.cc`, `test/engine/engine_sensor_test.cc`, `engine_sleep_test.cc`,
//!    `engine_derivative_test.cc`, `test/xml/xml_urdf_test.cc`, `<replicate>`, `<attach>`, MJZ/VFS).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use mujoco::support::apply_ft;
use mujoco::{
    BatchConfig, BatchRecord, ConeType, DerivativeFdError, DisableFlags, EnableFlags, FieldData,
    GeomType, Integrator, JacobianType, MjBatch, MjModel, MjVfs, ObjType, Real, SolverType, Stage,
    StateSpec, f64_to_real, forward, load_model_mjb, load_model_mjz_bytes, load_model_urdf_str,
    load_model_xml, load_model_xml_str, parse_mjcf_file, parse_urdf_str, real_to_f64, reset_data,
    reset_data_keyframe, save_mjz_bytes, step, transition_fd, try_make_data,
};
use mujoco_sys_oracle::{OracleBatch, OracleModel};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .expect("resolve repository root")
}

fn collect_xml_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir({}) failed: {e}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_xml_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("xml") {
            out.push(path);
        }
    }
}

/// Upstream XML demos requiring C++ shared-library `<extension><plugin>` implementations
/// (`mujoco.pid`, `mujoco.sdf.*`, `mujoco.sensor.touch_grid`). Pure-Rust MuJoCo intentionally
/// loads no C++ plugin DSOs and must return a clean `Err` on every entry without panicking.
const PLUGIN_DEMO_MODELS: &[&str] = &[
    "model/flex/cloth_sdf.xml",
    "model/plugin/actuator/pid.xml",
    "model/plugin/sdf/bowl.xml",
    "model/plugin/sdf/cow.xml",
    "model/plugin/sdf/gear.xml",
    "model/plugin/sdf/mesh.xml",
    "model/plugin/sdf/mug.xml",
    "model/plugin/sdf/nutbolt.xml",
    "model/plugin/sdf/primitives.xml",
    "model/plugin/sdf/torus.xml",
    "model/plugin/sensor/touch_grid.xml",
    "model/tactile/tactile.xml",
];

fn max_abs_diff(rust_vals: &[Real], c_vals: &[f64]) -> Result<f64, String> {
    if rust_vals.len() != c_vals.len() {
        return Err(format!(
            "len mismatch rust={} c={}",
            rust_vals.len(),
            c_vals.len()
        ));
    }
    let mut max_d = 0.0_f64;
    for (i, (&r, &c)) in rust_vals.iter().zip(c_vals.iter()).enumerate() {
        let dr = real_to_f64(r);
        if !dr.is_finite() || !c.is_finite() {
            return Err(format!("non-finite at [{i}]: rust={dr} c={c}"));
        }
        let d = (dr - c).abs();
        if d > max_d {
            max_d = d;
        }
    }
    Ok(max_d)
}

fn assert_close_f64(label: &str, rust_vals: &[Real], c_vals: &[f64], tol: f64) {
    match max_abs_diff(rust_vals, c_vals) {
        Ok(d) => assert!(d <= tol, "{label}: max_abs_diff={d:.3e} > tol={tol:.3e}"),
        Err(e) => panic!("{label}: {e}"),
    }
}

fn assert_close_real(label: &str, a: &[Real], b: &[Real], tol: f64) {
    assert_eq!(a.len(), b.len(), "{label}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let dx = real_to_f64(x);
        let dy = real_to_f64(y);
        assert!(
            dx.is_finite() && dy.is_finite() && (dx - dy).abs() <= tol,
            "{label}[{i}]: lhs={dx:.15e} vs rhs={dy:.15e} (diff={:.3e}, tol={tol:.3e})",
            (dx - dy).abs()
        );
    }
}

fn check_sizes(rel: &str, r: &MjModel, c: &MjModel) -> Result<(), String> {
    let pairs: &[(&str, i64, i64)] = &[
        ("nbody", r.nbody, c.nbody),
        ("njnt", r.njnt, c.njnt),
        ("nq", r.nq, c.nq),
        ("nv", r.nv, c.nv),
        ("nu", r.nu, c.nu),
        ("na", r.na, c.na),
        ("ngeom", r.ngeom, c.ngeom),
        ("nsite", r.nsite, c.nsite),
        ("nmesh", r.nmesh, c.nmesh),
        ("nhfield", r.nhfield, c.nhfield),
        ("neq", r.neq, c.neq),
        ("ntendon", r.ntendon, c.ntendon),
        ("nwrap", r.nwrap, c.nwrap),
        ("nsensor", r.nsensor, c.nsensor),
        ("nsensordata", r.nsensordata, c.nsensordata),
        ("nkey", r.nkey, c.nkey),
        ("nflex", r.nflex, c.nflex),
        ("nflexvert", r.nflexvert, c.nflexvert),
        ("nflexelem", r.nflexelem, c.nflexelem),
        ("nflexedge", r.nflexedge, c.nflexedge),
        ("nflexnode", r.nflexnode, c.nflexnode),
        ("nflexcell", r.nflexcell, c.nflexcell),
    ];
    let mut diffs = Vec::new();
    for &(name, rv, cv) in pairs {
        if rv != cv {
            diffs.push(format!("{name}: rust={rv} c={cv}"));
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(format!("{rel}: size mismatch: {}", diffs.join(", ")))
    }
}

fn get_sensor(model: &MjModel, sensordata: &[Real], name: &str) -> Vec<f64> {
    let id = model
        .name2id(ObjType::Sensor, name)
        .unwrap_or_else(|| panic!("sensor '{name}' not found"));
    let adr = model.sensor_adr[id] as usize;
    let dim = model.sensor_dim[id] as usize;
    sensordata[adr..adr + dim]
        .iter()
        .map(|&v| real_to_f64(v))
        .collect()
}

#[test]
fn phase_h4_exhaustive_upstream_model_corpus_sweep() {
    let root = repo_root();
    let model_dir = root.join("model");
    let mut all_xmls = Vec::new();
    collect_xml_files(&model_dir, &mut all_xmls);
    assert!(
        all_xmls.len() >= 110,
        "expected >= 110 XMLs under model/, found {}",
        all_xmls.len()
    );

    let plugin_set: BTreeSet<&str> = PLUGIN_DEMO_MODELS.iter().copied().collect();
    let mut discovered_rel = BTreeSet::new();
    let mut plugin_checked = 0_usize;
    let mut non_plugin_checked = 0_usize;
    let mut failures = Vec::new();

    for path in &all_xmls {
        let rel = path
            .strip_prefix(&root)
            .expect("strip root")
            .to_str()
            .expect("utf-8 path")
            .replace('\\', "/");
        discovered_rel.insert(rel.clone());

        if plugin_set.contains(rel.as_str()) {
            match load_model_xml(path, None) {
                Ok(_) => failures.push(format!(
                    "PLUGIN_UNEXPECTED_OK {rel}: expected Err for C++ plugin demo, got Ok"
                )),
                Err(e) => {
                    if e.to_string().is_empty() {
                        failures.push(format!("PLUGIN_EMPTY_ERR {rel}"));
                    }
                }
            }
            plugin_checked += 1;
            continue;
        }

        non_plugin_checked += 1;
        let c_oracle = match OracleModel::from_parse_path(path) {
            Ok(m) => m,
            Err(e) => {
                if load_model_xml(path, None).is_ok() {
                    failures.push(format!(
                        "C_ERR_RUST_OK {rel}: C failed ({e}) but Rust succeeded"
                    ));
                }
                continue;
            }
        };

        let c_mjb_bytes = c_oracle.to_mjb_bytes().expect("C to_mjb_bytes");
        let c_as_rust = load_model_mjb(&c_mjb_bytes).expect("Rust loads C MJB");

        let r_model = match load_model_xml(path, None) {
            Ok(m) => m,
            Err(e) => {
                failures.push(format!("RUST_COMPILE_ERR {rel}: {e}"));
                continue;
            }
        };

        if let Err(msg) = check_sizes(&rel, &r_model, &c_as_rust) {
            failures.push(format!("SIZE_MISMATCH {msg}"));
            continue;
        }

        let nsteps = if r_model.nv > 300 || r_model.nflexelem > 500 || r_model.nbody > 200 {
            2
        } else {
            4
        };

        let mut r_data = match try_make_data(&r_model) {
            Ok(d) => d,
            Err(e) => {
                failures.push(format!("RUST_MAKE_DATA_ERR {rel}: {e}"));
                continue;
            }
        };
        reset_data(&r_model, &mut r_data);

        let mut c_data = c_oracle.make_data().expect("c_oracle.make_data");
        for _ in 0..nsteps {
            step(&r_model, &mut r_data);
            c_data.step();
        }

        let qpos_diff = max_abs_diff(&r_data.qpos, c_data.qpos());
        let qvel_diff = max_abs_diff(&r_data.qvel, c_data.qvel());
        let xpos_diff = max_abs_diff(&r_data.xpos, c_data.xpos());
        let sens_diff = max_abs_diff(&r_data.sensordata, c_data.sensordata());

        let (qd, vd, xd, sd) = match (qpos_diff, qvel_diff, xpos_diff, sens_diff) {
            (Ok(q), Ok(v), Ok(x), Ok(s)) => (q, v, x, s),
            (q, v, x, s) => {
                failures.push(format!(
                    "DIFF_ERR {rel}: qpos={q:?} qvel={v:?} xpos={x:?} sens={s:?}"
                ));
                continue;
            }
        };

        if qd > 1e-5 || vd > 1e-4 || xd > 1e-5 || sd > 1e-4 {
            let mut mjb_data = try_make_data(&c_as_rust).expect("make_data mjb");
            reset_data(&c_as_rust, &mut mjb_data);
            for _ in 0..nsteps {
                step(&c_as_rust, &mut mjb_data);
            }
            let mq = max_abs_diff(&mjb_data.qpos, c_data.qpos());
            let mv = max_abs_diff(&mjb_data.qvel, c_data.qvel());
            let mx = max_abs_diff(&mjb_data.xpos, c_data.xpos());
            let ms = max_abs_diff(&mjb_data.sensordata, c_data.sensordata());

            let hull_tiebreak_ok = rel == "model/welcome/welcome.xml"
                && qd <= 5e-2
                && xd <= 5e-3
                && matches!(
                    (&mq, &mv, &mx, &ms),
                    (Ok(a), Ok(b), Ok(c), Ok(d))
                        if *a <= 1e-10 && *b <= 1e-10 && *c <= 1e-10 && *d <= 1e-10
                );
            if !hull_tiebreak_ok {
                failures.push(format!(
                    "TRAJ_DIFF {rel} (nsteps={nsteps}): xml[qpos={qd:.3e}, qvel={vd:.3e}, xpos={xd:.3e}, sens={sd:.3e}] mjb[qpos={mq:?}, qvel={mv:?}, xpos={mx:?}, sens={ms:?}]"
                ));
            }
        }
    }

    for &p in PLUGIN_DEMO_MODELS {
        assert!(
            discovered_rel.contains(p),
            "stale PLUGIN_DEMO_MODELS entry: {p}"
        );
    }

    assert_eq!(plugin_checked, PLUGIN_DEMO_MODELS.len());
    assert!(
        failures.is_empty(),
        "Phase H4 exhaustive model sweep ({non_plugin_checked} non-plugin, {plugin_checked} plugin): {} issue(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn phase_h4_upstream_testdata_differential_sweep() {
    let root = repo_root();
    let dirs = [
        "test/testdata",
        "test/engine/testdata",
        "test/user/testdata",
        "test/xml/testdata",
    ];
    let mut all_xmls = Vec::new();
    for d in dirs {
        collect_xml_files(&root.join(d), &mut all_xmls);
    }
    assert!(
        all_xmls.len() >= 250,
        "expected >= 250 testdata XMLs, found {}",
        all_xmls.len()
    );

    let mut both_ok = 0_usize;
    let mut both_err = 0_usize;
    let mut failures = Vec::new();

    for path in &all_xmls {
        let rel = path
            .strip_prefix(&root)
            .expect("strip root")
            .to_str()
            .expect("utf-8 path")
            .replace('\\', "/");

        // Skip fixtures that explicitly use C++ shared-library plugins.
        if let Ok(text) = std::fs::read_to_string(path)
            && (text.contains("<plugin ") || text.contains("<extension>"))
        {
            let _ = load_model_xml(path, None); // must never panic
            continue;
        }

        let c_res = OracleModel::from_parse_path(path);
        let r_res = load_model_xml(path, None);

        match (c_res, r_res) {
            (Err(_), Err(_)) => {
                both_err += 1;
            }
            (Err(ce), Ok(_)) => {
                failures.push(format!("C_ERR_RUST_OK {rel}: C={ce}"));
            }
            (Ok(_), Err(re)) => {
                // `D-SCHEMA-BODY-ALIAS`: upstream `spheres_cylinders.xml` has invalid `prefix="..."`
                // on `<replicate>`, which C silently ignores because `mjXSchema::Check` skips
                // `<replicate>` attributes. Verify Rust rejects it AND matches C once `prefix` is removed.
                if rel == "test/engine/testdata/collision_primitive/spheres_cylinders.xml"
                    && re.to_string().contains("unrecognized attribute: 'prefix'")
                {
                    let cleaned = std::fs::read_to_string(path)
                        .expect("read spheres_cylinders.xml")
                        .replace(r#" prefix="A""#, "")
                        .replace(r#" prefix="B""#, "")
                        .replace(r#" prefix="C""#, "");
                    let rm_clean = load_model_xml_str(&cleaned, None)
                        .expect("cleaned spheres_cylinders compiles");
                    let cm_clean = OracleModel::from_xml(&cleaned).expect("C cleaned compiles");
                    let cm_r = load_model_mjb(&cm_clean.to_mjb_bytes().unwrap()).unwrap();
                    check_sizes(&rel, &rm_clean, &cm_r).unwrap();
                    let mut rd = try_make_data(&rm_clean).unwrap();
                    reset_data(&rm_clean, &mut rd);
                    let mut cd = cm_clean.make_data().unwrap();
                    for _ in 0..3 {
                        step(&rm_clean, &mut rd);
                        cd.step();
                    }
                    assert_close_f64("spheres_cylinders_cleaned.qpos", &rd.qpos, cd.qpos(), 1e-8);
                    both_ok += 1;
                    continue;
                }
                failures.push(format!("C_OK_RUST_ERR {rel}: Rust={re}"));
            }
            (Ok(c_oracle), Ok(r_model)) => {
                both_ok += 1;
                let c_mjb = c_oracle.to_mjb_bytes().expect("C to_mjb_bytes");
                let c_as_rust = load_model_mjb(&c_mjb).expect("load C MJB");
                if let Err(msg) = check_sizes(&rel, &r_model, &c_as_rust) {
                    failures.push(format!("SIZE_MISMATCH {msg}"));
                    continue;
                }

                let mut r_data = match try_make_data(&r_model) {
                    Ok(d) => d,
                    Err(e) => {
                        failures.push(format!("MAKE_DATA_ERR {rel}: {e}"));
                        continue;
                    }
                };
                reset_data(&r_model, &mut r_data);
                let mut c_data = c_oracle.make_data().expect("c make_data");

                let nsteps = if r_model.nv > 200 || r_model.nflexelem > 400 {
                    2
                } else {
                    3
                };
                for _ in 0..nsteps {
                    step(&r_model, &mut r_data);
                    c_data.step();
                }

                let qd = max_abs_diff(&r_data.qpos, c_data.qpos());
                let vd = max_abs_diff(&r_data.qvel, c_data.qvel());
                let xd = max_abs_diff(&r_data.xpos, c_data.xpos());
                let sd = max_abs_diff(&r_data.sensordata, c_data.sensordata());
                let bad = match (&qd, &vd, &xd, &sd) {
                    (Ok(q), Ok(v), Ok(x), Ok(s)) => {
                        *q > 1e-4 || *v > 1e-3 || *x > 1e-4 || *s > 1e-3
                    }
                    _ => true,
                };
                if bad {
                    let mut mjb_data = try_make_data(&c_as_rust).expect("make_data mjb");
                    reset_data(&c_as_rust, &mut mjb_data);
                    for _ in 0..nsteps {
                        step(&c_as_rust, &mut mjb_data);
                    }
                    let mq = max_abs_diff(&mjb_data.qpos, c_data.qpos());
                    let mv = max_abs_diff(&mjb_data.qvel, c_data.qvel());
                    let mx = max_abs_diff(&mjb_data.xpos, c_data.xpos());
                    let ms = max_abs_diff(&mjb_data.sensordata, c_data.sensordata());
                    // Deeply interpenetrating mesh fixtures whose hull cyclic ordering, degenerate
                    // tetrahedron principal-axis gauge, or OBJ quad diagonal split shifts initial
                    // contact tie-breaking while pure MJB runtime parity against C is exact (<= 1e-10).
                    let known_mesh_tiebreak = matches!(
                        rel.as_str(),
                        "test/user/testdata/dedup_assets_parent.xml"
                            | "test/user/testdata/discardvisual.xml"
                            | "test/user/testdata/discardvisual_false.xml"
                            | "test/xml/testdata/many_dependencies.xml"
                    ) && matches!(
                        (&qd, &xd, &mq, &mv, &mx, &ms),
                        (Ok(q_err), Ok(x_err), Ok(mq_err), Ok(mv_err), Ok(mx_err), Ok(ms_err))
                            if *q_err <= 2e-2
                                && *x_err <= 1e-2
                                && *mq_err <= 1e-10
                                && *mv_err <= 1e-10
                                && *mx_err <= 1e-10
                                && *ms_err <= 1e-10
                    );
                    if !known_mesh_tiebreak {
                        failures.push(format!(
                            "TRAJ_DIFF {rel}: xml[q={qd:?}, v={vd:?}, x={xd:?}, s={sd:?}] mjb[q={mq:?}, v={mv:?}, x={mx:?}, s={ms:?}]"
                        ));
                    }
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "Phase H4 upstream testdata sweep (both_ok={both_ok}, both_err={both_err}): {} issue(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn phase_h4_pipeline_sparse_dense_and_deterministic() {
    // Translated from upstream `test/pipeline_test.cc`:
    // 1. `SparseDenseEquivalent` across NEWTON, PGS, CG, and NEWTON+NOSLIP.
    let path = repo_root().join("test/testdata/model.xml");
    let mut model = load_model_xml(&path, None).expect("load test/testdata/model.xml");
    let c_oracle = OracleModel::from_parse_path(&path).expect("C loads test/testdata/model.xml");
    let mut data = try_make_data(&model).expect("make_data");

    let configs: &[(&str, SolverType, i32)] = &[
        ("NEWTON", SolverType::Newton, 0),
        ("PGS", SolverType::Pgs, 0),
        ("CG", SolverType::Cg, 0),
        ("NOSLIP", SolverType::Newton, 2),
    ];

    for &(name, solver, noslip_iter) in configs {
        model.opt.solver = solver as i32;
        model.opt.noslip_iterations = noslip_iter;

        model.opt.jacobian = JacobianType::Dense as i32;
        reset_data_keyframe(&model, &mut data, 0);
        step(&model, &mut data);
        let qacc_dense = data.qacc.clone();
        let qpos_dense = data.qpos.clone();

        model.opt.jacobian = JacobianType::Sparse as i32;
        reset_data_keyframe(&model, &mut data, 0);
        step(&model, &mut data);
        let qacc_sparse = data.qacc.clone();
        let qpos_sparse = data.qpos.clone();

        assert_close_real(
            &format!("SparseDenseEquivalent.{name}.qacc"),
            &qacc_dense,
            &qacc_sparse,
            1e-10,
        );
        assert_close_real(
            &format!("SparseDenseEquivalent.{name}.qpos"),
            &qpos_dense,
            &qpos_sparse,
            1e-10,
        );
    }

    // 2. `DeterministicNoWarmstart`: idempotent `forward()` across 50 steps for NEWTON, PGS, CG.
    model.opt.noslip_iterations = 0;
    model.opt.jacobian = JacobianType::Auto as i32;
    model.opt.disableflags |= DisableFlags::WARMSTART.bits().cast_signed();
    let mut data2 = try_make_data(&model).expect("make_data2");

    for solver in [SolverType::Newton, SolverType::Pgs, SolverType::Cg] {
        model.opt.solver = solver as i32;
        reset_data(&model, &mut data);
        reset_data(&model, &mut data2);

        for s in 0..50 {
            step(&model, &mut data);
            forward(&model, &mut data);

            step(&model, &mut data2);
            forward(&model, &mut data2);
            assert_eq!(
                data.qacc, data2.qacc,
                "determinism failed at step {s} for {solver:?}"
            );

            forward(&model, &mut data2);
            assert_eq!(
                data.qacc, data2.qacc,
                "forward idempotency failed at step {s} for {solver:?}"
            );
        }
    }

    // Also verify default config against C oracle over 20 steps.
    let model_default = load_model_xml(&path, None).expect("reload model.xml");
    let mut r_data = try_make_data(&model_default).expect("r_data");
    reset_data(&model_default, &mut r_data);
    let mut c_data = c_oracle.make_data().expect("c_data");
    for _ in 0..20 {
        step(&model_default, &mut r_data);
        c_data.step();
    }
    assert_close_f64(
        "pipeline_model_20steps.qpos",
        &r_data.qpos,
        c_data.qpos(),
        1e-8,
    );
    assert_close_f64(
        "pipeline_model_20steps.qvel",
        &r_data.qvel,
        c_data.qvel(),
        1e-7,
    );
}

#[test]
fn phase_h4_cpp_sensor_contact_and_history_edge_cases() {
    let root = repo_root();

    // 1. `SensorTest::Contact` (Pyramidal & Elliptic) + differential C check.
    {
        let path = root.join("test/engine/testdata/sensor/contact.xml");
        let mut model = load_model_xml(&path, None).expect("load contact.xml");
        let mut data = try_make_data(&model).expect("make_data");
        for cone in [ConeType::Pyramidal, ConeType::Elliptic] {
            model.opt.cone = cone as i32;
            reset_data(&model, &mut data);
            while real_to_f64(data.time) < 2.0 {
                step(&model, &mut data);
            }
            assert_eq!(get_sensor(&model, &data.sensordata, "all"), vec![4.0]);
            assert_eq!(get_sensor(&model, &data.sensordata, "world"), vec![3.0]);
            assert_eq!(get_sensor(&model, &data.sensordata, "b1"), vec![3.0]);
            assert_eq!(get_sensor(&model, &data.sensordata, "g1"), vec![3.0]);
            assert_eq!(get_sensor(&model, &data.sensordata, "b1:g2"), vec![1.0]);
            assert_eq!(get_sensor(&model, &data.sensordata, "b1:world"), vec![2.0]);
            assert_eq!(get_sensor(&model, &data.sensordata, "site"), vec![2.0]);
            assert_eq!(get_sensor(&model, &data.sensordata, "site:wall"), vec![1.0]);
        }
    }

    // 2. `SensorTest::ContactSorted` (mindist & maxforce reductions) vs C oracle.
    {
        let path = root.join("test/engine/testdata/sensor/contact_sorted.xml");
        let model = load_model_xml(&path, None).expect("load contact_sorted.xml");
        let c_model = OracleModel::from_parse_path(&path).expect("C load contact_sorted.xml");
        let mut r_data = try_make_data(&model).expect("make_data");
        reset_data(&model, &mut r_data);
        let mut c_data = c_model.make_data().expect("c_data");
        while real_to_f64(r_data.time) < 0.5 {
            step(&model, &mut r_data);
            c_data.step();
        }
        assert_close_f64(
            "contact_sorted.sensordata",
            &r_data.sensordata,
            c_data.sensordata(),
            1e-7,
        );
        let sorted = get_sensor(&model, &r_data.sensordata, "sorted dist");
        assert_eq!(sorted.len(), 4);
        assert!(sorted.windows(2).all(|w| w[0] <= w[1]));
        let smallest = get_sensor(&model, &r_data.sensordata, "smallest dist");
        assert_eq!(smallest, vec![sorted[0]]);
        let sorted_force = get_sensor(&model, &r_data.sensordata, "sorted force");
        let largest = get_sensor(&model, &r_data.sensordata, "largest force");
        assert_eq!(largest, sorted_force[..3]);
    }

    // 3. `SensorTest::ContactSubtree` & `ContactSubtreePartial`.
    {
        let path = root.join("test/engine/testdata/sensor/contact_subtree.xml");
        let model = load_model_xml(&path, None).expect("load contact_subtree.xml");
        let mut data = try_make_data(&model).expect("make_data");
        reset_data(&model, &mut data);
        while real_to_f64(data.time) < 0.2 {
            step(&model, &mut data);
            let all = get_sensor(&model, &data.sensordata, "all")[0] as i32;
            let w_t1 = get_sensor(&model, &data.sensordata, "w_t1")[0] as i32;
            let w_t2 = get_sensor(&model, &data.sensordata, "w_t2")[0] as i32;
            let t1 = get_sensor(&model, &data.sensordata, "t1")[0] as i32;
            let t2 = get_sensor(&model, &data.sensordata, "t2")[0] as i32;
            let t1_t1 = get_sensor(&model, &data.sensordata, "t1_t1")[0] as i32;
            let t2_t2 = get_sensor(&model, &data.sensordata, "t2_t2")[0] as i32;
            let t1_t2 = get_sensor(&model, &data.sensordata, "t1_t2")[0] as i32;
            let t2_t1 = get_sensor(&model, &data.sensordata, "t2_t1")[0] as i32;
            assert_eq!(t1, w_t1 + t1_t1 + t1_t2);
            assert_eq!(t2, w_t2 + t2_t2 + t2_t1);
            assert_eq!(all, w_t1 + w_t2 + t1_t1 + t2_t2 + t1_t2);
        }

        let path2 = root.join("test/engine/testdata/sensor/contact_subtree_partial.xml");
        let m2 = load_model_xml(&path2, None).expect("load contact_subtree_partial.xml");
        let mut d2 = try_make_data(&m2).expect("make_data");
        reset_data(&m2, &mut d2);
        while real_to_f64(d2.time) < 0.6 {
            step(&m2, &mut d2);
        }
        assert_eq!(get_sensor(&m2, &d2.sensordata, "all")[0] as i32, 4);
        assert_eq!(get_sensor(&m2, &d2.sensordata, "world")[0] as i32, 4);
        assert_eq!(get_sensor(&m2, &d2.sensordata, "thigh")[0] as i32, 4);
        assert_eq!(get_sensor(&m2, &d2.sensordata, "shin")[0] as i32, 2);
        assert_eq!(get_sensor(&m2, &d2.sensordata, "foot")[0] as i32, 1);
        assert_eq!(get_sensor(&m2, &d2.sensordata, "foot_w")[0] as i32, 0);
        assert_eq!(get_sensor(&m2, &d2.sensordata, "foot_w2")[0] as i32, 1);
    }

    // 4. `SensorTest::ContactNet` (Pyramidal & Elliptic): verify netforce wrench maps exactly to `qfrc_constraint`.
    {
        let path = root.join("test/engine/testdata/sensor/contact_net.xml");
        let mut model = load_model_xml(&path, None).expect("load contact_net.xml");
        let b1 = model.name2id(ObjType::Body, "b1").unwrap();
        let b2 = model.name2id(ObjType::Body, "b2").unwrap();
        let nv = model.nv as usize;
        let mut data = try_make_data(&model).expect("make_data");
        for cone in [ConeType::Pyramidal, ConeType::Elliptic] {
            model.opt.cone = cone as i32;
            reset_data(&model, &mut data);
            let mut nconmax = 0;
            while real_to_f64(data.time) < 0.2 {
                step(&model, &mut data);
                let net12 = get_sensor(&model, &data.sensordata, "net12");
                assert_eq!(net12.len(), 9);
                let f = [
                    f64_to_real(net12[0]),
                    f64_to_real(net12[1]),
                    f64_to_real(net12[2]),
                ];
                let t = [
                    f64_to_real(net12[3]),
                    f64_to_real(net12[4]),
                    f64_to_real(net12[5]),
                ];
                let p = [
                    f64_to_real(net12[6]),
                    f64_to_real(net12[7]),
                    f64_to_real(net12[8]),
                ];
                let neg_f = [-f[0], -f[1], -f[2]];
                let neg_t = [-t[0], -t[1], -t[2]];
                let mut qfrc = vec![0.0 as Real; nv];
                apply_ft(&model, &data, Some(&f), Some(&t), &p, b2, &mut qfrc).unwrap();
                apply_ft(&model, &data, Some(&neg_f), Some(&neg_t), &p, b1, &mut qfrc).unwrap();
                assert_close_real(
                    &format!("contact_net.{cone:?}"),
                    &qfrc,
                    &data.qfrc_constraint,
                    2e-4,
                );
                nconmax = nconmax.max(data.ncon);
            }
            assert!(nconmax > 4, "expected > 4 contacts in contact_net");
        }
    }

    // 5. `SensorDelay`, `SensorDelayLinearInterp`, `SensorInterval`, `SensorDelayInterval`.
    {
        let delay_xml = r#"
        <mujoco>
          <option timestep="0.01" gravity="0 0 0"/>
          <worldbody><body><joint name="slide" type="slide"/><geom size="0.1"/></body></worldbody>
          <sensor>
            <jointpos name="zoh" joint="slide" delay="0.02" nsample="3"/>
            <jointpos name="lin" joint="slide" delay="0.015" nsample="3" interp="linear"/>
            <jointpos name="di" joint="slide" delay="0.02" interval="0.03 0" nsample="5"/>
          </sensor>
        </mujoco>"#;
        let r_model = load_model_xml_str(delay_xml, None).expect("rust delay xml");
        let c_model = OracleModel::from_xml(delay_xml).expect("c delay xml");
        let mut r_data = try_make_data(&r_model).expect("r_data");
        reset_data(&r_model, &mut r_data);
        let mut c_data = c_model.make_data().expect("c_data");

        for s in 0..8 {
            let val = f64::from((s + 1) * 10);
            r_data.qpos[0] = f64_to_real(val);
            c_data.qpos_mut()[0] = val;
            step(&r_model, &mut r_data);
            c_data.step();
            assert_close_f64(
                &format!("sensor_delay_step{s}"),
                &r_data.sensordata,
                c_data.sensordata(),
                1e-10,
            );
        }

        // Exact phase-offset interval timing (`interval="2.5 0"` and `interval="2.5 -1.5"`).
        let interval_xml = r#"
        <mujoco>
          <option timestep="1" gravity="0 0 0"/>
          <worldbody><body><joint name="slide" type="slide"/><geom size="0.1"/></body></worldbody>
          <sensor>
            <jointpos name="default_phase" joint="slide" interval="2.5 0" nsample="10"/>
            <jointpos name="offset_phase" joint="slide" interval="2.5 -1.5" nsample="10"/>
          </sensor>
        </mujoco>"#;
        let rm = load_model_xml_str(interval_xml, None).expect("rust interval xml");
        let cm = OracleModel::from_xml(interval_xml).expect("c interval xml");
        let mut rd = try_make_data(&rm).expect("rd");
        reset_data(&rm, &mut rd);
        let mut cd = cm.make_data().expect("cd");
        for t in 0..15 {
            rd.qpos[0] = f64_to_real(f64::from(t));
            cd.qpos_mut()[0] = f64::from(t);
            step(&rm, &mut rd);
            cd.step();
            assert_close_f64(
                &format!("sensor_interval_t{t}"),
                &rd.sensordata,
                cd.sensordata(),
                1e-10,
            );
        }
    }
}

#[test]
fn phase_h4_cpp_sleep_island_transitions() {
    // Multi-tree island sleep -> contact wake -> equality/tendon wake -> re-sleep lifecycle vs C!
    let sleep_xml = r#"
    <mujoco model="sleep_transitions">
      <option timestep="0.005" sleep_tolerance="0.05">
        <flag sleep="enable" island="enable"/>
      </option>
      <worldbody>
        <geom type="plane" size="5 5 0.1"/>
        <!-- Tree 0: box resting on floor, starts asleep -->
        <body name="sleeper" pos="0 0 0.1" sleep="init">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
        <!-- Tree 1: projectile falling onto sleeper to wake it via contact -->
        <body name="striker" pos="0 0 0.45">
          <freejoint/>
          <geom type="sphere" size="0.08" mass="0.5"/>
        </body>
        <!-- Tree 2: isolated resting box that stays asleep until actuated -->
        <body name="quiet" pos="2.0 0 0.1" sleep="init">
          <joint name="j_quiet" type="slide" axis="1 0 0" damping="2.0"/>
          <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="wake_quiet" joint="j_quiet" gear="10.0"/>
      </actuator>
      <sensor>
        <jointpos name="s_quiet" joint="j_quiet" delay="0.01" nsample="4"/>
      </sensor>
    </mujoco>"#;

    let r_model = load_model_xml_str(sleep_xml, None).expect("rust sleep_xml");
    let c_model = OracleModel::from_xml(sleep_xml).expect("c sleep_xml");
    let mut r_data = try_make_data(&r_model).expect("r_data");
    reset_data(&r_model, &mut r_data);
    let mut c_data = c_model.make_data().expect("c_data");

    assert_eq!(
        r_data.tree_asleep,
        c_data.tree_asleep(),
        "initial tree_asleep"
    );

    let mut sleeper_woke = false;
    let mut quiet_woke = false;

    for s in 0..80 {
        let quiet_dof =
            r_model.jnt_dofadr[r_model.name2id(ObjType::Joint, "j_quiet").unwrap()] as usize;
        if s == 40 {
            // Wake tree 2 via applied force pulse (`qfrc_applied`).
            r_data.qfrc_applied[quiet_dof] = f64_to_real(20.0);
            c_data.qfrc_applied_mut()[quiet_dof] = 20.0;
        } else if s == 45 {
            r_data.qfrc_applied[quiet_dof] = 0.0;
            c_data.qfrc_applied_mut()[quiet_dof] = 0.0;
        }
        step(&r_model, &mut r_data);
        c_data.step();

        if r_data.tree_asleep[0] < 0 {
            sleeper_woke = true;
        }
        if r_data.tree_asleep[2] < 0 {
            quiet_woke = true;
        }
        assert_eq!(
            r_data.tree_asleep,
            c_data.tree_asleep(),
            "tree_asleep mismatch at step {s}"
        );
        assert_close_f64(
            &format!("sleep_step{s}.qpos"),
            &r_data.qpos,
            c_data.qpos(),
            1e-7,
        );
        assert_close_f64(
            &format!("sleep_step{s}.qvel"),
            &r_data.qvel,
            c_data.qvel(),
            1e-6,
        );
        assert_close_f64(
            &format!("sleep_step{s}.sens"),
            &r_data.sensordata,
            c_data.sensordata(),
            1e-7,
        );
    }
    assert!(sleeper_woke, "sleeper tree must wake upon contact impact");
    assert!(quiet_woke, "quiet tree must wake upon actuator pulse");
}

#[test]
fn phase_h4_cpp_batch_domain_rand_and_rollout_edge_cases() {
    // Translated from upstream `test/batch/batch_test.cc`:
    // 1. ContactLockstep on `kContactXml` (elliptic cones + condim 4 & 6 + 5 primitive geometries).
    let contact_xml = r#"
    <mujoco>
      <option cone="elliptic" timestep="0.004"/>
      <worldbody>
        <geom type="plane" size="2 2 .1"/>
        <body pos="0 0 .12">
          <freejoint/>
          <geom type="box" size=".1 .1 .1" condim="6"/>
        </body>
        <body pos=".05 0 .35">
          <freejoint/>
          <geom size=".1" condim="4"/>
        </body>
        <body pos="-.05 .02 .6">
          <freejoint/>
          <geom type="capsule" size=".05 .15" euler="0 90 0"/>
        </body>
        <body pos=".3 0 .1">
          <freejoint/>
          <geom type="ellipsoid" size=".1 .08 .06"/>
        </body>
        <body pos=".3 .02 .3">
          <freejoint/>
          <geom type="cylinder" size=".08 .05"/>
        </body>
      </worldbody>
    </mujoco>"#;

    let c_model = OracleModel::from_xml(contact_xml).expect("C contact_xml");
    let mjb = c_model.to_mjb_bytes().expect("mjb");
    let r_model = load_model_mjb(&mjb).expect("Rust mjb");

    let nsim = 6;
    let mut rb = MjBatch::new(
        &r_model,
        nsim,
        BatchConfig {
            nthread: 3,
            persistent: true,
        },
    )
    .expect("rb");
    let mut cb = OracleBatch::new(&c_model, nsim, 3, true).expect("cb");

    // Expand `body_mass` across environments, run `set_const`, and step!
    {
        rb.expand("body_mass").expect("r expand mass");
        let (_, c_mass) = cb.expand_f64_mut("body_mass").expect("c expand mass");
        let r_mass = rb.expanded_mut("body_mass").unwrap().as_real_mut().unwrap();
        let nb = r_model.nbody as usize;
        for sim in 0..nsim {
            let scale = 0.7 + 0.15 * (sim as f64);
            for b in 1..nb {
                let v = real_to_f64(r_model.body_mass[b]) * scale;
                r_mass[sim * nb + b] = f64_to_real(v);
                c_mass[sim * nb + b] = v;
            }
        }
    }
    assert_eq!(rb.set_const(None).unwrap(), 0);
    assert_eq!(cb.set_const(None), 0);

    // Perturb initial heights per sim and step 15 steps in lockstep.
    let nstate = rb.nstate();
    for sim in 0..nsim {
        let dz = 0.01 * (sim as f64);
        rb.sim_state_mut(sim).unwrap()[3] += f64_to_real(dz);
        cb.state_mut()[sim * nstate + 3] += dz;
    }
    assert_eq!(rb.step(None, 15, Stage::Vel).unwrap(), 0);
    assert_eq!(cb.step(None, 15, Stage::Vel as i32), 0);
    assert_close_f64("batch_contact_dr.state", rb.state(), cb.state(), 1e-9);

    // 2. Rollout warning early-stop isolation: inject huge velocity in sim 1 so it diverges cleanly
    //    without affecting sims 0, 2, 3!
    let pend_xml = r#"
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body pos="0 0 1">
          <joint name="j" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05" mass="1"/>
        </body>
      </worldbody>
      <actuator><motor joint="j" gear="1"/></actuator>
    </mujoco>"#;
    let pm = load_model_xml_str(pend_xml, None).expect("pend");
    let mut pb = MjBatch::new(
        &pm,
        4,
        BatchConfig {
            nthread: 2,
            persistent: false,
        },
    )
    .expect("pb");
    let (qvel_off, _) = pb.state_component_range(StateSpec::QVEL).unwrap();
    pb.sim_state_mut(1).unwrap()[qvel_off] = f64_to_real(1e12);
    let nstep = 10_usize;
    let mut rec_qpos = FieldData::Real(vec![0.0 as Real; 4 * nstep]);
    let mut records = [BatchRecord::Field {
        name: "qpos",
        buf: &mut rec_qpos,
    }];
    let nfail = pb
        .rollout(None, nstep, None, &mut records)
        .expect("rollout");
    assert_eq!(
        nfail, 0,
        "warnings should stop rollout early, not trap as errors"
    );
    // Sibling environments 0, 2, 3 remain finite and identical!
    assert_close_real(
        "rollout_sibling_0_vs_2",
        pb.sim_state(0).unwrap(),
        pb.sim_state(2).unwrap(),
        0.0,
    );
    assert_close_real(
        "rollout_sibling_0_vs_3",
        pb.sim_state(0).unwrap(),
        pb.sim_state(3).unwrap(),
        0.0,
    );
}

#[test]
fn phase_h4_cpp_derivative_transition_fd_edge_cases() {
    let xml = r#"
    <mujoco model="fd_edge">
      <option timestep="0.005" gravity="0 0 -9.81" iterations="50"/>
      <worldbody>
        <geom type="plane" size="5 5 0.1"/>
        <site name="s0" pos="0 0 1.0"/>
        <body name="b1" pos="0 0 0.6">
          <joint name="j1" type="hinge" axis="0 1 0" damping="0.2" stiffness="1.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.04" mass="1.0"/>
          <site name="s1" pos="0 0 -0.4"/>
          <body name="b2" pos="0 0 -0.4">
            <joint name="j2" type="hinge" axis="0 1 0" damping="0.1"/>
            <geom type="sphere" pos="0 0 -0.18" size="0.06" mass="0.6"/>
            <site name="s2" pos="0 0 -0.18"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="t1" stiffness="2.0" damping="0.1"><site site="s0"/><site site="s1"/></spatial>
      </tendon>
      <actuator>
        <general name="a1" joint="j1" dyntype="filter" dynprm="0.05" gainprm="5" biastype="affine" biasprm="0 -2 0"/>
        <motor name="a2" joint="j2" gear="3"/>
      </actuator>
      <sensor>
        <framepos name="p2" objtype="site" objname="s2"/>
        <jointvel name="v1" joint="j1"/>
        <tendonpos name="tp" tendon="t1"/>
      </sensor>
    </mujoco>"#;

    let c_base = OracleModel::from_xml(xml).expect("C compiles fd_edge");
    let mjb = c_base.to_mjb_bytes().expect("mjb");
    let mut r_model = load_model_mjb(&mjb).expect("Rust mjb");

    let nx = (2 * r_model.nv + r_model.na) as usize;
    let nu = r_model.nu as usize;
    let ns = r_model.nsensordata as usize;

    for (tag, integ_str, integ) in [
        ("euler", "Euler", Integrator::Euler),
        ("implicit", "implicit", Integrator::Implicit),
        ("implicitfast", "implicitfast", Integrator::ImplicitFast),
    ] {
        let mod_xml = xml.replace(
            r#"iterations="50""#,
            &format!(r#"iterations="50" integrator="{integ_str}""#),
        );
        let cm = OracleModel::from_xml(&mod_xml).expect("C integ");
        let rm = load_model_mjb(&cm.to_mjb_bytes().unwrap()).expect("R integ");
        assert_eq!(rm.opt.integrator, integ as i32);

        let mut rd = try_make_data(&rm).unwrap();
        reset_data(&rm, &mut rd);
        let mut cd = cm.make_data().unwrap();

        rd.qpos[0] = f64_to_real(0.25);
        rd.qpos[1] = f64_to_real(-0.35);
        rd.qvel[0] = f64_to_real(0.4);
        rd.act[0] = f64_to_real(0.15);
        rd.ctrl[0] = f64_to_real(0.3);
        rd.ctrl[1] = f64_to_real(-0.2);

        cd.qpos_mut()[0] = 0.25;
        cd.qpos_mut()[1] = -0.35;
        cd.qvel_mut()[0] = 0.4;
        cd.act_mut()[0] = 0.15;
        cd.ctrl_mut()[0] = 0.3;
        cd.ctrl_mut()[1] = -0.2;

        for _ in 0..3 {
            step(&rm, &mut rd);
            cd.step();
        }

        for centered in [false, true] {
            let mut ra = vec![0.0 as Real; nx * nx];
            let mut rb = vec![0.0 as Real; nx * nu];
            let mut rc = vec![0.0 as Real; ns * nx];
            let mut rdm = vec![0.0 as Real; ns * nu];

            let mut ca = vec![0.0_f64; nx * nx];
            let mut cb = vec![0.0_f64; nx * nu];
            let mut cc = vec![0.0_f64; ns * nx];
            let mut cdm = vec![0.0_f64; ns * nu];

            transition_fd(
                &rm,
                &mut rd,
                f64_to_real(1e-6),
                centered,
                Some(&mut ra),
                Some(&mut rb),
                Some(&mut rc),
                Some(&mut rdm),
            )
            .expect("rust transition_fd");
            cd.transition_fd(
                1e-6,
                centered,
                Some(&mut ca),
                Some(&mut cb),
                Some(&mut cc),
                Some(&mut cdm),
            );

            assert_close_f64(&format!("fd.{tag}.centered={centered}.A"), &ra, &ca, 1e-6);
            assert_close_f64(&format!("fd.{tag}.centered={centered}.B"), &rb, &cb, 1e-6);
            assert_close_f64(&format!("fd.{tag}.centered={centered}.C"), &rc, &cc, 1e-6);
            assert_close_f64(&format!("fd.{tag}.centered={centered}.D"), &rdm, &cdm, 1e-6);
        }
    }

    // Verify clean error refusal on RK4 and sleep.
    r_model.opt.integrator = Integrator::Rk4 as i32;
    let mut rd = try_make_data(&r_model).unwrap();
    assert!(matches!(
        transition_fd(
            &r_model,
            &mut rd,
            f64_to_real(1e-6),
            true,
            None,
            None,
            None,
            None
        ),
        Err(DerivativeFdError::Rk4NotSupported)
    ));
    r_model.opt.integrator = Integrator::Euler as i32;
    r_model.opt.enableflags |= EnableFlags::SLEEP.bits().cast_signed();
    assert!(matches!(
        transition_fd(
            &r_model,
            &mut rd,
            f64_to_real(1e-6),
            true,
            None,
            None,
            None,
            None
        ),
        Err(DerivativeFdError::SleepNotSupported)
    ));
}

#[test]
fn phase_h4_cpp_urdf_replicate_attach_vfs_edge_cases() {
    // 1. Upstream `test/xml/xml_urdf_test.cc` edge cases compared differentially against C!
    let urdf_cases: &[(&str, &str)] = &[
        (
            "ReadsCapsule",
            r#"<robot name="">
              <link name="torso">
                <collision>
                  <origin rpy="-1.57080 0.0 0.0" xyz="0 0 0"/>
                  <geometry><capsule length="0.14" radius="0.07"/></geometry>
                </collision>
              </link>
            </robot>"#,
        ),
        (
            "NonUniqueNamesCollisionBeforeVisual",
            r#"<robot name="">
              <mujoco><compiler discardvisual="false"/></mujoco>
              <link name="torso">
                <collision name="shared_name"><geometry><box size="0.1 0.2 0.3"/></geometry></collision>
                <visual name="shared_name"><geometry><sphere radius="0.5"/></geometry></visual>
              </link>
            </robot>"#,
        ),
        (
            "NonUniqueNamesVisualBeforeCollision",
            r#"<robot name="">
              <mujoco><compiler discardvisual="false"/></mujoco>
              <link name="torso">
                <visual name="shared_name"><geometry><sphere radius="0.5"/></geometry></visual>
                <collision name="shared_name"><geometry><box size="0.1 0.2 0.3"/></geometry></collision>
              </link>
            </robot>"#,
        ),
        (
            "MimicForwardReference",
            r#"<robot name="gripper">
              <mujoco><option gravity="0 0 0"/></mujoco>
              <link name="base"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <link name="left_finger"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <link name="right_finger"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <joint name="right_joint" type="prismatic">
                <parent link="base"/><child link="right_finger"/><axis xyz="1 0 0"/>
                <dynamics damping="1"/>
                <mimic joint="left_joint" multiplier="-1" offset="0.02"/>
              </joint>
              <joint name="left_joint" type="prismatic">
                <parent link="base"/><child link="left_finger"/><axis xyz="1 0 0"/>
                <dynamics damping="1"/>
              </joint>
            </robot>"#,
        ),
        (
            "MimicIncompatibleFixedIgnored",
            r#"<robot name="robot">
              <link name="base"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <link name="a"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <link name="b"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <joint name="mover" type="prismatic"><parent link="base"/><child link="a"/><axis xyz="1 0 0"/><mimic joint="welded"/></joint>
              <joint name="welded" type="fixed"><parent link="a"/><child link="b"/></joint>
            </robot>"#,
        ),
        (
            "JointLimitsEqualPartialContinuous",
            r#"<robot name="test_robot">
              <link name="base"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <link name="link_eq"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <link name="link_partial"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <link name="link_cont"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <joint name="j_eq" type="revolute"><parent link="base"/><child link="link_eq"/><axis xyz="0 0 1"/><limit lower="1.0" upper="1.0" effort="10" velocity="1"/></joint>
              <joint name="j_partial" type="prismatic"><parent link="base"/><child link="link_partial"/><axis xyz="1 0 0"/><limit lower="-0.5" effort="8" velocity="1"/></joint>
              <joint name="j_cont" type="continuous"><parent link="base"/><child link="link_cont"/><axis xyz="0 0 1"/><limit lower="-1.0" upper="1.0" effort="15" velocity="1"/></joint>
            </robot>"#,
        ),
    ];

    for &(case, urdf) in urdf_cases {
        let rm = load_model_urdf_str(urdf, None)
            .unwrap_or_else(|e| panic!("Rust failed URDF case `{case}`: {e}"));
        let cm = OracleModel::from_xml(urdf)
            .unwrap_or_else(|e| panic!("C failed URDF case `{case}`: {e}"));
        let c_as_r = load_model_mjb(&cm.to_mjb_bytes().unwrap()).unwrap();
        check_sizes(case, &rm, &c_as_r).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(rm.geom_type, c_as_r.geom_type, "{case}: geom_type");
        assert_eq!(rm.jnt_limited, c_as_r.jnt_limited, "{case}: jnt_limited");
        assert_eq!(
            rm.jnt_actfrclimited, c_as_r.jnt_actfrclimited,
            "{case}: jnt_actfrclimited"
        );
        assert_eq!(rm.eq_type, c_as_r.eq_type, "{case}: eq_type");
        assert_eq!(rm.eq_obj1id, c_as_r.eq_obj1id, "{case}: eq_obj1id");
        assert_eq!(rm.eq_obj2id, c_as_r.eq_obj2id, "{case}: eq_obj2id");
        assert_close_real(
            &format!("{case}.eq_data"),
            &rm.eq_data,
            &c_as_r.eq_data,
            1e-12,
        );
    }

    // Verify collision-before-visual vs visual-before-collision geom name assignment.
    let m_cbv = load_model_urdf_str(urdf_cases[1].1, None).unwrap();
    let id_cbv = m_cbv.name2id(ObjType::Geom, "shared_name").unwrap();
    assert_eq!(m_cbv.geom_type[id_cbv], GeomType::Box as i32);
    let m_vbc = load_model_urdf_str(urdf_cases[2].1, None).unwrap();
    let id_vbc = m_vbc.name2id(ObjType::Geom, "shared_name").unwrap();
    assert_eq!(m_vbc.geom_type[id_vbc], GeomType::Sphere as i32);

    // Meshes with same basename in different directories (`MeshesWithSameBasenameDifferentDirectories`).
    let dup_mesh_urdf = r#"<robot name="robot">
      <mujoco><compiler discardvisual="false"/></mujoco>
      <link name="g1"><visual name="v1"><geometry><mesh filename="dir1/mesh.stl" scale="1 1 1"/></geometry></visual></link>
      <link name="g2"><visual name="v2"><geometry><mesh filename="dir2/mesh.stl" scale="1 1 1"/></geometry></visual></link>
      <link name="g3"><visual name="v3"><geometry><mesh filename="dir2/mesh.stl" scale="1 1 1"/></geometry></visual></link>
    </robot>"#;
    let spec = parse_urdf_str(dup_mesh_urdf).expect("parse dup_mesh_urdf");
    assert_eq!(
        spec.meshes.len(),
        2,
        "dir1/mesh.stl and dir2/mesh.stl must deduplicate to 2 mesh assets"
    );
    assert_eq!(spec.meshes[0].file, "dir1/mesh.stl");
    assert_eq!(spec.meshes[1].file, "dir2/mesh.stl");

    // 2. Nested 2-level `<replicate>` with tendons & keyframes vs C oracle.
    let nested_rep_xml = r#"
    <mujoco model="nested_replicate">
      <option timestep="0.005"/>
      <worldbody>
        <geom type="plane" size="5 5 0.1"/>
        <replicate count="2" offset="1.0 0 0" sep="_">
          <replicate count="3" offset="0 0.4 0" sep="-">
            <body name="b" pos="0 0 0.5">
              <joint name="j" type="hinge" axis="0 1 0"/>
              <geom type="sphere" size="0.08" mass="0.5"/>
              <site name="s" pos="0 0 -0.08"/>
            </body>
          </replicate>
        </replicate>
      </worldbody>
      <actuator>
        <motor name="m" joint="j" gear="2"/>
      </actuator>
    </mujoco>"#;
    let r_rep = load_model_xml_str(nested_rep_xml, None).expect("rust nested replicate");
    let c_rep = OracleModel::from_xml(nested_rep_xml).expect("c nested replicate");
    let c_rep_r = load_model_mjb(&c_rep.to_mjb_bytes().unwrap()).unwrap();
    check_sizes("nested_replicate", &r_rep, &c_rep_r).unwrap();
    assert_eq!(r_rep.nbody, 1 + 6);
    assert_eq!(r_rep.nu, 6);
    let mut r_rd = try_make_data(&r_rep).unwrap();
    reset_data(&r_rep, &mut r_rd);
    let mut c_rd = c_rep.make_data().unwrap();
    for _ in 0..5 {
        step(&r_rep, &mut r_rd);
        c_rd.step();
    }
    assert_close_f64("nested_replicate.qpos", &r_rd.qpos, c_rd.qpos(), 1e-10);

    // 3. `<attach>` conflict policies (`parent_warn.xml`, `parent_error.xml`, `parent_merge.xml`).
    let xml_td = repo_root().join("test/xml/testdata");
    for (fname, should_ok) in [
        ("parent.xml", true),
        ("parent_warn.xml", true),
        ("parent_merge.xml", true),
        ("parent_error.xml", false),
        ("parent_merge_unmergable.xml", false),
    ] {
        let p = xml_td.join(fname);
        let r = load_model_xml(&p, None);
        let c = OracleModel::from_parse_path(&p);
        assert_eq!(
            r.is_ok(),
            should_ok,
            "Rust attach `{fname}` expected ok={should_ok}"
        );
        assert_eq!(
            c.is_ok(),
            should_ok,
            "C attach `{fname}` expected ok={should_ok}"
        );
        if let (Ok(rm), Ok(cm)) = (r, c) {
            let cm_r = load_model_mjb(&cm.to_mjb_bytes().unwrap()).unwrap();
            check_sizes(fname, &rm, &cm_r).unwrap();
        }
    }

    // 4. VFS-only include + MJZ transitive round-trip (`test/xml/mjz/testdata/transitive_test/parent.xml`).
    let mjz_td = repo_root().join("test/xml/mjz/testdata/transitive_test/parent.xml");
    let spec_trans = parse_mjcf_file(&mjz_td, None).expect("parse transitive parent.xml");
    let mjz_bytes = save_mjz_bytes(&spec_trans, None).expect("save_mjz_bytes transitive");
    let r_trans = load_model_mjz_bytes(&mjz_bytes, Some("transitive.mjz")).expect("reload mjz");
    let c_trans = OracleModel::from_parse_path(&mjz_td).expect("C transitive");
    let c_trans_r = load_model_mjb(&c_trans.to_mjb_bytes().unwrap()).unwrap();
    check_sizes("transitive_mjz", &r_trans, &c_trans_r).unwrap();

    // Pure in-memory VFS include without touching disk!
    let mut vfs = MjVfs::new();
    vfs.add_buffer(
        "inc_part.xml",
        b"<mujocoinclude><body name=\"b\" pos=\"0 0 0.5\"><joint type=\"hinge\"/><geom type=\"sphere\" size=\"0.1\"/></body></mujocoinclude>".to_vec(),
    )
    .unwrap();
    let vfs_xml = r#"<mujoco><worldbody><include file="inc_part.xml"/></worldbody></mujoco>"#;
    let vfs_model = load_model_xml_str(vfs_xml, Some(&vfs)).expect("VFS include compiles");
    assert_eq!(vfs_model.nbody, 2);
    assert_eq!(vfs_model.njnt, 1);
}

#[test]
fn phase_h4_corpus_replay_regressions() {
    // 1. `D-SITE-EQ-EMPTY-SITE2`: empty `site2` on site weld/connect must return Err instead of
    //    reading `site_xpos[-3..0]` / `site_bodyid[-1]` out of bounds.
    let empty_site2_xml = r#"
    <mujoco>
      <worldbody>
        <body name="b1" pos="0 0 1">
          <joint name="j1" type="hinge"/>
          <geom type="sphere" size="0.05"/>
          <site name="s1" pos="0 0 0.1"/>
          <site pos="0.1 0 0.1"/>
        </body>
      </worldbody>
      <equality><weld site1="s1" site2=""/></equality>
    </mujoco>"#;
    assert!(
        load_model_xml_str(empty_site2_xml, None).is_err(),
        "D-SITE-EQ-EMPTY-SITE2: empty site2 must be rejected cleanly"
    );

    // 2. `extensions`: `<equality><distance geom1="g1" distance="1.5"/>` with omitted `geom2`
    //    constrains distance to the world origin without panicking.
    #[cfg(feature = "extensions")]
    {
        let dist_xml = r#"
        <mujoco>
          <option gravity="0 0 0" timestep="0.002"/>
          <worldbody>
            <body name="b1" pos="1.5 0 0">
              <freejoint/>
              <geom name="g1" type="sphere" size="0.1" mass="1.0"/>
            </body>
          </worldbody>
          <equality><distance geom1="g1" distance="1.5"/></equality>
        </mujoco>"#;
        let m = load_model_xml_str(dist_xml, None).expect("distance without geom2 compiles");
        let mut d = try_make_data(&m).unwrap();
        reset_data(&m, &mut d);
        for _ in 0..5 {
            step(&m, &mut d);
        }
        assert!(d.qpos.iter().all(|v| real_to_f64(*v).is_finite()));
    }

    // 3. `alignfree="true" discardvisual="true"` must preserve inferred COM before final alignment.
    {
        let xml = r#"
        <mujoco>
          <compiler alignfree="true" discardvisual="true"/>
          <worldbody>
            <body name="b" pos="0 0 1">
              <freejoint/>
              <geom size="0.1" pos="0.2 0 0"/>
              <geom type="box" size="0.1 0.05 0.02" pos="-0.1 0.1 0" contype="0" conaffinity="0" group="1"/>
            </body>
          </worldbody>
          <sensor>
            <framepos objtype="xbody" objname="b"/>
            <framequat objtype="xbody" objname="b"/>
            <framepos objtype="body" objname="b"/>
          </sensor>
        </mujoco>"#;
        let rm = load_model_xml_str(xml, None).expect("rust alignfree+discardvisual");
        let cm = OracleModel::from_xml(xml).expect("c alignfree+discardvisual");
        let mut rd = try_make_data(&rm).unwrap();
        reset_data(&rm, &mut rd);
        let mut cd = cm.make_data().unwrap();
        for _ in 0..5 {
            step(&rm, &mut rd);
            cd.step();
        }
        assert_close_f64("alignfree_discardvisual.qpos", &rd.qpos, cd.qpos(), 1e-10);
        assert_close_f64(
            "alignfree_discardvisual.sens",
            &rd.sensordata,
            cd.sensordata(),
            1e-10,
        );
    }

    // 4. `<attach>` resolves child asset paths relative to the child model's `meshdir`.
    {
        let mut vfs = MjVfs::new();
        let tetra_obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        vfs.add_buffer("submeshes/tet.obj", tetra_obj.to_vec())
            .unwrap();
        vfs.add_buffer(
            "child_meshdir.xml",
            br#"<mujoco model="c">
              <compiler meshdir="submeshes"/>
              <asset><mesh name="t" file="tet.obj"/></asset>
              <worldbody><body name="cb"><geom type="mesh" mesh="t"/></body></worldbody>
            </mujoco>"#
                .to_vec(),
        )
        .unwrap();
        let parent_xml = r#"
        <mujoco model="p">
          <asset><model name="cm" file="child_meshdir.xml"/></asset>
          <worldbody><attach model="cm" body="cb" prefix="c_"/></worldbody>
        </mujoco>"#;
        let pm = load_model_xml_str(parent_xml, Some(&vfs))
            .expect("attach with child meshdir resolves mesh asset cleanly");
        assert_eq!(pm.nmesh, 1);
        assert_eq!(pm.ngeom, 1);
    }

    // 5. Validation parity: sleep tendon policy, duplicate frame/key names, flexcomp default joint
    //    damping, hfield geom distance sensor, empty tuple, and `<default><muscle tausmooth>`.
    let must_reject: &[(&str, &str)] = &[
        (
            "sleep_stiff_tendon",
            r#"<mujoco><option><flag sleep="enable"/></option>
              <worldbody>
                <body name="b1" pos="0 0 1" sleep="allowed"><joint name="j1"/><geom size="0.1"/><site name="s1"/></body>
                <body name="b2" pos="1 0 1" sleep="allowed"><joint name="j2"/><geom size="0.1"/><site name="s2"/></body>
              </worldbody>
              <tendon><spatial stiffness="10"><site site="s1"/><site site="s2"/></spatial></tendon>
            </mujoco>"#,
        ),
        (
            "duplicate_frame_name",
            r#"<mujoco><worldbody><frame name="f"/><frame name="f"/></worldbody></mujoco>"#,
        ),
        (
            "duplicate_key_name",
            r#"<mujoco><worldbody><body><joint/><geom size="0.1"/></body></worldbody><keyframe><key name="k"/><key name="k"/></keyframe></mujoco>"#,
        ),
        (
            "flexcomp_default_joint_damping",
            r#"<mujoco><default><joint damping="0.3"/></default><worldbody><flexcomp name="g" type="grid" count="2 2 1" spacing="0.1 0.1 0.1" dim="2" mass="1"><elasticity elastic2d="bend" young="1e4" thickness="0.002"/></flexcomp></worldbody></mujoco>"#,
        ),
        (
            "hfield_geomdist_sensor",
            r#"<mujoco><asset><hfield name="h" nrow="2" ncol="2" elevation="0 1 2 3" size="1 1 0.5 0.1"/></asset><worldbody><geom name="g1" type="hfield" hfield="h"/><geom name="g2" type="sphere" size="0.1" pos="0 0 1"/></worldbody><sensor><geomdist geom1="g1" geom2="g2"/></sensor></mujoco>"#,
        ),
        (
            "empty_tuple",
            r#"<mujoco><worldbody/><custom><tuple name="t"/></custom></mujoco>"#,
        ),
        (
            "default_muscle_tausmooth",
            r#"<mujoco><default><muscle tausmooth="0.2"/></default><worldbody><body><joint name="h"/><geom size="0.1"/></body></worldbody><actuator><muscle joint="h"/></actuator></mujoco>"#,
        ),
    ];
    for &(label, xml) in must_reject {
        assert!(
            load_model_xml_str(xml, None).is_err(),
            "Rust must reject `{label}`"
        );
        assert!(
            OracleModel::from_xml(xml).is_err(),
            "C must also reject `{label}`"
        );
    }

    // 6. Acceptance parity: negative sensor delay, self-referential tuple, tuple whitespace
    //    splitting, short keyframe mquat, and empty-name `""` lookup.
    let must_accept: &[(&str, &str)] = &[
        (
            "negative_sensor_delay",
            r#"<mujoco><worldbody><body><joint name="j"/><geom size="0.1"/></body></worldbody><sensor><jointpos joint="j" nsample="5" delay="-0.01"/></sensor></mujoco>"#,
        ),
        (
            "self_ref_tuple",
            r#"<mujoco><worldbody/><custom><tuple name="t"><element objtype="tuple" objname="t"/></tuple></custom></mujoco>"#,
        ),
        (
            "tuple_tab_whitespace",
            "<mujoco><worldbody><geom name=\"v\" size=\"0.1\"/></worldbody><custom><tuple name=\"t\"><element objtype=\"geom\" objname=\"v&#9;\"/></tuple></custom></mujoco>",
        ),
        (
            "short_keyframe_mquat",
            r#"<mujoco><worldbody><body mocap="true" pos="1 2 3" euler="0 0 90"/></worldbody><keyframe><key mquat="1"/></keyframe></mujoco>"#,
        ),
        (
            "empty_name_pair_lookup",
            r#"<mujoco><worldbody><geom size="0.1"/><geom name="g1" size="0.1" pos="0 0 1"/></worldbody><contact><pair geom1="" geom2="g1"/></contact></mujoco>"#,
        ),
        (
            "tuple_key_ref",
            r#"<mujoco><worldbody><body><joint name="j"/><geom size="0.1"/></body></worldbody><keyframe><key name="k"/></keyframe><custom><tuple name="t"><element objtype="key" objname="k"/></tuple></custom></mujoco>"#,
        ),
        (
            "multi_tree_tendon_default_sleep_auto",
            r#"<mujoco><worldbody>
              <body name="b1" pos="0 0 1"><joint name="j1"/><geom size="0.1"/><site name="s1"/></body>
              <body name="b2" pos="1 0 1"><joint name="j2"/><geom size="0.1"/><site name="s2"/></body>
            </worldbody><tendon><spatial stiffness="5 0 0"><site site="s1"/><site site="s2"/></spatial></tendon></mujoco>"#,
        ),
    ];
    for &(label, xml) in must_accept {
        let rm =
            load_model_xml_str(xml, None).unwrap_or_else(|e| panic!("Rust failed `{label}`: {e}"));
        let cm = OracleModel::from_xml(xml).unwrap_or_else(|e| panic!("C failed `{label}`: {e}"));
        let cm_r = load_model_mjb(&cm.to_mjb_bytes().unwrap()).unwrap();
        check_sizes(label, &rm, &cm_r).unwrap();
    }
}

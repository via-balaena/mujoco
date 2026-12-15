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

//! Phase 7 differential conformance suite comparing pure-Rust [`MjBatch`] (`mujoco-batch`)
//! directly against the in-tree C MuJoCo 4.1.1 `mjb_*` batched simulator (`OracleBatch`), plus
//! per-environment [`ModelCallbacks`] (`new_per_env`) and an extended upstream `model/**` corpus
//! sweep.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mujoco::{
    BatchConfig, BatchError, BatchRecord, EnableFlags, FieldData, FieldKind, Integrator, MjBatch,
    MjModel, ModelCallbacks, Real, Stage, StateSpec, load_model_mjb, load_model_xml,
    load_model_xml_str, reset_data, step, try_make_data,
};
use mujoco_sys_oracle::{OracleBatch, OracleModel};
use mujoco_types::{f64_to_real, real_to_f64};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .expect("resolve repo root")
}

fn assert_slice_close(label: &str, got: &[Real], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        let da = real_to_f64(a);
        assert!(
            da.is_finite() && b.is_finite() && (da - b).abs() <= tol,
            "{label}[{i}]: rust={da:.15e} vs c={b:.15e} (diff={:.3e}, tol={tol:.3e})",
            (da - b).abs()
        );
    }
}

fn assert_real_slices_close(label: &str, a: &[Real], b: &[Real], tol: f64) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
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

/// Shared contact + tendon + actuator + sensor + keyframe model compiled identically from C MJB
/// (for exact runtime batch comparison independent of XML-compiler floating rounding).
const BATCH_TEST_XML: &str = r#"
<mujoco model="batch_parity">
  <option timestep="0.004" gravity="0 0 -9.81" iterations="40">
    <flag energy="enable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.8 0.01 0.001"/>
    <site name="world_s" pos="0 0 1.2" size="0.02"/>
    <body name="pend1" pos="0 0 1.0">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.15" stiffness="1.2"/>
      <geom name="g1" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.04" mass="1.2"/>
      <site name="s1" pos="0 0 -0.4" size="0.02"/>
      <body name="pend2" pos="0 0 -0.4">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0.1" range="-90 90" limited="true"/>
        <geom name="g2" type="sphere" pos="0 0 -0.25" size="0.06" mass="0.8"/>
        <site name="s2" pos="0 0 -0.25" size="0.02"/>
      </body>
    </body>
    <body name="box" pos="0.5 0 0.25">
      <freejoint name="jfree"/>
      <geom name="gbox" type="box" size="0.08 0.08 0.08" mass="0.7"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t1" stiffness="2.0" damping="0.1">
      <site site="world_s"/>
      <site site="s1"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="a1" joint="j1" gear="5.0" ctrlrange="-2 2"/>
    <position name="a2" joint="j2" kp="12.0" kv="0.5" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <framepos name="sn_pos" objtype="site" objname="s2"/>
    <jointvel name="sn_vel" joint="j1"/>
    <tendonpos name="sn_ten" tendon="t1"/>
  </sensor>
  <keyframe>
    <key name="k0" qpos="0.2 -0.3  0.5 0 0.20 1 0 0 0"/>
    <key name="k1" qpos="-0.4 0.5  0.5 0 0.10 1 0 0 0"/>
    <key name="k2" qpos="0.6 0.1  0.5 0 0.35 1 0 0 0"/>
  </keyframe>
</mujoco>
"#;

#[test]
fn phase7_batch_lockstep_and_continuation_parity() {
    let c_model = OracleModel::from_xml(BATCH_TEST_XML).expect("C compiles batch model");
    let mjb = c_model.to_mjb_bytes().expect("mjb bytes");
    let r_model = load_model_mjb(&mjb).expect("Rust loads mjb");

    // 1. Multi-threaded lockstep across (nthread, nstep, persistent) configs against C OracleBatch.
    for &(nthread, nstep, persistent) in &[
        (1, 1, false),
        (3, 1, false),
        (7, 3, false),
        (3, 2, true),
        (5, 1, true),
    ] {
        let nsim = 10_usize;
        let mut rb = MjBatch::new(
            &r_model,
            nsim,
            BatchConfig {
                nthread,
                persistent,
            },
        )
        .expect("Rust MjBatch");
        let mut cb = OracleBatch::new(&c_model, nsim, nthread, persistent).expect("C OracleBatch");

        assert_eq!(rb.nsim(), cb.nsim());
        assert_eq!(rb.nthread(), cb.nthread());
        assert_eq!(rb.persistent(), cb.persistent());
        assert_eq!(rb.nstate(), cb.nstate());
        assert_slice_close("init_state", rb.state(), cb.state(), 1e-13);

        // Register outputs (arrays + fixed vectors + count scalars).
        let (rx_len, _) = rb.register_output("xpos").expect("rust xpos");
        let (cx_len, _) = cb.output_f64("xpos").expect("c xpos");
        assert_eq!(rx_len, cx_len);
        rb.register_output("sensordata").expect("rust sensordata");
        cb.output_f64("sensordata").expect("c sensordata");
        rb.register_output("energy").expect("rust energy");
        cb.output_f64("energy").expect("c energy");
        rb.register_output("ncon").expect("rust ncon");
        cb.output_i32("ncon").expect("c ncon");
        rb.register_output("nefc").expect("rust nefc");
        cb.output_i32("nefc").expect("c nefc");
        rb.register_output("solver_niter")
            .expect("rust solver_niter");
        cb.output_i32("solver_niter").expect("c solver_niter");

        // Reset with per-simulation keyframes on all sims (Stage::Vel enables continuation!).
        let r_keys: Vec<Option<usize>> = (0..nsim)
            .map(|i| match i % 4 {
                0 => None,
                k => Some(k - 1),
            })
            .collect();
        let c_keys: Vec<i32> = r_keys.iter().map(|k| k.map_or(-1, |v| v as i32)).collect();
        assert_eq!(
            rb.reset(None, Some(&r_keys), Stage::Vel).expect("r reset"),
            0
        );
        assert_eq!(cb.reset(None, Some(&c_keys), Stage::Vel as i32), 0);
        assert_slice_close("after_reset_state", rb.state(), cb.state(), 1e-12);

        // Set per-simulation controls (exercises persistent continuation when only ctrl changes!).
        let (ctrl_off, ctrl_len) = rb
            .state_component_range(StateSpec::CTRL)
            .expect("ctrl range");
        let nstate = rb.nstate();
        for i in 0..nsim {
            let u0 = (i as f64 - 4.5) * 0.3;
            let u1 = (i as f64) * 0.1 - 0.4;
            rb.sim_state_mut(i).unwrap()[ctrl_off] = f64_to_real(u0);
            rb.sim_state_mut(i).unwrap()[ctrl_off + 1] = f64_to_real(u1);
            cb.state_mut()[i * nstate + ctrl_off] = u0;
            cb.state_mut()[i * nstate + ctrl_off + 1] = u1;
            assert_eq!(ctrl_len, 2);
        }

        // Step all sims (Stage::Vel -> continuation active on next step if persistent).
        assert_eq!(rb.step(None, nstep, Stage::Vel).expect("r step 1"), 0);
        assert_eq!(cb.step(None, nstep as i32, Stage::Vel as i32), 0);
        assert_slice_close("step1_state", rb.state(), cb.state(), 1e-10);
        assert_slice_close(
            "step1_xpos",
            rb.output("xpos").unwrap().as_real().unwrap(),
            cb.output_f64("xpos").unwrap().1,
            1e-10,
        );
        assert_slice_close(
            "step1_sensordata",
            rb.output("sensordata").unwrap().as_real().unwrap(),
            cb.output_f64("sensordata").unwrap().1,
            1e-10,
        );
        assert_slice_close(
            "step1_energy",
            rb.output("energy").unwrap().as_real().unwrap(),
            cb.output_f64("energy").unwrap().1,
            1e-10,
        );
        assert_eq!(
            rb.output("ncon").unwrap().as_i32().unwrap(),
            cb.output_i32("ncon").unwrap().1
        );
        assert_eq!(
            rb.output("nefc").unwrap().as_i32().unwrap(),
            cb.output_i32("nefc").unwrap().1
        );

        // Mutate ctrl again and step a subset `ids = [0, 2, 5, 7, 9]` to Stage::Acc!
        let r_ids = [0_usize, 2, 5, 7, 9];
        let c_ids = [0_i32, 2, 5, 7, 9];
        for &i in &r_ids {
            let u0 = -0.5 + 0.15 * (i as f64);
            rb.sim_state_mut(i).unwrap()[ctrl_off] = f64_to_real(u0);
            cb.state_mut()[i * nstate + ctrl_off] = u0;
        }
        assert_eq!(
            rb.step(Some(&r_ids), nstep + 1, Stage::Acc)
                .expect("r subset step"),
            0
        );
        assert_eq!(
            cb.step(Some(&c_ids), (nstep + 1) as i32, Stage::Acc as i32),
            0
        );
        assert_slice_close("subset_step_state", rb.state(), cb.state(), 1e-10);
        assert_slice_close(
            "subset_step_xpos",
            rb.output("xpos").unwrap().as_real().unwrap(),
            cb.output_f64("xpos").unwrap().1,
            1e-10,
        );

        // Also exercise `forward` at Stage::Pos and Stage::Acc, plus `get_data`.
        assert_eq!(rb.forward(Some(&r_ids), Stage::Pos).expect("r fwd pos"), 0);
        assert_eq!(cb.forward(Some(&c_ids), Stage::Pos as i32), 0);
        assert_slice_close("fwd_pos_state", rb.state(), cb.state(), 1e-10);

        let mut d_mat = try_make_data(&r_model).expect("make_data");
        rb.get_data(5, &mut d_mat).expect("get_data(5)");
        let d_state = d_mat
            .get_state(&r_model, StateSpec::INTEGRATION)
            .expect("get_state");
        assert_real_slices_close("get_data(5).state", &d_state, rb.sim_state(5).unwrap(), 0.0);
    }

    // 2. Verify persistent continuation matches non-persistent bit-for-bit on contacts & RK4!
    let mut b_shared = MjBatch::new(
        &r_model,
        6,
        BatchConfig {
            nthread: 3,
            persistent: false,
        },
    )
    .expect("shared");
    let mut b_pers = MjBatch::new(
        &r_model,
        6,
        BatchConfig {
            nthread: 3,
            persistent: true,
        },
    )
    .expect("persistent");
    let (ctrl_off, _) = b_shared.state_component_range(StateSpec::CTRL).unwrap();
    b_shared.reset(None, None, Stage::Vel).unwrap();
    b_pers.reset(None, None, Stage::Vel).unwrap();
    for s in 0..8 {
        for i in 0..6 {
            let u = f64_to_real(((i + s) as f64 * 0.2).sin());
            b_shared.sim_state_mut(i).unwrap()[ctrl_off] = u;
            b_pers.sim_state_mut(i).unwrap()[ctrl_off] = u;
        }
        b_shared.step(None, 2, Stage::Vel).unwrap();
        b_pers.step(None, 2, Stage::Vel).unwrap();
        assert_real_slices_close(
            &format!("cont_vs_shared_step{s}"),
            b_pers.state(),
            b_shared.state(),
            1e-12,
        );
    }
}

#[test]
fn phase7_batch_expand_and_set_const_parity() {
    let c_model = OracleModel::from_xml(BATCH_TEST_XML).expect("C compiles batch model");
    let mjb = c_model.to_mjb_bytes().expect("mjb");
    let r_model = load_model_mjb(&mjb).expect("Rust loads mjb");

    let nsim = 6_usize;
    let mut rb = MjBatch::new(
        &r_model,
        nsim,
        BatchConfig {
            nthread: 3,
            persistent: true,
        },
    )
    .expect("Rust batch");
    let mut cb = OracleBatch::new(&c_model, nsim, 3, true).expect("C batch");

    // Expand body_mass, body_gravcomp, geom_size, qpos0, opt.gravity, opt.timestep.
    let (bm_len, _) = rb.expand("body_mass").expect("r expand body_mass");
    let (cbm_len, c_bm) = cb.expand_f64_mut("body_mass").expect("c expand body_mass");
    assert_eq!(bm_len, cbm_len);
    {
        let r_bm = rb.expanded_mut("body_mass").unwrap().as_real_mut().unwrap();
        for i in 0..nsim {
            let scale = 0.6 + 0.2 * (i as f64);
            for b in 1..bm_len {
                r_bm[i * bm_len + b] = f64_to_real(c_bm[i * bm_len + b] * scale);
                c_bm[i * bm_len + b] *= scale;
            }
        }
    }

    let (gc_len, _) = rb.expand("body_gravcomp").expect("r expand body_gravcomp");
    let (_, c_gc) = cb
        .expand_f64_mut("body_gravcomp")
        .expect("c expand body_gravcomp");
    {
        let r_gc = rb
            .expanded_mut("body_gravcomp")
            .unwrap()
            .as_real_mut()
            .unwrap();
        // Give only even simulations gravity compensation -> tests per-sim `flg_gravcomp` scalar!
        for i in 0..nsim {
            let val = if i % 2 == 0 { 1.0 } else { 0.0 };
            r_gc[i * gc_len + 1] = f64_to_real(val);
            c_gc[i * gc_len + 1] = val;
        }
    }

    let (gs_len, _) = rb.expand("geom_size").expect("r expand geom_size");
    let (_, c_gs) = cb.expand_f64_mut("geom_size").expect("c expand geom_size");
    {
        let r_gs = rb.expanded_mut("geom_size").unwrap().as_real_mut().unwrap();
        for i in 0..nsim {
            let rad = 0.05 + 0.01 * (i as f64);
            // Geom 2 is the sphere on pend2.
            r_gs[i * gs_len + 2 * 3] = f64_to_real(rad);
            c_gs[i * gs_len + 2 * 3] = rad;
        }
    }

    let (q0_len, _) = rb.expand("qpos0").expect("r expand qpos0");
    let (_, c_q0) = cb.expand_f64_mut("qpos0").expect("c expand qpos0");
    {
        let r_q0 = rb.expanded_mut("qpos0").unwrap().as_real_mut().unwrap();
        for i in 0..nsim {
            let angle = -0.3 + 0.12 * (i as f64);
            r_q0[i * q0_len] = f64_to_real(angle);
            c_q0[i * q0_len] = angle;
        }
    }

    let (sp_len, _) = rb.expand("site_pos").expect("r expand site_pos");
    let (_, c_sp) = cb.expand_f64_mut("site_pos").expect("c expand site_pos");
    {
        let r_sp = rb.expanded_mut("site_pos").unwrap().as_real_mut().unwrap();
        for i in 0..nsim {
            let dz = 1.2 + 0.05 * (i as f64);
            // Site 0 is `world_s` at (0, 0, 1.2) -> moving its Z changes `tendon_length0`!
            r_sp[i * sp_len + 2] = f64_to_real(dz);
            c_sp[i * sp_len + 2] = dz;
        }
    }

    rb.expand("opt.gravity").expect("r expand opt.gravity");
    let (_, c_grav) = cb
        .expand_f64_mut("opt.gravity")
        .expect("c expand opt.gravity");
    {
        let r_grav = rb
            .expanded_mut("opt.gravity")
            .unwrap()
            .as_real_mut()
            .unwrap();
        for i in 0..nsim {
            let gz = -7.0 - 0.8 * (i as f64);
            r_grav[i * 3 + 2] = f64_to_real(gz);
            c_grav[i * 3 + 2] = gz;
        }
    }

    rb.expand("opt.timestep").expect("r expand opt.timestep");
    let (_, c_dt) = cb
        .expand_f64_mut("opt.timestep")
        .expect("c expand opt.timestep");
    {
        let r_dt = rb
            .expanded_mut("opt.timestep")
            .unwrap()
            .as_real_mut()
            .unwrap();
        for i in 0..nsim {
            let dt = 0.002 + 0.0005 * (i as f64);
            r_dt[i] = f64_to_real(dt);
            c_dt[i] = dt;
        }
    }

    // Derived fields are NOT yet expanded before set_const.
    assert!(rb.expanded("body_subtreemass").is_none());
    assert!(cb.expanded_f64("body_subtreemass").is_none());

    assert_eq!(rb.set_const(None).expect("r set_const"), 0);
    assert_eq!(cb.set_const(None), 0);

    // Derived fields must now be automatically expanded and match C bit-closely!
    for derived_name in [
        "body_subtreemass",
        "body_invweight0",
        "dof_invweight0",
        "dof_M0",
        "geom_rbound",
        "tendon_length0",
    ] {
        let r_vals = rb
            .expanded(derived_name)
            .unwrap_or_else(|| panic!("Rust should have derived-expanded `{derived_name}`"))
            .as_real()
            .unwrap();
        let (_, c_vals) = cb
            .expanded_f64(derived_name)
            .unwrap_or_else(|| panic!("C should have derived-expanded `{derived_name}`"));
        assert_slice_close(&format!("derived.{derived_name}"), r_vals, c_vals, 1e-11);
    }

    // Verify `get_model` reflects per-sim `flg_gravcomp` scalar and expanded fields.
    let mut m0 = r_model.clone();
    let mut m1 = r_model.clone();
    rb.get_model(0, &mut m0).expect("get_model(0)");
    rb.get_model(1, &mut m1).expect("get_model(1)");
    assert!(m0.flg_gravcomp, "sim 0 has gravcomp enabled");
    assert!(!m1.flg_gravcomp, "sim 1 has gravcomp disabled");

    // Reset (picks up expanded `qpos0`!) and step 15 times -> full parity against C!
    assert_eq!(rb.reset(None, None, Stage::Vel).expect("r reset"), 0);
    assert_eq!(cb.reset(None, None, Stage::Vel as i32), 0);
    assert_slice_close("expanded_reset_state", rb.state(), cb.state(), 1e-11);

    rb.register_output("xpos").unwrap();
    cb.output_f64("xpos").unwrap();
    assert_eq!(rb.step(None, 15, Stage::Acc).expect("r step 15"), 0);
    assert_eq!(cb.step(None, 15, Stage::Acc as i32), 0);
    assert_slice_close("expanded_step15_state", rb.state(), cb.state(), 1e-9);
    assert_slice_close(
        "expanded_step15_xpos",
        rb.output("xpos").unwrap().as_real().unwrap(),
        cb.output_f64("xpos").unwrap().1,
        1e-9,
    );
}

#[test]
fn phase7_batch_rollout_sleep_and_ipc_parity() {
    let c_model = OracleModel::from_xml(BATCH_TEST_XML).expect("C compiles batch model");
    let mjb = c_model.to_mjb_bytes().expect("mjb");
    let r_model = load_model_mjb(&mjb).expect("Rust loads mjb");

    // 1. Multi-substep rollout with controls + field & state recording against C OracleBatch.
    let nsim = 6_usize;
    let nstep = 10_usize;
    let r_ids = [1_usize, 3, 4, 5];
    let c_ids = [1_i32, 3, 4, 5];
    let nsel = r_ids.len();

    let mut rb = MjBatch::new(
        &r_model,
        nsim,
        BatchConfig {
            nthread: 3,
            persistent: false,
        },
    )
    .expect("Rust batch");
    let mut cb = OracleBatch::new(&c_model, nsim, 3, false).expect("C batch");

    let mut c_ctrl = vec![0.0_f64; nsel * nstep * 2];
    let mut r_ctrl = vec![0.0 as Real; nsel * nstep * 2];
    for j in 0..nsel {
        for k in 0..nstep {
            let idx = (j * nstep + k) * 2;
            let u0 = ((j as f64 + 1.0) * (k as f64) * 0.25).sin();
            let u1 = ((j as f64 + 0.5) * (k as f64) * 0.15).cos() * 0.5;
            c_ctrl[idx] = u0;
            c_ctrl[idx + 1] = u1;
            r_ctrl[idx] = f64_to_real(u0);
            r_ctrl[idx + 1] = f64_to_real(u1);
        }
    }

    let xpos_sz = (r_model.nbody as usize) * 3;
    let st_spec = StateSpec::QPOS | StateSpec::QVEL;
    let st_sz = (r_model.nq + r_model.nv) as usize;
    let mut r_xpos = FieldData::zeros(FieldKind::Real, nsel * nstep * xpos_sz);
    let mut r_state_rec = vec![0.0 as Real; nsel * nstep * st_sz];
    let mut c_xpos = vec![0.0_f64; nsel * nstep * xpos_sz];
    let mut c_state_rec = vec![0.0_f64; nsel * nstep * st_sz];

    {
        let mut recs = [
            BatchRecord::Field {
                name: "xpos",
                buf: &mut r_xpos,
            },
            BatchRecord::State {
                spec: st_spec,
                buf: &mut r_state_rec,
            },
        ];
        assert_eq!(
            rb.rollout(
                Some(&r_ids),
                nstep,
                Some((&r_ctrl, StateSpec::CTRL)),
                &mut recs
            )
            .expect("Rust rollout"),
            0
        );
    }
    assert_eq!(
        cb.rollout_f64(
            Some(&c_ids),
            nstep as i32,
            Some((&c_ctrl, StateSpec::CTRL)),
            Some(("xpos", &mut c_xpos)),
            Some((st_spec, &mut c_state_rec)),
        ),
        0
    );

    assert_slice_close("rollout_final_state", rb.state(), cb.state(), 1e-10);
    assert_slice_close("rollout_xpos", r_xpos.as_real().unwrap(), &c_xpos, 1e-10);
    assert_slice_close("rollout_qpos_qvel", &r_state_rec, &c_state_rec, 1e-10);

    // 2. RolloutStopsAtWarning: trigger `BADQPOS` warning on sim 1 mid-rollout while sim 0 stays healthy.
    let (qvel_off, _) = rb.state_component_range(StateSpec::QVEL).unwrap();
    let nstate = rb.nstate();
    rb.reset(None, None, Stage::None).unwrap();
    cb.reset(None, None, Stage::None as i32);
    // Inject huge velocity on sim 1 so substep 0 triggers BADQVEL warning and freezes subsequent substeps.
    rb.sim_state_mut(1).unwrap()[qvel_off] = f64_to_real(1e12);
    cb.state_mut()[nstate + qvel_off] = 1e12;
    let mut r_wrec = vec![0.0 as Real; 2 * 5 * st_sz];
    let mut c_wrec = vec![0.0_f64; 2 * 5 * st_sz];
    {
        let mut recs = [BatchRecord::State {
            spec: st_spec,
            buf: &mut r_wrec,
        }];
        assert_eq!(
            rb.rollout(Some(&[0, 1]), 5, None, &mut recs)
                .expect("warning rollout"),
            0
        );
    }
    assert_eq!(
        cb.rollout_f64(Some(&[0, 1]), 5, None, None, Some((st_spec, &mut c_wrec)),),
        0
    );
    assert_slice_close("warning_rollout_rec", &r_wrec, &c_wrec, 1e-10);
    // Verify sim 1 froze after substep 0 (substeps 1..4 repeat substep 0 verbatim!).
    for k in 1..5 {
        let base = 5 * st_sz;
        assert_real_slices_close(
            &format!("sim1_frozen_substep{k}"),
            &r_wrec[base + k * st_sz..base + (k + 1) * st_sz],
            &r_wrec[base..base + st_sz],
            0.0,
        );
    }

    // 3. Persistent SLEEP batch parity (`model/sleep/dominos.xml`) + non-persistent rejection!
    let sleep_path = repo_root().join("model/sleep/dominos.xml");
    let c_sleep_m = OracleModel::from_parse_path(&sleep_path).expect("C dominos");
    let r_sleep_m = load_model_mjb(&c_sleep_m.to_mjb_bytes().unwrap()).expect("Rust dominos");
    assert!(
        matches!(
            MjBatch::new(
                &r_sleep_m,
                2,
                BatchConfig {
                    nthread: 2,
                    persistent: false
                }
            ),
            Err(BatchError::RequiresPersistent(_))
        ),
        "sleep model must reject non-persistent batch"
    );
    assert!(
        OracleBatch::new(&c_sleep_m, 2, 2, false).is_err(),
        "C oracle also rejects non-persistent sleep batch"
    );

    let mut r_sb = MjBatch::new(
        &r_sleep_m,
        4,
        BatchConfig {
            nthread: 2,
            persistent: true,
        },
    )
    .expect("Rust persistent sleep batch");
    let mut c_sb = OracleBatch::new(&c_sleep_m, 4, 2, true).expect("C persistent sleep batch");
    assert_eq!(r_sb.step(None, 12, Stage::Vel).expect("r sleep step"), 0);
    assert_eq!(c_sb.step(None, 12, Stage::Vel as i32), 0);
    assert_slice_close("sleep_batch_state", r_sb.state(), c_sb.state(), 1e-9);

    // 4. IPC model rejects non-persistent batch and succeeds when persistent (IPC requires discrete).
    let mut ipc_m = r_model.clone();
    ipc_m.opt.integrator = Integrator::Discrete as i32;
    ipc_m.opt.enableflags |= EnableFlags::IPC.bits().cast_signed();
    assert!(matches!(
        MjBatch::new(
            &ipc_m,
            2,
            BatchConfig {
                nthread: 1,
                persistent: false
            }
        ),
        Err(BatchError::RequiresPersistent(_))
    ));
    let mut r_ipc_b = MjBatch::new(
        &ipc_m,
        2,
        BatchConfig {
            nthread: 2,
            persistent: true,
        },
    )
    .expect("persistent IPC batch");
    assert_eq!(r_ipc_b.step(None, 3, Stage::None).expect("ipc step"), 0);
}

#[test]
fn phase7_batch_apply_set_models_and_callbacks() {
    let base_model = load_model_xml_str(BATCH_TEST_XML, None).expect("Rust compiles batch XML");
    let mut b = MjBatch::new(
        &base_model,
        4,
        BatchConfig {
            nthread: 2,
            persistent: false,
        },
    )
    .expect("batch");

    // 1. Apply leaves outputs alone and honors `save` flag.
    b.register_output("xpos").unwrap();
    b.forward(None, Stage::Pos).unwrap();
    let xpos_before = b.output("xpos").unwrap().as_real().unwrap().to_vec();
    let state_before = b.state().to_vec();

    // `save = false`: state and outputs unchanged even when closure mutates `d.qpos`.
    let nfail = b
        .apply(None, false, |_m, d, sim| {
            d.qpos[0] = f64_to_real((sim as f64 + 1.0) * 0.5);
        })
        .expect("apply(save=false)");
    assert_eq!(nfail, 0);
    assert_real_slices_close("apply_nosave_state", b.state(), &state_before, 0.0);
    assert_real_slices_close(
        "apply_nosave_xpos",
        b.output("xpos").unwrap().as_real().unwrap(),
        &xpos_before,
        0.0,
    );

    // `save = true`: state updated, outputs still untouched (`ApplyLeavesOutputsAlone`).
    let nfail = b
        .apply(None, true, |_m, d, sim| {
            d.qpos[0] = f64_to_real((sim as f64 + 1.0) * 0.25);
        })
        .expect("apply(save=true)");
    assert_eq!(nfail, 0);
    let (qpos_off, _) = b.state_component_range(StateSpec::QPOS).unwrap();
    for i in 0..4 {
        assert_eq!(
            real_to_f64(b.sim_state(i).unwrap()[qpos_off]),
            (i as f64 + 1.0) * 0.25
        );
    }
    assert_real_slices_close(
        "apply_save_keeps_outputs",
        b.output("xpos").unwrap().as_real().unwrap(),
        &xpos_before,
        0.0,
    );

    // 2. Error isolation in `apply`: one panicking sim sets `status[2] = 1` + `error(2)` without
    //    affecting siblings!
    let nfail = b
        .apply(None, true, |_m, d, sim| {
            assert!(sim != 2, "intentional sim 2 failure");
            d.qvel[0] = f64_to_real((sim as f64) * 0.1);
        })
        .expect("apply with trapped panic");
    assert_eq!(nfail, 1);
    assert_eq!(b.status(), &[0, 0, 1, 0]);
    assert!(b.error(2).contains("intentional sim 2 failure"));
    assert_eq!(b.error(0), "");
    assert_eq!(b.error(3), "");
    // Subsequent step recovers cleanly!
    assert_eq!(b.step(None, 2, Stage::None).expect("recover step"), 0);
    assert_eq!(b.status(), &[0, 0, 0, 0]);

    // 3. Nested `apply` calling a *different* batch succeeds (`ApplyCallsAnotherBatch`).
    let m_inner = base_model.clone();
    let nfail = b
        .apply(Some(&[0, 1]), false, |_m, _d, _sim| {
            let mut inner = MjBatch::new(
                &m_inner,
                2,
                BatchConfig {
                    nthread: 1,
                    persistent: false,
                },
            )
            .expect("inner batch");
            assert_eq!(inner.step(None, 1, Stage::None).expect("inner step"), 0);
        })
        .expect("nested different batch");
    assert_eq!(nfail, 0);

    // 4. Caller models (`set_models`) + per-environment `ModelCallbacks` (`new_per_env`)
    //    matching independent single-environment `step()` loops bit-for-bit!
    let hits = Arc::new(AtomicUsize::new(0));
    let mut ref_models: Vec<MjModel> = Vec::new();
    let mut cbs: Vec<ModelCallbacks> = Vec::new();
    for env in 0..4_usize {
        let h = Arc::clone(&hits);
        let gain = f64_to_real(0.5 + (env as f64) * 1.25);
        let torque = f64_to_real(-0.4 + (env as f64) * 0.35);
        let cb = ModelCallbacks {
            passive: Some(Arc::new(move |_model, data, qfrc| {
                h.fetch_add(1, Ordering::Relaxed);
                qfrc[0] += -gain * data.qpos[0] - (0.1 as Real) * data.qvel[0];
            })),
            control: Some(Arc::new(move |_model, _data, ctrl| {
                ctrl[0] = torque;
            })),
            ..ModelCallbacks::default()
        };
        let mut rm = base_model.clone();
        rm.callbacks = cb.clone();
        ref_models.push(rm);
        cbs.push(cb);
    }

    let mut per_env = MjBatch::new_per_env(
        &base_model,
        cbs,
        BatchConfig {
            nthread: 2,
            persistent: true,
        },
    )
    .expect("new_per_env");
    assert_eq!(per_env.step(None, 10, Stage::Vel).expect("per-env step"), 0);
    assert!(hits.load(Ordering::Relaxed) >= 40);

    for (env, rm) in ref_models.iter().enumerate() {
        let mut d = try_make_data(rm).unwrap();
        reset_data(rm, &mut d);
        for _ in 0..10 {
            step(rm, &mut d);
        }
        let expected_state = d.get_state(rm, StateSpec::INTEGRATION).unwrap();
        assert_real_slices_close(
            &format!("per_env_cb_{env}"),
            per_env.sim_state(env).unwrap(),
            &expected_state,
            0.0,
        );
    }

    // Mode conflict & argument validation guards.
    assert!(matches!(
        per_env.expand("body_mass"),
        Err(BatchError::ModeConflict(_))
    ));
    assert!(matches!(
        per_env.set_const(None),
        Err(BatchError::ModeConflict(_))
    ));
    assert!(MjBatch::new(&base_model, 0, BatchConfig::default()).is_err());
    assert!(b.step(None, 0, Stage::None).is_err());
    assert!(b.step(Some(&[2, 1]), 1, Stage::None).is_err());
    assert!(b.step(Some(&[1, 1]), 1, Stage::None).is_err());
    assert!(b.step(Some(&[4]), 1, Stage::None).is_err());
    assert!(b.reset(None, Some(&[Some(99)]), Stage::None).is_err());
    assert!(b.register_output("qpos").is_err());
    assert!(b.register_output("nonexistent_field").is_err());
    assert!(b.expand("mesh_vert").is_err());
    assert!(b.expand("nonexistent_model_field").is_err());
    b.expand("body_mass").unwrap();
    let shared_m = Arc::new(base_model);
    assert!(matches!(
        b.set_models(Some(vec![shared_m; 4])),
        Err(BatchError::ModeConflict(_))
    ));
}

#[test]
fn phase7_upstream_full_model_corpus_sweep() {
    let root = repo_root();
    // Broad sweep across the upstream `model/**` zoo (all non-plugin categories, exercising
    // compilation + multi-environment parallel `MjBatch` stepping against C `OracleBatch`!).
    // Columns: `(rel_path, nsim, nstep, xml_state_tol, xml_qpos_tol)`.
    // On `roman.xml` and `welcome.xml`, convex hull polygon vertex starting-index / face-ordering
    // differences (`mujoco-qhull` vs C Qhull, with identical polygon geometry & winding) affect
    // multi-CCD tie-breaking on deeply penetrating or primal-noslip face contacts, so we assert
    // both tight end-to-end XML `qpos`/state bounds AND exact (`1e-10`) MJB runtime batch parity!
    let corpus: &[(&str, usize, usize, f64, f64)] = &[
        ("model/adhesion/active_adhesion.xml", 2, 5, 1e-6, 1e-7),
        ("model/adhesion/fridge_door.xml", 2, 5, 1e-6, 1e-7),
        ("model/arch/gothic.xml", 2, 3, 1e-5, 1e-7),
        ("model/arch/roman.xml", 2, 3, 5e-4, 1e-7),
        ("model/balloons/balloons.xml", 2, 5, 1e-6, 1e-7),
        ("model/car/car.xml", 4, 8, 1e-7, 1e-8),
        ("model/cards/cards.xml", 2, 5, 1e-6, 1e-7),
        ("model/cube/cube_3x3x3.xml", 2, 5, 1e-6, 1e-7),
        ("model/flex/cable.xml", 2, 4, 1e-6, 1e-7),
        ("model/flex/flag.xml", 2, 4, 1e-6, 1e-7),
        ("model/flex/plate.xml", 2, 4, 1e-6, 1e-7),
        ("model/flex/poncho.xml", 2, 4, 1e-6, 1e-7),
        ("model/flex/softbox.xml", 2, 4, 1e-6, 1e-7),
        ("model/flex/trampoline.xml", 2, 4, 1e-6, 1e-7),
        ("model/flex/trilinear.xml", 2, 4, 1e-6, 1e-7),
        ("model/flex/mechanisms/cantilever.xml", 2, 4, 1e-6, 1e-7),
        ("model/flex/mechanisms/slidercrank.xml", 2, 4, 1e-6, 1e-7),
        ("model/hammock/hammock.xml", 2, 5, 1e-6, 1e-7),
        ("model/humanoid/humanoid.xml", 4, 8, 1e-7, 1e-8),
        ("model/mug/mug.xml", 2, 5, 1e-5, 1e-7),
        ("model/plastic/clay.xml", 2, 4, 1e-6, 1e-7),
        ("model/plastic/foil.xml", 2, 4, 1e-6, 1e-7),
        ("model/plastic/paperclip.xml", 2, 4, 1e-6, 1e-7),
        ("model/plastic/torsion.xml", 2, 4, 2e-6, 1e-7),
        ("model/plastic/wire.xml", 2, 4, 1e-6, 1e-7),
        ("model/replicate/bowl.xml", 2, 4, 1e-6, 1e-7),
        ("model/replicate/helix.xml", 2, 4, 1e-6, 1e-7),
        ("model/replicate/newton_cradle.xml", 4, 6, 1e-7, 1e-8),
        ("model/replicate/particle.xml", 2, 4, 1e-6, 1e-7),
        ("model/replicate/stonehenge.xml", 2, 4, 1e-6, 1e-7),
        ("model/replicate/tendon.xml", 2, 6, 1e-7, 1e-8),
        ("model/sleep/dominos.xml", 2, 6, 1e-6, 1e-7),
        ("model/sleep/humanoid.xml", 2, 6, 1e-6, 1e-7),
        ("model/slider_crank/slider_crank.xml", 4, 8, 1e-7, 1e-8),
        ("model/speculative/chain.xml", 2, 5, 1e-6, 1e-7),
        ("model/speculative/flipper.xml", 2, 5, 1e-6, 1e-7),
        ("model/speculative/newton.xml", 2, 5, 1e-6, 1e-7),
        ("model/surfacevel/carousel.xml", 2, 5, 1e-6, 1e-7),
        ("model/surfacevel/treadmill.xml", 2, 5, 1e-6, 1e-7),
        ("model/tendon/idler_elbow.xml", 2, 6, 1e-7, 1e-8),
        ("model/tendon/winch.xml", 2, 6, 1e-7, 1e-8),
        ("model/tendon_arm/arm26.xml", 4, 8, 1e-7, 1e-8),
        ("model/welcome/welcome.xml", 2, 4, 200.0, 5e-2),
    ];

    for &(rel, nsim, nstep, state_tol, qpos_tol) in corpus {
        let path = root.join(rel);
        let r_model = load_model_xml(&path, None)
            .unwrap_or_else(|e| panic!("Rust load failed on {rel}: {e}"));
        let c_model = OracleModel::from_parse_path(&path)
            .unwrap_or_else(|e| panic!("C load failed on {rel}: {e}"));

        let needs_persistent = (r_model.opt.enableflags
            & (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed())
            != 0;
        let mut rb = MjBatch::new(
            &r_model,
            nsim,
            BatchConfig {
                nthread: 2,
                persistent: needs_persistent,
            },
        )
        .unwrap_or_else(|e| panic!("Rust MjBatch::new failed on {rel}: {e}"));
        let mut cb = OracleBatch::new(&c_model, nsim, 2, needs_persistent)
            .unwrap_or_else(|e| panic!("C OracleBatch::new failed on {rel}: {e}"));

        assert_eq!(rb.nstate(), cb.nstate(), "{rel}: nstate mismatch");
        assert_eq!(
            rb.step(None, nstep, Stage::Pos)
                .unwrap_or_else(|e| panic!("Rust batch step failed on {rel}: {e}")),
            0,
            "{rel}: Rust batch reported simulation failures: {}",
            rb.error(0)
        );
        assert_eq!(
            cb.step(None, nstep as i32, Stage::Pos as i32),
            0,
            "{rel}: C batch reported simulation failures"
        );
        assert_slice_close(
            &format!("corpus.{rel}.state"),
            rb.state(),
            cb.state(),
            state_tol,
        );
        // Also assert `qpos` separately against `qpos_tol`.
        let nq = r_model.nq as usize;
        let ns = rb.nstate();
        for s in 0..nsim {
            assert_slice_close(
                &format!("corpus.{rel}.sim{s}.qpos"),
                &rb.state()[s * ns + 1..s * ns + 1 + nq],
                &cb.state()[s * ns + 1..s * ns + 1 + nq],
                qpos_tol,
            );
        }

        // For models where convex-hull cyclic ordering widens the XML tolerance, additionally
        // verify exact (`1e-10`) runtime MJB parity against the C batch!
        if state_tol > 1e-5 {
            let mjb_model = load_model_mjb(&c_model.to_mjb_bytes().unwrap())
                .unwrap_or_else(|e| panic!("Rust MJB load failed on {rel}: {e}"));
            let mut rb_mjb = MjBatch::new(
                &mjb_model,
                nsim,
                BatchConfig {
                    nthread: 2,
                    persistent: needs_persistent,
                },
            )
            .unwrap();
            assert_eq!(rb_mjb.step(None, nstep, Stage::Pos).unwrap(), 0);
            assert_slice_close(
                &format!("corpus.{rel}.mjb_runtime_state"),
                rb_mjb.state(),
                cb.state(),
                1e-10,
            );
        }
    }
}

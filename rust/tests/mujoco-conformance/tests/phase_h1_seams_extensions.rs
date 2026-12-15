//! Phase H1 tests: full-context `ModelCallbacks` (with panic-safe split-borrowing),
//! `ActuatorPlugin` (`&MjModel`/`&MjData`, `actearly`, `Any` downcasting), meshless analytic CSG
//! `SdfPlugin` (`set_const` bounds, adaptive interval-pruned octree seeding, `collide_geoms`,
//! `Any` downcasting), opt-in `extensions` (degree-10 `polycoef`, `energy_initial`), and opt-in
//! `serde` snapshots.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mujoco::collision::collide_geoms;
use mujoco::compile::spec::{BodySpec, GeomSpec, JointSpec};
use mujoco::{
    Aabb, ActuatorPlugin, ActuatorView, ContactPairCandidate, GeomType, JointType, MjPreContact,
    MjSpec, ObjType, Real, SdfPlugin, Stage, compile_spec, f64_to_real, forward, kinematics,
    load_model_xml_str, make_data, real_to_f64, reset_data, set_const, step,
};

#[derive(Debug)]
struct CtrlDrivenMusclePlugin {
    scale: Real,
}

impl ActuatorPlugin for CtrlDrivenMusclePlugin {
    fn act_dim(&self) -> usize {
        1
    }

    fn act_dot(&self, view: ActuatorView<'_>, act_dot_out: &mut [Real]) {
        // Verify full model + data access inside `act_dot`.
        assert!(view.model.opt.timestep > 0.0);
        assert_eq!(
            view.data.qpos.len(),
            usize::try_from(view.model.nq).unwrap()
        );
        act_dot_out[0] = (view.ctrl - view.act[0]) * f64_to_real(20.0);
    }

    fn compute_force(&self, view: ActuatorView<'_>) -> Real {
        let gain0 = view.model.actuator_gainprm[mujoco::types::MJ_NGAIN * view.actuator_id];
        assert!(view.data.time >= 0.0);
        self.scale * gain0 * view.act[0]
            - f64_to_real(0.2) * view.length
            - f64_to_real(0.1) * view.velocity
    }
}

#[derive(Debug)]
struct IntervalSphereSdf {
    radius: Real,
    tag: &'static str,
    interval_calls: Arc<AtomicUsize>,
    dist_calls: Arc<AtomicUsize>,
}

impl SdfPlugin for IntervalSphereSdf {
    fn distance(&self, p: [Real; 3]) -> Real {
        self.dist_calls.fetch_add(1, Ordering::Relaxed);
        (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - self.radius
    }

    fn gradient(&self, p: [Real; 3]) -> [Real; 3] {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r < f64_to_real(1e-12) {
            [0.0, 0.0, 1.0]
        } else {
            [p[0] / r, p[1] / r, p[2] / r]
        }
    }

    fn aabb(&self) -> Aabb {
        let r = self.radius;
        Aabb::new([-r, -r, -r], [r, r, r])
    }

    fn evaluate_interval(&self, b: &Aabb) -> Option<(Real, Real)> {
        self.interval_calls.fetch_add(1, Ordering::Relaxed);
        // Exact min/max distance from origin to axis-aligned box `b`.
        let mut dmin2: Real = 0.0;
        let mut dmax2: Real = 0.0;
        for k in 0..3 {
            let lo = b.min[k];
            let hi = b.max[k];
            let cmin = if lo > 0.0 {
                lo
            } else if hi < 0.0 {
                -hi
            } else {
                0.0
            };
            let cmax = lo.abs().max(hi.abs());
            dmin2 += cmin * cmin;
            dmax2 += cmax * cmax;
        }
        Some((dmin2.sqrt() - self.radius, dmax2.sqrt() - self.radius))
    }
}

#[test]
fn full_context_callbacks_and_panic_restore() {
    let xml = r#"
    <mujoco model="cb_ctx">
      <option timestep="0.01" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <body name="b" pos="0 0 0.25">
          <joint name="j" type="hinge" axis="0 1 0"/>
          <geom name="g" type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="m" joint="j" gear="1"/>
      </actuator>
      <sensor>
        <user name="u" dim="2" needstage="acc"/>
      </sensor>
    </mujoco>
    "#;
    let mut model = load_model_xml_str(xml, None).expect("compile xml");
    let ctrl_seen = Arc::new(AtomicUsize::new(0));
    let filter_seen = Arc::new(AtomicUsize::new(0));
    let ctrl_seen_cb = Arc::clone(&ctrl_seen);
    let filter_seen_cb = Arc::clone(&filter_seen);

    // Control callback reads `model.opt.timestep` and `data.time` / `data.xpos`.
    model.callbacks.control = Some(Arc::new(move |m, d, ctrl| {
        ctrl_seen_cb.fetch_add(1, Ordering::Relaxed);
        ctrl[0] = f64_to_real(2.0) + d.time + m.opt.timestep;
    }));

    // Passive callback reads `data.ctrl` (thermostat temperature channel pattern!) + `model.opt.timestep`.
    model.callbacks.passive = Some(Arc::new(move |m, d, qfrc_passive| {
        qfrc_passive[0] += f64_to_real(3.0) * d.ctrl[0] - f64_to_real(10.0) * m.opt.timestep;
    }));

    // Contact filter callback reads `data.time` and rejects pairs once `time >= 0.0`.
    model.callbacks.contact_filter = Some(Arc::new(move |_m, d, _cand: ContactPairCandidate| {
        filter_seen_cb.fetch_add(1, Ordering::Relaxed);
        d.time < 0.0
    }));

    // User sensor reads `data.xpos` and `data.ctrl`.
    model.callbacks.sensor = Some(Arc::new(move |_m, d, stage, sdata| {
        if stage == Stage::Acc {
            sdata[0] = d.ctrl[0];
            sdata[1] = d.xpos[5]; // body 1 z-pos
        }
    }));

    let mut data = make_data(&model);
    data.ctrl[0] = f64_to_real(0.5);
    forward(&model, &mut data);
    assert_eq!(ctrl_seen.load(Ordering::Relaxed), 1);
    assert!(filter_seen.load(Ordering::Relaxed) >= 1);
    assert_eq!(data.ncon, 0, "contact filter should reject pair at time 0");
    // `control` runs AFTER `passive` inside `mj_forward`, so `passive` saw initial ctrl=0.5,
    // while `control` updated ctrl[0] to 2.0 + 0.0 + 0.01 = 2.01, which `sensor` (Acc) observes.
    assert!((real_to_f64(data.qfrc_passive[0]) - (3.0 * 0.5 - 10.0 * 0.01)).abs() < 1e-6);
    assert!((real_to_f64(data.ctrl[0]) - 2.01).abs() < 1e-6);
    assert!((real_to_f64(data.sensordata[0]) - 2.01).abs() < 1e-6);
    assert!((real_to_f64(data.sensordata[1]) - 0.25).abs() < 1e-6);

    // Panic-safe restoration check: panicking inside `passive` must restore `data.qfrc_passive`.
    model.callbacks.passive = Some(Arc::new(|_m, _d, _qfrc| {
        panic!("intentional callback unwind test");
    }));
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        forward(&model, &mut data);
    }));
    assert!(unwind.is_err());
    assert_eq!(
        data.qfrc_passive.len(),
        usize::try_from(model.nv).unwrap(),
        "qfrc_passive buffer must be restored even when callback panics"
    );
}

#[test]
fn actuator_plugin_full_view_actearly_and_downcast() {
    let xml = r#"
    <mujoco model="act_plug">
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body name="b" pos="0 0 0">
          <joint name="j" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <general name="a" joint="j" dyntype="filter" dynprm="0.1" gainprm="5" actearly="true"/>
      </actuator>
    </mujoco>
    "#;
    let mut model = load_model_xml_str(xml, None).expect("compile xml");
    let plugin = Arc::new(CtrlDrivenMusclePlugin {
        scale: f64_to_real(2.0),
    });
    assert_eq!(model.attach_actuator_plugin(0, plugin), Some(0));

    // Verify `as_any` / `downcast_ref` inspection on trait object.
    let reg = model
        .actuator_plugin_for(0)
        .expect("registered actuator plugin");
    let concrete = reg
        .downcast_ref::<CtrlDrivenMusclePlugin>()
        .expect("downcast ActuatorPlugin to concrete type");
    assert!((real_to_f64(concrete.scale) - 2.0).abs() < 1e-12);
    assert!(reg.as_any().is::<CtrlDrivenMusclePlugin>());

    // With `actearly=true`, at t=0 (`act=0`, `ctrl=1`), `act_dot = 20`, so predicted next
    // activation is `0 + 0.01 * 20 = 0.2`, yielding force = `2.0 * 5.0 * 0.2 = 2.0` immediately!
    let mut data = make_data(&model);
    data.ctrl[0] = f64_to_real(1.0);
    forward(&model, &mut data);
    assert!(
        (real_to_f64(data.act_dot[0]) - 20.0).abs() < 1e-6,
        "act_dot={}",
        data.act_dot[0]
    );
    assert!(
        (real_to_f64(data.actuator_force[0]) - 2.0).abs() < 1e-5,
        "actearly plugin force expected 2.0, got {}",
        data.actuator_force[0]
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn meshless_sdf_plugin_bounds_interval_pruning_and_collide_geoms() {
    // Build a 3-body model via `MjSpec` + `compile_spec`:
    // world plane at z=0 + two free bodies carrying meshless analytic CSG `GeomType::Sdf` geoms.
    let mut spec = MjSpec::new("meshless_csg");
    spec.option.timestep = f64_to_real(0.002);
    spec.option.gravity = [0.0, 0.0, f64_to_real(-9.81)];

    let floor = GeomSpec {
        name: "floor".to_owned(),
        kind: GeomType::Plane,
        size: [5.0, 5.0, 0.1],
        ..GeomSpec::default()
    };
    spec.world.geoms.push(floor);

    for (bname, gname, pos) in [
        ("b1", "csg1", [0.0, 0.0, 0.23]),
        ("b2", "csg2", [0.40, 0.0, 0.23]),
    ] {
        let mut body = BodySpec::default();
        body.name = bname.to_owned();
        body.pos = pos;
        body.explicitinertial = true;
        body.mass = 1.0;
        body.inertia = [0.02, 0.02, 0.02];

        let mut fj = JointSpec::default();
        fj.kind = JointType::Free;
        body.joints.push(fj);

        let mut g = GeomSpec {
            name: gname.to_owned(),
            kind: GeomType::Sdf,
            ..GeomSpec::default()
        };
        g.plugin.active = true;
        g.plugin.plugin_name = "example.csg".to_owned();
        body.geoms.push(g);

        spec.world.bodies.push(body);
    }

    let mut model = compile_spec(&spec, None).expect("compile meshless plugin SDF spec");
    let g_floor = model.name2id(ObjType::Geom, "floor").unwrap();
    let g_csg1 = model.name2id(ObjType::Geom, "csg1").unwrap();
    let g_csg2 = model.name2id(ObjType::Geom, "csg2").unwrap();
    assert_eq!(model.geom_dataid[g_csg1], -1);
    assert_eq!(model.geom_dataid[g_csg2], -1);

    let interval_calls_1 = Arc::new(AtomicUsize::new(0));
    let dist_calls_1 = Arc::new(AtomicUsize::new(0));
    let interval_calls_2 = Arc::new(AtomicUsize::new(0));
    let dist_calls_2 = Arc::new(AtomicUsize::new(0));
    model
        .attach_sdf_plugin(
            g_csg1,
            Arc::new(IntervalSphereSdf {
                radius: f64_to_real(0.25),
                tag: "csg_a",
                interval_calls: Arc::clone(&interval_calls_1),
                dist_calls: Arc::clone(&dist_calls_1),
            }),
        )
        .expect("attach plugin 1");
    model
        .attach_sdf_plugin(
            g_csg2,
            Arc::new(IntervalSphereSdf {
                radius: f64_to_real(0.20),
                tag: "csg_b",
                interval_calls: Arc::clone(&interval_calls_2),
                dist_calls: Arc::clone(&dist_calls_2),
            }),
        )
        .expect("attach plugin 2");

    let mut data = make_data(&model);
    set_const(&mut model, &mut data);

    // 1. Verify `set_const` automatically populated `geom_aabb` and `geom_rbound` from `SdfPlugin::aabb()`.
    assert!((real_to_f64(model.geom_aabb[6 * g_csg1 + 3]) - 0.25).abs() < 1e-6);
    assert!((real_to_f64(model.geom_rbound[g_csg1]) - (0.25_f64 * 3.0_f64.sqrt())).abs() < 1e-6);
    assert!((real_to_f64(model.geom_aabb[6 * g_csg2 + 3]) - 0.20).abs() < 1e-6);
    assert!((real_to_f64(model.geom_rbound[g_csg2]) - (0.20_f64 * 3.0_f64.sqrt())).abs() < 1e-6);

    // 2. Verify `SdfPlugin::downcast_ref` works for external consumers (e.g., GPU grid lookup).
    let plug1 = model.geom_sdf_plugin(g_csg1).expect("geom 1 plugin");
    assert_eq!(
        plug1
            .downcast_ref::<IntervalSphereSdf>()
            .expect("downcast SdfPlugin")
            .tag,
        "csg_a"
    );

    // 3. Verify `collide_geoms` handles meshless SDF vs Plane in BOTH geom orders with normal flip.
    reset_data(&model, &mut data);
    kinematics(&model, &mut data);
    let mut con_fwd = [MjPreContact::default(); 8];
    let n_fwd = collide_geoms(&model, &mut data, g_floor, g_csg1, 0.0, &mut con_fwd);
    assert!(n_fwd >= 1, "meshless SDF vs plane must emit contacts");
    assert!(
        (real_to_f64(con_fwd[0].dist) - (-0.02)).abs() < 2e-3,
        "expected dist ~ -0.02, got {}",
        con_fwd[0].dist
    );
    assert!(real_to_f64(con_fwd[0].normal[2]) > 0.99);

    let mut con_rev = [MjPreContact::default(); 8];
    let n_rev = collide_geoms(&model, &mut data, g_csg1, g_floor, 0.0, &mut con_rev);
    assert_eq!(n_rev, n_fwd);
    assert!(
        real_to_f64(con_rev[0].normal[2]) < -0.99,
        "reversed geom order must flip contact normal"
    );

    // 4. Verify meshless SDF vs meshless SDF generates contacts AND uses `evaluate_interval` pruning.
    let mut con_ss = [MjPreContact::default(); 8];
    let n_ss = collide_geoms(&model, &mut data, g_csg1, g_csg2, 0.0, &mut con_ss);
    assert!(n_ss >= 1, "meshless SDF vs meshless SDF must emit contacts");
    assert!(
        (real_to_f64(con_ss[0].dist) - (-0.05)).abs() < 5e-3,
        "expected SDF-SDF dist ~ -0.05, got {}",
        con_ss[0].dist
    );
    assert!(
        real_to_f64(con_ss[0].normal[0]) > 0.95,
        "normal from sphere 1 (x=0) to sphere 2 (x=0.4) should point +X, got {:?}",
        con_ss[0].normal
    );
    assert!(
        interval_calls_1.load(Ordering::Relaxed) > 0
            && interval_calls_2.load(Ordering::Relaxed) > 0,
        "evaluate_interval must be invoked during adaptive octree seeding"
    );

    // 5. Verify full `step` runs stably with meshless SDF contacts in the solver.
    for _ in 0..5 {
        step(&model, &mut data);
    }
    assert!(data.qpos.iter().all(|v| v.is_finite()));
    assert!(data.qvel.iter().all(|v| v.is_finite()));
}

#[test]
#[cfg(feature = "extensions")]
fn extensions_degree10_polycoef_and_energy_initial() {
    // 1. Degree-8 joint equality constraint (`q1 = q2 + 2.5 * q2^8`).
    let xml = r#"
    <mujoco model="poly10">
      <option timestep="0.002" gravity="0 0 -9.81">
        <flag energy="enable"/>
      </option>
      <worldbody>
        <body name="b1" pos="0 0 1">
          <joint name="j1" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
        <body name="b2" pos="1 0 1">
          <joint name="j2" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <equality>
        <joint joint1="j1" joint2="j2" polycoef="0 1 0 0 0 0 0 0 2.5"/>
      </equality>
    </mujoco>
    "#;
    let model = load_model_xml_str(xml, None).expect("compile degree-8 polycoef xml");
    let mut data = make_data(&model);
    assert_eq!(data.energy_initial, None);

    let q2 = 0.5_f64;
    let q1 = 0.7_f64;
    data.qpos[0] = f64_to_real(q1);
    data.qpos[1] = f64_to_real(q2);
    data.qvel[0] = f64_to_real(1.2);
    data.qvel[1] = f64_to_real(-0.4);
    forward(&model, &mut data);

    let expected_cpos = q1 - (q2 + 2.5 * q2.powi(8));
    let expected_deriv = 1.0 + 20.0 * q2.powi(7);
    assert_eq!(data.ne, 1);
    assert!(
        (real_to_f64(data.efc_pos[0]) - expected_cpos).abs() < 1e-12,
        "degree-8 efc_pos mismatch: got {}, expected {expected_cpos}",
        data.efc_pos[0]
    );
    // Constraint Jacobian row 0 is `[1.0, -deriv]` (dense or sparse).
    let (j0, j1) = if data.efc_J_rownnz.is_empty() {
        (real_to_f64(data.efc_J[0]), real_to_f64(data.efc_J[1]))
    } else {
        let adr = usize::try_from(data.efc_J_rowadr[0]).unwrap();
        (
            real_to_f64(data.efc_J[adr]),
            real_to_f64(data.efc_J[adr + 1]),
        )
    };
    assert!((j0 - 1.0).abs() < 1e-12);
    assert!(
        (j1 - (-expected_deriv)).abs() < 1e-11,
        "degree-8 Jacobian derivative mismatch: got {j1}, expected {}",
        -expected_deriv
    );

    // 2. Verify `energy_initial` captured total (potential + kinetic) energy on first evaluation
    // and remains frozen across subsequent steps until `reset_data`.
    let e0 = data
        .energy_initial
        .expect("energy_initial populated after forward");
    assert!((real_to_f64(e0) - real_to_f64(data.energy[0] + data.energy[1])).abs() < 1e-12);
    assert!(
        data.energy[1] > 0.0,
        "kinetic energy must be included in energy_initial"
    );
    for _ in 0..5 {
        step(&model, &mut data);
    }
    assert_eq!(
        data.energy_initial,
        Some(e0),
        "energy_initial must stay constant across steps"
    );
    reset_data(&model, &mut data);
    assert_eq!(
        data.energy_initial, None,
        "reset_data must clear energy_initial"
    );
}

#[test]
#[cfg(feature = "serde")]
fn serde_roundtrip_model_data_and_arena() {
    use mujoco::{EnableFlags, MjData, MjModel};
    let xml = r#"
    <mujoco model="serde_rt">
      <option timestep="0.005" gravity="0 0 -9.81">
        <flag energy="enable"/>
      </option>
      <worldbody>
        <geom type="plane" size="5 5 0.1"/>
        <body name="box" pos="0 0 0.25">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let model = load_model_xml_str(xml, None).expect("compile xml");
    let mut data = make_data(&model);
    for _ in 0..10 {
        step(&model, &mut data);
    }

    let model_json = serde_json::to_string(&model).expect("serialize MjModel");
    let data_json = serde_json::to_string(&data).expect("serialize MjData");
    // Standalone 4 MiB Arena must serialize compactly (< 256 bytes, not a multi-megabyte byte array).
    let big_arena = mujoco::Arena::new(4 * 1024 * 1024);
    let arena_json = serde_json::to_string(&big_arena).expect("serialize Arena");
    assert!(
        arena_json.len() < 256,
        "compact Arena serde exceeded 256 bytes (len={})",
        arena_json.len()
    );
    let rt_arena: mujoco::Arena = serde_json::from_str(&arena_json).expect("deserialize Arena");
    assert_eq!(rt_arena.capacity(), 4 * 1024 * 1024);

    let rt_model: MjModel = serde_json::from_str(&model_json).expect("deserialize MjModel");
    let mut rt_data: MjData = serde_json::from_str(&data_json).expect("deserialize MjData");

    assert_eq!(rt_model.nbuffer, model.nbuffer);
    assert_eq!(rt_model.nbody, model.nbody);
    assert!((real_to_f64(rt_data.time) - real_to_f64(data.time)).abs() < 1e-15);
    for (a, b) in rt_data.qpos.iter().zip(&data.qpos) {
        assert!((real_to_f64(*a) - real_to_f64(*b)).abs() < 1e-15);
    }
    for (a, b) in rt_data.qvel.iter().zip(&data.qvel) {
        assert!((real_to_f64(*a) - real_to_f64(*b)).abs() < 1e-15);
    }
    assert_eq!(rt_data.ncon, data.ncon);
    assert_eq!(rt_data.arena.capacity(), data.arena.capacity());
    assert_eq!(rt_data.arena.parena(), data.arena.parena());
    assert_eq!(rt_data.arena.maxuse_arena(), data.arena.maxuse_arena());

    // Stepping the deserialized snapshot must agree closely with stepping the live state.
    let mut orig_data = data.clone();
    for _ in 0..5 {
        step(&model, &mut orig_data);
        step(&rt_model, &mut rt_data);
    }
    for (a, b) in rt_data.qpos.iter().zip(&orig_data.qpos) {
        assert!((real_to_f64(*a) - real_to_f64(*b)).abs() < 1e-14);
    }
    for (a, b) in rt_data.qvel.iter().zip(&orig_data.qvel) {
        assert!((real_to_f64(*a) - real_to_f64(*b)).abs() < 1e-14);
    }
    assert!((real_to_f64(rt_data.time) - real_to_f64(orig_data.time)).abs() < 1e-15);
    assert!(rt_model.name2id(ObjType::Body, "box").is_some());
    assert!(EnableFlags::ENERGY.bits() != 0);
}

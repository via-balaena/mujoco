//! Live in-process differential tests against the C MuJoCo 4.1.1 oracle (`build/lib/libmujoco`).

use mujoco_conformance::{DIVERGENCES_TSV, parse_divergences_tsv};
use mujoco_sys_oracle::{
    OracleError, OracleModel, c_oracle_is_linked, oracle_version, oracle_version_string,
};
use mujoco_types::{
    MJ_VERSION_HEADER, MJ_VERSION_STRING, ParityMode, Real, StateSpec, compare_real,
    compare_real_slice,
};

const FREE_FALL_AND_HINGE_XML: &str = r#"
<mujoco model="phase0_oracle_smoke">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <body name="ball" pos="0 0 2.5">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size="0.1" mass="1.5"/>
    </body>
    <body name="pendulum" pos="1 0 1">
      <joint name="hinge0" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.04" mass="0.5"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="hinge_motor" joint="hinge0" gear="1"/>
  </actuator>
</mujoco>
"#;

#[test]
fn divergences_registry_parses_and_has_unique_ids() {
    let entries = parse_divergences_tsv(DIVERGENCES_TSV).expect("valid divergences.tsv");
    assert_ne!(entries, [] as [mujoco_conformance::DivergenceEntry; 0]);
}

#[test]
fn c_oracle_version_matches_rust_workspace_headers() {
    assert!(
        c_oracle_is_linked(),
        "in-tree C oracle (`build/lib/libmujoco`) must be built for conformance runs"
    );
    assert_eq!(oracle_version().expect("mj_version"), MJ_VERSION_HEADER);
    assert_eq!(
        oracle_version_string().expect("mj_versionString"),
        MJ_VERSION_STRING
    );
}

#[test]
fn c_oracle_compiles_roundtrips_mjb_and_matches_analytic_free_fall_bitwise() {
    let model = OracleModel::from_xml(FREE_FALL_AND_HINGE_XML).expect("compile smoke XML");
    compare_real(
        "total_mass",
        0,
        2.0 as Real,
        model.total_mass() as Real,
        ParityMode::default(),
    )
    .expect("1.5 kg + 0.5 kg total mass");

    // Round-trip compiled model through in-memory `.mjb` buffer.
    let mjb = model.to_mjb_bytes().expect("serialize MJB");
    assert!(mjb.len() > 128);
    let reloaded = OracleModel::from_mjb_bytes(&mjb).expect("reload MJB");

    // `nq = 7 (free) + 1 (hinge) = 8`, `nv = 6 + 1 = 7`.
    let spec = StateSpec::TIME | StateSpec::QPOS | StateSpec::QVEL;
    assert_eq!(reloaded.state_size(spec), 1 + 8 + 7);

    let mut xml_data = model.make_data().expect("make_data on xml model");
    let mut mjb_data = reloaded.make_data().expect("make_data on mjb model");
    xml_data.forward();
    mjb_data.forward();

    // Step 25 semi-implicit Euler steps (`dt = 0.002`, `g = -9.81`, `mass = 1.5`):
    // 1. XML-compiled model and MJB-reloaded model must match bit-for-bit across all INTEGRATION state slots.
    // 2. Free-body `(t, z, vz)` must match MuJoCo's exact LDL-solved Euler sequence `qacc = (m * g) * (1 / m)`.
    let dt: f64 = 0.002;
    let mass: f64 = 1.5;
    let gz: f64 = -9.81;
    let qacc_z: f64 = (mass * gz) * (1.0 / mass);
    let mut expected_time: f64 = 0.0;
    let mut expected_pos_z: f64 = 2.5;
    let mut expected_vel_z: f64 = 0.0;

    for step_idx in 0..25_usize {
        xml_data.step();
        mjb_data.step();
        expected_time += dt;
        expected_vel_z += dt * qacc_z;
        expected_pos_z += dt * expected_vel_z;

        let xml_full = xml_data.get_state(StateSpec::INTEGRATION);
        let mjb_full = mjb_data.get_state(StateSpec::INTEGRATION);
        let xml_reals: Vec<Real> = xml_full.iter().map(|&v| v as Real).collect();
        let mjb_reals: Vec<Real> = mjb_full.iter().map(|&v| v as Real).collect();
        compare_real_slice(
            "mjb_roundtrip_state",
            &mjb_reals,
            &xml_reals,
            ParityMode::default(),
        )
        .expect("MJB round-trip must preserve full integration state bit-for-bit");

        let state = mjb_data.get_state(spec);
        let oracle_time = state[0];
        let oracle_pos_z = state[1 + 2]; // qpos[2] = free-joint z
        let oracle_vel_z = state[1 + 8 + 2]; // qvel[2] = free-joint vz

        compare_real(
            "time",
            step_idx,
            expected_time as Real,
            oracle_time as Real,
            ParityMode::default(),
        )
        .expect("step time parity");
        compare_real(
            "ball_z",
            step_idx,
            expected_pos_z as Real,
            oracle_pos_z as Real,
            ParityMode::default(),
        )
        .expect("free-fall z parity");
        compare_real(
            "ball_vz",
            step_idx,
            expected_vel_z as Real,
            oracle_vel_z as Real,
            ParityMode::default(),
        )
        .expect("free-fall vz parity");
    }
}

#[test]
fn c_oracle_surfaces_xml_compile_errors_cleanly_without_aborting() {
    let err =
        OracleModel::from_xml("<mujoco><worldbody><geom type='not_a_geom'/></worldbody></mujoco>")
            .expect_err("invalid geom type must fail cleanly");
    assert!(
        matches!(err, OracleError::CompileFailed(ref msg) if !msg.is_empty()),
        "expected non-empty CompileFailed message, got {err:?}"
    );
}

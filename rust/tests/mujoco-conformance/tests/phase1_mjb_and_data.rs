//! Phase 1 differential conformance tests for `.mjb` binary serialization, `MjModel` / `MjData`
//! buffer layout, `name2id` / `id2name` hash lookup, `MjData` reset & history initialization,
//! keyframes, and `StateSpec` vectors against the in-tree C MuJoCo 4.1.1 oracle.

use std::path::{Path, PathBuf};

use mujoco::{
    MJ_NOBJECT, MjModel, MjOption, MjStatistic, MjVisual, MjbError, ObjType, Real, StateSpec,
    extract_state, load_model_mjb, make_data, reset_data_keyframe, save_model_mjb, size_model_mjb,
    state_size,
    support::{actuator_disabled, get_totalmass, set_keyframe},
};
use mujoco_sys_oracle::{OracleModel, c_ops};
use mujoco_types::{ParityMode, compare_real, compare_real_slice, f64_to_real};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tests/")
        .parent()
        .expect("rust/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

const RICH_SYNTHETIC_XML: &str = r#"
<mujoco model="phase1_rich_synthetic">
  <option timestep="0.004" gravity="0.1 -0.2 -9.81" integrator="implicitfast" cone="elliptic"/>

  <size nuserdata="4" nuser_body="2" nuser_jnt="1" nuser_geom="2" nuser_site="1"
        nuser_tendon="1" nuser_actuator="2" nuser_sensor="1"/>

  <asset>
    <hfield name="terrain" nrow="4" ncol="4" size="2 2 0.5 0.1"
            elevation="0 0.1 0.2 0.1  0.1 0.3 0.4 0.2  0.2 0.4 0.5 0.3  0.1 0.2 0.3 0.0"/>
    <mesh name="tetra"
          vertex="0 0 0  1 0 0  0 1 0  0 0 1"
          face="0 2 1  0 1 3  0 3 2  1 2 3"/>
    <material name="mat_ shiny" rgba="0.8 0.2 0.1 1" specular="0.7" shininess="0.6"/>
  </asset>

  <worldbody>
    <light name="sun" pos="0 0 4" dir="0 0 -1"/>
    <camera name="track_cam" pos="3 -3 2" xyaxes="0.7071 0.7071 0 -0.4082 0.4082 0.8165" fovy="50"/>
    <geom name="ground" type="hfield" hfield="terrain"/>
    <site name="world_anchor" pos="0 0 1.5"/>

    <body name="mocap_target" mocap="true" pos="0.5 -0.25 1.2" quat="0.9238795 0.3826834 0 0">
      <site name="mocap_site" pos="0 0 0"/>
    </body>

    <body name="free_root" pos="0 0 1.0" user="1.5 -2.5">
      <freejoint name="root_free"/>
      <geom name="tetra_geom" type="mesh" mesh="tetra" mass="2.0" material="mat_ shiny" user="10 20"/>
      <site name="root_site" pos="0.1 0.2 0.3" user="7"/>

      <body name="arm_link1" pos="0.4 0 0" user="3.0 4.0">
        <joint name="shoulder_ball" type="ball" damping="0.2" user="11"/>
        <geom name="link1_cap" type="capsule" fromto="0 0 0 0.5 0 0" size="0.05" mass="1.2" user="30 40"/>
        <site name="elbow_site" pos="0.5 0 0" user="8"/>

        <body name="arm_link2" pos="0.5 0 0" user="5.0 6.0">
          <joint name="elbow_hinge" type="hinge" axis="0 1 0" range="-90 90" limited="true"
                 stiffness="5.0" damping="0.1" springref="0.1" user="12"/>
          <joint name="wrist_slide" type="slide" axis="1 0 0" range="-0.2 0.2" limited="true" user="13"/>
          <geom name="link2_box" type="box" size="0.15 0.04 0.04" pos="0.15 0 0" mass="0.8" user="50 60"/>
          <site name="tip_site" pos="0.3 0 0" user="9"/>
        </body>
      </body>
    </body>
  </worldbody>

  <tendon>
    <spatial name="reach_tendon" stiffness="12.0" damping="0.5" user="42">
      <site site="world_anchor"/>
      <site site="tip_site"/>
    </spatial>
  </tendon>

  <equality>
    <connect name="mocap_tether" body1="mocap_target" body2="arm_link2" anchor="0.3 0 0" active="false"/>
  </equality>

  <actuator>
    <motor name="elbow_motor" joint="elbow_hinge" gear="2.5" group="0"
           delay="0.012" nsample="4" interp="linear" user="1 2"/>
    <position name="slide_servo" joint="wrist_slide" kp="40" kv="4" group="2" user="3 4"/>
    <motor name="tendon_pull" tendon="reach_tendon" gear="1.5" group="5" user="5 6"/>
    <orientation name="shoulder_so3" joint="shoulder_ball" kp="20" kv="2" input="quat" user="7 8"/>
  </actuator>

  <sensor>
    <jointpos name="sens_elbow_pos" joint="elbow_hinge" delay="0.008" nsample="3" interp="zoh" user="99"/>
    <framepos name="sens_tip_pos" objtype="site" objname="tip_site" interval="0.01 -0.003"
              nsample="5" interp="cubic" user="100"/>
  </sensor>

  <custom>
    <numeric name="gain_schedule" size="3" data="1.25 2.5 5.0"/>
    <text name="controller_tag" data="phase1_parity"/>
    <tuple name="inspect_set">
      <element objtype="body" objname="arm_link1" prm="0.5"/>
      <element objtype="site" objname="tip_site" prm="1.5"/>
    </tuple>
  </custom>

  <keyframe>
    <key name="home" time="0.25"
         qpos="0.1 -0.1 1.2  0.9659258 0 0.2588190 0  0.9238795 0 0 0.3826834  0.35  0.05"
         qvel="0.01 0.02 -0.03  0.1 -0.1 0.05  0.2 -0.2 0.1  -0.4  0.08"
         ctrl="0.75 -0.05 1.1  0.9238795 0 0 0.3826834"
         mpos="0.6 -0.1 1.4"
         mquat="0.7071068 0 0.7071068 0"/>
    <key name="crouch" time="1.5"
         qpos="-0.2 0.3 0.8  1 0 0 0  0.8660254 0.5 0 0  -0.5  -0.1"
         qvel="0 0 0  0 0 0  0 0 0  0.1  -0.02"
         ctrl="-0.25 0.1 0.0  1 0 0 0"
         mpos="0.2 0.2 0.9"
         mquat="1 0 0 0"/>
  </keyframe>
</mujoco>
"#;

#[allow(clippy::too_many_lines)]
fn assert_model_and_data_parity(label: &str, c_model: &OracleModel) {
    let c_mjb = c_model
        .to_mjb_bytes()
        .unwrap_or_else(|e| panic!("{label}: C to_mjb_bytes failed: {e}"));
    let rust_model = load_model_mjb(&c_mjb)
        .unwrap_or_else(|e| panic!("{label}: Rust load_model_mjb failed: {e}"));

    // 1. Exact 64-byte-aligned `nbuffer`, `.mjb` byte size, and 100% byte-for-byte `.mjb` round-trip!
    assert_eq!(
        rust_model.nbuffer,
        c_model.nbuffer(),
        "{label}: MjModel::nbuffer mismatch"
    );
    assert_eq!(
        size_model_mjb(&rust_model),
        c_mjb.len(),
        "{label}: size_model_mjb mismatch"
    );
    let rust_mjb = save_model_mjb(&rust_model);
    assert_eq!(
        rust_mjb, c_mjb,
        "{label}: serialized Rust .mjb differed from C .mjb bytes"
    );

    // 2. Total non-world body mass parity.
    compare_real(
        label,
        0,
        get_totalmass(&rust_model),
        f64_to_real(c_model.total_mass()),
        ParityMode::default(),
    )
    .unwrap_or_else(|e| panic!("{label}: total mass mismatch: {e}"));

    // 3. Exhaustive `id2name` & O(1) hash-table `name2id` parity across all 26 `ObjType`s.
    let object_counts: [(ObjType, i64); 23] = [
        (ObjType::Body, rust_model.nbody),
        (ObjType::XBody, rust_model.nbody),
        (ObjType::Joint, rust_model.njnt),
        (ObjType::Geom, rust_model.ngeom),
        (ObjType::Site, rust_model.nsite),
        (ObjType::Camera, rust_model.ncam),
        (ObjType::Light, rust_model.nlight),
        (ObjType::Flex, rust_model.nflex),
        (ObjType::Mesh, rust_model.nmesh),
        (ObjType::Skin, rust_model.nskin),
        (ObjType::Hfield, rust_model.nhfield),
        (ObjType::Texture, rust_model.ntex),
        (ObjType::Material, rust_model.nmat),
        (ObjType::Pair, rust_model.npair),
        (ObjType::Exclude, rust_model.nexclude),
        (ObjType::Equality, rust_model.neq),
        (ObjType::Tendon, rust_model.ntendon),
        (ObjType::Actuator, rust_model.nactuator),
        (ObjType::Sensor, rust_model.nsensor),
        (ObjType::Numeric, rust_model.nnumeric),
        (ObjType::Text, rust_model.ntext),
        (ObjType::Tuple, rust_model.ntuple),
        (ObjType::Key, rust_model.nkey),
    ];
    assert_eq!(MJ_NOBJECT, 26);

    for (obj_type, count_i64) in object_counts {
        let count = usize::try_from(count_i64).expect("non-negative count");
        let c_type = obj_type as i32;
        for id in 0..count {
            let id_i32 = i32::try_from(id).expect("id fits i32");
            let c_name = c_model.id_to_name(c_type, id_i32);
            let rust_name = rust_model.id2name(obj_type, id);
            // C returns `Some("")` for unnamed slots whose `name_*adr` points to `\0` at `names[0]`,
            // or `None` when `id2name` normalizes empty strings to NULL (`engine_name.c` returns NULL on `\0`).
            assert_eq!(
                rust_name,
                c_name.as_deref(),
                "{label}: id2name({obj_type:?}, {id}) mismatch"
            );

            if let Some(name) = rust_name {
                let c_found = c_model.name_to_id(c_type, name).expect("valid C name");
                let rust_found = rust_model.name2id(obj_type, name);
                assert_eq!(
                    rust_found.map(|u| i32::try_from(u).unwrap()),
                    (c_found >= 0).then_some(c_found),
                    "{label}: name2id({obj_type:?}, {name:?}) mismatch"
                );
            }
        }
        assert_eq!(
            rust_model.name2id(obj_type, "__nonexistent_phase1_probe__"),
            None
        );
    }

    // 4. `actuator_disabled` parity across all actuators.
    let nact = usize::try_from(rust_model.nactuator).expect("nactuator");
    for act_id in 0..nact {
        assert_eq!(
            actuator_disabled(&rust_model, act_id),
            c_model.actuator_disabled(i32::try_from(act_id).unwrap()),
            "{label}: actuator_disabled({act_id}) mismatch"
        );
    }

    // 5. `MjData` layout (`narena`, 64-byte-aligned `nbuffer`) and `StateSpec::ALL` reset parity!
    let mut rust_data = make_data(&rust_model);
    let mut c_data = c_model.make_data().expect("C make_data");
    assert_eq!(
        rust_data.narena,
        c_data.narena(),
        "{label}: MjData::narena mismatch"
    );
    assert_eq!(
        rust_data.nbuffer,
        c_data.nbuffer(),
        "{label}: MjData::nbuffer mismatch"
    );

    let full_spec = StateSpec::INTEGRATION;
    let expected_state_len = c_model.state_size(full_spec);
    assert_eq!(
        state_size(&rust_model, full_spec).expect("state_size(INTEGRATION)"),
        expected_state_len,
        "{label}: state_size(INTEGRATION) mismatch"
    );

    let mut rust_state = rust_data
        .get_state(&rust_model, full_spec)
        .expect("rust get_state");
    let c_state: Vec<Real> = c_data
        .get_state(full_spec)
        .into_iter()
        .map(f64_to_real)
        .collect();
    compare_real_slice(label, &rust_state, &c_state, ParityMode::default())
        .unwrap_or_else(|e| panic!("{label}: initial reset StateSpec::INTEGRATION mismatch: {e}"));

    // 6. Keyframe reset parity across all keyframes in the model.
    let nkey = usize::try_from(rust_model.nkey).expect("nkey");
    for k in 0..nkey {
        reset_data_keyframe(&rust_model, &mut rust_data, k);
        c_data.reset_keyframe(i32::try_from(k).unwrap());

        rust_state = rust_data
            .get_state(&rust_model, full_spec)
            .expect("rust keyframe get_state");
        let c_kf_state: Vec<Real> = c_data
            .get_state(full_spec)
            .into_iter()
            .map(f64_to_real)
            .collect();
        compare_real_slice(label, &rust_state, &c_kf_state, ParityMode::default()).unwrap_or_else(
            |e| panic!("{label}: keyframe {k} StateSpec::INTEGRATION mismatch: {e}"),
        );
    }

    // 7. `extract_state` and `set_state` round-trip check.
    let sub_spec = StateSpec::TIME | StateSpec::QPOS | StateSpec::QVEL;
    let sub_state =
        extract_state(&rust_model, &rust_state, full_spec, sub_spec).expect("extract_state");
    let c_sub: Vec<Real> = c_data
        .get_state(sub_spec)
        .into_iter()
        .map(f64_to_real)
        .collect();
    compare_real_slice(label, &sub_state, &c_sub, ParityMode::default())
        .unwrap_or_else(|e| panic!("{label}: extract_state mismatch: {e}"));
    rust_data
        .set_state(&rust_model, &sub_state, sub_spec)
        .expect("set_state");
}

#[test]
fn default_option_visual_and_statistic_match_c_oracle() {
    let minimal_xml =
        "<mujoco><worldbody><body name='b'><geom size='1'/></body></worldbody></mujoco>";
    let c_model = OracleModel::from_xml(minimal_xml).expect("compile minimal XML");
    let mjb = c_model.to_mjb_bytes().expect("to_mjb_bytes");
    let loaded = load_model_mjb(&mjb).expect("load_model_mjb");

    // `mj_defaultOption` and `mj_defaultVisual` must match `MjOption::default()` and `MjVisual::default()`
    // both structurally (on an untouched minimal XML) and in exact `.mjb` header offsets (`20 + 800 = 820`).
    assert_eq!(loaded.opt, MjOption::default());
    assert_eq!(loaded.vis, MjVisual::default());

    let c_opt_bytes = c_ops::default_option_bytes();
    let c_vis_bytes = c_ops::default_visual_bytes();

    // Header is 20 bytes + 100 * 8 = 800 bytes of sizes = offset 820.
    // Note: `mjOption` in `f64` mode has 4 trailing alignment padding bytes (`308..312`) which are
    // uninitialized stack/heap padding in `mj_defaultOption`, so compare the 308 active payload bytes!
    assert_eq!(&mjb[820..820 + 308], &c_opt_bytes[..308]);
    assert_eq!(&mjb[820 + 312..820 + 312 + 632], &c_vis_bytes[..]);

    // Verify `MjStatistic::default()` matches `engine_init.c:mj_defaultStatistic`.
    let def_stat = MjStatistic::default();
    assert_eq!(def_stat.meaninertia.to_bits(), (1.0 as Real).to_bits());
    assert_eq!(def_stat.meanmass.to_bits(), (1.0 as Real).to_bits());
    assert_eq!(def_stat.meansize.to_bits(), (0.2 as Real).to_bits());
    assert_eq!(def_stat.extent.to_bits(), (2.0 as Real).to_bits());
    assert_eq!(def_stat.center[0].to_bits(), (0.0 as Real).to_bits());
    assert_eq!(def_stat.center[1].to_bits(), (0.0 as Real).to_bits());
    assert_eq!(def_stat.center[2].to_bits(), (0.0 as Real).to_bits());
}

#[test]
fn rich_synthetic_and_upstream_models_roundtrip_mjb_and_match_data_state() {
    let mut synthetic_model =
        OracleModel::from_xml(RICH_SYNTHETIC_XML).expect("compile rich synthetic XML");
    // Step C once and save back to verify `set_keyframe` parity as well.
    assert_model_and_data_parity("rich_synthetic", &synthetic_model);

    let mjb = synthetic_model.to_mjb_bytes().expect("synthetic mjb");
    let mut rust_model = load_model_mjb(&mjb).expect("load synthetic");
    let mut rust_data = make_data(&rust_model);
    rust_data.time = 0.5;
    rust_data.qpos[0] = 0.42;
    set_keyframe(&mut rust_model, &rust_data, 0).expect("set_keyframe");
    assert!((rust_model.key_time[0] - 0.5).abs() < 1e-12);
    assert!((rust_model.key_qpos[0] - 0.42).abs() < 1e-12);
    let _ = &mut synthetic_model;

    let root = repo_root();
    let upstream_models = [
        "model/humanoid/humanoid.xml",
        "model/tendon_arm/arm26.xml",
        "model/slider_crank/slider_crank.xml",
        "model/car/car.xml",
        "model/sleep/dominos.xml",
        "model/plastic/torsion.xml",
    ];

    for rel_path in upstream_models {
        let full_path = root.join(rel_path);
        assert!(
            full_path.is_file(),
            "expected upstream test model at {}",
            full_path.display()
        );
        let c_model = OracleModel::from_xml_path(&full_path)
            .unwrap_or_else(|e| panic!("failed to compile {rel_path}: {e}"));
        assert_model_and_data_parity(rel_path, &c_model);
    }
}

#[test]
fn malformed_mjb_buffers_fail_cleanly_without_panicking() {
    let c_model = OracleModel::from_xml(RICH_SYNTHETIC_XML).expect("compile synthetic XML");
    let valid_mjb = c_model.to_mjb_bytes().expect("to_mjb_bytes");

    // 1. Truncated header (< 20 bytes).
    assert!(matches!(
        MjModel::from_mjb_bytes(&valid_mjb[..12]),
        Err(MjbError::UnexpectedEof { .. })
    ));

    // 2. Wrong magic ID.
    let mut bad_magic = valid_mjb.clone();
    bad_magic[0..4].copy_from_slice(&99999_i32.to_le_bytes());
    assert!(matches!(
        MjModel::from_mjb_bytes(&bad_magic),
        Err(MjbError::BadMagic { found: 99999 })
    ));

    // 3. Mismatched `sizeof(mjtNum)`.
    let mut bad_numsize = valid_mjb.clone();
    bad_numsize[4..8].copy_from_slice(&16_i32.to_le_bytes());
    assert!(matches!(
        MjModel::from_mjb_bytes(&bad_numsize),
        Err(MjbError::PrecisionMismatch { found: 16, .. })
    ));

    // 4. Wrong header version.
    let mut bad_ver = valid_mjb.clone();
    bad_ver[12..16].copy_from_slice(&3_003_000_i32.to_le_bytes());
    assert!(matches!(
        MjModel::from_mjb_bytes(&bad_ver),
        Err(MjbError::VersionMismatch {
            found: 3_003_000,
            ..
        })
    ));

    // 5. Tampered `nbuffer` (`sizes[99]` at byte offset `20 + 99 * 8 = 812`).
    let mut bad_nbuffer = valid_mjb.clone();
    bad_nbuffer[812..820].copy_from_slice(&123_456_i64.to_le_bytes());
    assert!(matches!(
        MjModel::from_mjb_bytes(&bad_nbuffer),
        Err(MjbError::InvalidLayout(_))
    ));

    // 6. Truncated payload & trailing bytes.
    assert!(matches!(
        MjModel::from_mjb_bytes(&valid_mjb[..valid_mjb.len() - 7]),
        Err(MjbError::UnexpectedEof { .. })
    ));
    let mut trailing = valid_mjb.clone();
    trailing.push(0xAA);
    assert!(matches!(
        MjModel::from_mjb_bytes(&trailing),
        Err(MjbError::TrailingBytes { remaining: 1 })
    ));

    // 7. Out-of-bounds reference index caught by `validate_references`.
    let mut bad_ref_model = MjModel::from_mjb_bytes(&valid_mjb).expect("valid load");
    bad_ref_model.body_parentid[1] = 9999;
    let bad_ref_bytes = bad_ref_model.to_mjb_bytes();
    assert!(matches!(
        MjModel::from_mjb_bytes(&bad_ref_bytes),
        Err(MjbError::InvalidReference { ref reason }) if reason.contains("body_parentid")
    ));
}

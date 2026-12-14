#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::field_reassign_with_default,
    clippy::float_cmp,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_lines
)]

//! Phase 6B differential conformance suite comparing pure-Rust `MjSpec -> MjModel` compilation
//! (`mujoco::compile::compile_spec`, default classes, `<replicate>`, `attach_spec`, `fusestatic`,
//! `discardvisual`, and safety guards) directly against the in-tree C MuJoCo 4.1.1 compiler
//! (`mj_compile` via `OracleModel`).

use mujoco::compile::asset::{BuiltinType, MarkType};
use mujoco::compile::compile::history_buffer_size;
use mujoco::compile::defaults::{ReplicateOptions, attach_spec, replicate_into_body};
use mujoco::compile::mesh::{MeshBuiltin, MeshInertia};
use mujoco::compile::spec::{
    ActuatorSpec, BodySpec, CameraSpec, Conflict, DcMotorParams, EqualitySpec, ExcludeSpec,
    FrameSpec, GeomInertia, GeomSpec, HFieldSpec, JointSpec, KeySpec, LightSpec, MaterialSpec,
    MeshSpec, MuscleParams, NumericSpec, Orientation, PairSpec, SensorSpec, SiteSpec, SkinSpec,
    TendonSpec, TextSpec, TextureSpec, TupleSpec,
};
use mujoco::{
    EqualityType, GeomType, JointType, LightType, MjModel, MjSpec, ObjType, Real, SensorType,
    TextureType, TrnType, compile_spec, load_model_mjb, reset_data, reset_data_keyframe, step,
    try_make_data,
};
use mujoco_sys_oracle::OracleModel;
use mujoco_types::{f64_to_real, real_to_f64};

fn compile_c_xml(xml: &str) -> MjModel {
    let c_model = OracleModel::from_xml(xml).expect("C oracle compiles XML");
    let mjb = c_model.to_mjb_bytes().expect("C oracle serializes .mjb");
    load_model_mjb(&mjb).expect("Rust loads .mjb")
}

fn assert_real_close(label: &str, got: Real, expected: Real, tol: f64) {
    let da = real_to_f64(got);
    let db = real_to_f64(expected);
    assert!(
        da.is_finite() && db.is_finite() && (da - db).abs() <= tol,
        "{label}: rust={da:.15e} vs c={db:.15e} (diff={:.3e}, tol={tol:.3e})",
        (da - db).abs()
    );
}

fn assert_real_slice_close(label: &str, got: &[Real], expected: &[Real], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        let da = real_to_f64(a);
        let db = real_to_f64(b);
        assert!(
            da.is_finite() && db.is_finite() && (da - db).abs() <= tol,
            "{label}[{i}]: rust={da:.15e} vs c={db:.15e} (diff={:.3e}, tol={tol:.3e})",
            (da - db).abs()
        );
    }
}

fn assert_f32_slice_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
            "{label}[{i}]: rust={a} vs c={b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

fn assert_quat_slice_close(label: &str, got: &[Real], expected: &[Real], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    assert_eq!(got.len() % 4, 0);
    for q in 0..(got.len() / 4) {
        let a = [
            real_to_f64(got[4 * q]),
            real_to_f64(got[4 * q + 1]),
            real_to_f64(got[4 * q + 2]),
            real_to_f64(got[4 * q + 3]),
        ];
        let b = [
            real_to_f64(expected[4 * q]),
            real_to_f64(expected[4 * q + 1]),
            real_to_f64(expected[4 * q + 2]),
            real_to_f64(expected[4 * q + 3]),
        ];
        let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        for k in 0..4 {
            assert!(
                a[k].is_finite() && b[k].is_finite() && (a[k] - sign * b[k]).abs() <= tol,
                "{label}[{q}][{k}]: rust={a:?} vs c={b:?}"
            );
        }
    }
}

/// Compare core structural, kinematic, inertial, sparsity, and geometry arrays between a
/// pure-Rust compiled `MjModel` and a C-compiled `MjModel`.
fn assert_core_model_parity(label: &str, r: &MjModel, c: &MjModel, tol: f64) {
    assert_eq!(r.nbody, c.nbody, "{label}: nbody");
    assert_eq!(r.njnt, c.njnt, "{label}: njnt");
    assert_eq!(r.nq, c.nq, "{label}: nq");
    assert_eq!(r.nv, c.nv, "{label}: nv");
    assert_eq!(r.ngeom, c.ngeom, "{label}: ngeom");
    assert_eq!(r.nsite, c.nsite, "{label}: nsite");
    assert_eq!(r.ncam, c.ncam, "{label}: ncam");
    assert_eq!(r.nlight, c.nlight, "{label}: nlight");
    assert_eq!(r.nmocap, c.nmocap, "{label}: nmocap");
    assert_eq!(r.ntree, c.ntree, "{label}: ntree");
    assert_eq!(r.nM, c.nM, "{label}: nM");
    assert_eq!(r.nD, c.nD, "{label}: nD");
    assert_eq!(r.nB, c.nB, "{label}: nB");
    assert_eq!(r.nC, c.nC, "{label}: nC");
    assert_eq!(r.nbvhstatic, c.nbvhstatic, "{label}: nbvhstatic");

    // Body topology & kinematics/inertia.
    assert_eq!(r.body_parentid, c.body_parentid, "{label}: body_parentid");
    assert_eq!(r.body_rootid, c.body_rootid, "{label}: body_rootid");
    assert_eq!(r.body_weldid, c.body_weldid, "{label}: body_weldid");
    assert_eq!(r.body_mocapid, c.body_mocapid, "{label}: body_mocapid");
    assert_eq!(r.body_jntnum, c.body_jntnum, "{label}: body_jntnum");
    assert_eq!(r.body_jntadr, c.body_jntadr, "{label}: body_jntadr");
    assert_eq!(r.body_dofnum, c.body_dofnum, "{label}: body_dofnum");
    assert_eq!(r.body_dofadr, c.body_dofadr, "{label}: body_dofadr");
    assert_eq!(r.body_treeid, c.body_treeid, "{label}: body_treeid");
    assert_eq!(r.body_geomnum, c.body_geomnum, "{label}: body_geomnum");
    assert_eq!(r.body_geomadr, c.body_geomadr, "{label}: body_geomadr");
    assert_eq!(r.body_simple, c.body_simple, "{label}: body_simple");
    assert_eq!(
        r.body_sameframe, c.body_sameframe,
        "{label}: body_sameframe"
    );
    assert_real_slice_close(&format!("{label}.body_pos"), &r.body_pos, &c.body_pos, tol);
    assert_quat_slice_close(
        &format!("{label}.body_quat"),
        &r.body_quat,
        &c.body_quat,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.body_ipos"),
        &r.body_ipos,
        &c.body_ipos,
        tol,
    );
    assert_quat_slice_close(
        &format!("{label}.body_iquat"),
        &r.body_iquat,
        &c.body_iquat,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.body_mass"),
        &r.body_mass,
        &c.body_mass,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.body_subtreemass"),
        &r.body_subtreemass,
        &c.body_subtreemass,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.body_inertia"),
        &r.body_inertia,
        &c.body_inertia,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.body_invweight0"),
        &r.body_invweight0,
        &c.body_invweight0,
        tol,
    );

    // Joints & DOFs.
    assert_eq!(r.jnt_type, c.jnt_type, "{label}: jnt_type");
    assert_eq!(r.jnt_qposadr, c.jnt_qposadr, "{label}: jnt_qposadr");
    assert_eq!(r.jnt_dofadr, c.jnt_dofadr, "{label}: jnt_dofadr");
    assert_eq!(r.jnt_bodyid, c.jnt_bodyid, "{label}: jnt_bodyid");
    assert_eq!(r.jnt_limited, c.jnt_limited, "{label}: jnt_limited");
    assert_eq!(
        r.jnt_actfrclimited, c.jnt_actfrclimited,
        "{label}: jnt_actfrclimited"
    );
    assert_real_slice_close(&format!("{label}.jnt_pos"), &r.jnt_pos, &c.jnt_pos, tol);
    assert_real_slice_close(&format!("{label}.jnt_axis"), &r.jnt_axis, &c.jnt_axis, tol);
    assert_real_slice_close(
        &format!("{label}.jnt_range"),
        &r.jnt_range,
        &c.jnt_range,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.jnt_stiffness"),
        &r.jnt_stiffness,
        &c.jnt_stiffness,
        tol,
    );
    assert_real_slice_close(&format!("{label}.qpos0"), &r.qpos0, &c.qpos0, tol);
    assert_real_slice_close(
        &format!("{label}.qpos_spring"),
        &r.qpos_spring,
        &c.qpos_spring,
        tol,
    );

    assert_eq!(r.dof_bodyid, c.dof_bodyid, "{label}: dof_bodyid");
    assert_eq!(r.dof_jntid, c.dof_jntid, "{label}: dof_jntid");
    assert_eq!(r.dof_parentid, c.dof_parentid, "{label}: dof_parentid");
    assert_eq!(r.dof_treeid, c.dof_treeid, "{label}: dof_treeid");
    assert_eq!(r.dof_Madr, c.dof_Madr, "{label}: dof_Madr");
    assert_eq!(r.dof_simplenum, c.dof_simplenum, "{label}: dof_simplenum");
    assert_real_slice_close(
        &format!("{label}.dof_armature"),
        &r.dof_armature,
        &c.dof_armature,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.dof_damping"),
        &r.dof_damping,
        &c.dof_damping,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.dof_frictionloss"),
        &r.dof_frictionloss,
        &c.dof_frictionloss,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.dof_invweight0"),
        &r.dof_invweight0,
        &c.dof_invweight0,
        tol,
    );

    // CSR sparsity structures.
    assert_eq!(r.M_rownnz, c.M_rownnz, "{label}: M_rownnz");
    assert_eq!(r.M_rowadr, c.M_rowadr, "{label}: M_rowadr");
    assert_eq!(r.M_colind, c.M_colind, "{label}: M_colind");
    assert_eq!(r.D_rownnz, c.D_rownnz, "{label}: D_rownnz");
    assert_eq!(r.D_rowadr, c.D_rowadr, "{label}: D_rowadr");
    assert_eq!(r.D_colind, c.D_colind, "{label}: D_colind");
    assert_eq!(r.B_rownnz, c.B_rownnz, "{label}: B_rownnz");
    assert_eq!(r.B_rowadr, c.B_rowadr, "{label}: B_rowadr");
    assert_eq!(r.B_colind, c.B_colind, "{label}: B_colind");
    assert_eq!(r.mapM2D, c.mapM2D, "{label}: mapM2D");
    assert_eq!(r.mapD2M, c.mapD2M, "{label}: mapD2M");
    assert_eq!(r.mapM2M, c.mapM2M, "{label}: mapM2M");

    // Geoms & Sites.
    assert_eq!(r.geom_type, c.geom_type, "{label}: geom_type");
    assert_eq!(r.geom_bodyid, c.geom_bodyid, "{label}: geom_bodyid");
    assert_eq!(r.geom_contype, c.geom_contype, "{label}: geom_contype");
    assert_eq!(
        r.geom_conaffinity, c.geom_conaffinity,
        "{label}: geom_conaffinity"
    );
    assert_eq!(r.geom_condim, c.geom_condim, "{label}: geom_condim");
    assert_eq!(
        r.geom_sameframe, c.geom_sameframe,
        "{label}: geom_sameframe"
    );
    assert_real_slice_close(&format!("{label}.geom_pos"), &r.geom_pos, &c.geom_pos, tol);
    assert_quat_slice_close(
        &format!("{label}.geom_quat"),
        &r.geom_quat,
        &c.geom_quat,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.geom_size"),
        &r.geom_size,
        &c.geom_size,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.geom_aabb"),
        &r.geom_aabb,
        &c.geom_aabb,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.geom_rbound"),
        &r.geom_rbound,
        &c.geom_rbound,
        tol,
    );

    assert_eq!(r.site_type, c.site_type, "{label}: site_type");
    assert_eq!(r.site_bodyid, c.site_bodyid, "{label}: site_bodyid");
    assert_real_slice_close(&format!("{label}.site_pos"), &r.site_pos, &c.site_pos, tol);
    assert_quat_slice_close(
        &format!("{label}.site_quat"),
        &r.site_quat,
        &c.site_quat,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.site_size"),
        &r.site_size,
        &c.site_size,
        tol,
    );

    // Statistics.
    assert_real_close(
        &format!("{label}.stat.meaninertia"),
        r.stat.meaninertia,
        c.stat.meaninertia,
        tol,
    );
    assert_real_close(
        &format!("{label}.stat.meanmass"),
        r.stat.meanmass,
        c.stat.meanmass,
        tol,
    );
    assert_real_close(
        &format!("{label}.stat.meansize"),
        r.stat.meansize,
        c.stat.meansize,
        tol,
    );
    assert_real_close(
        &format!("{label}.stat.extent"),
        r.stat.extent,
        c.stat.extent,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.stat.center"),
        &r.stat.center,
        &c.stat.center,
        tol,
    );
}

fn assert_step_trajectory_parity(
    label: &str,
    r: &MjModel,
    c: &MjModel,
    nsteps: usize,
    ctrl: &[Real],
    key: Option<usize>,
    tol: f64,
) {
    let mut rd = try_make_data(r).expect("rust MjData");
    let mut cd = try_make_data(c).expect("c MjData");
    if let Some(k) = key {
        reset_data_keyframe(r, &mut rd, k);
        reset_data_keyframe(c, &mut cd, k);
    } else {
        reset_data(r, &mut rd);
        reset_data(c, &mut cd);
    }
    for s in 0..nsteps {
        if !ctrl.is_empty() {
            rd.ctrl.copy_from_slice(ctrl);
            cd.ctrl.copy_from_slice(ctrl);
        }
        step(r, &mut rd);
        step(c, &mut cd);
        assert_real_slice_close(&format!("{label}.step{s}.qpos"), &rd.qpos, &cd.qpos, tol);
        assert_real_slice_close(&format!("{label}.step{s}.qvel"), &rd.qvel, &cd.qvel, tol);
        assert_real_slice_close(&format!("{label}.step{s}.xpos"), &rd.xpos, &cd.xpos, tol);
        if r.na > 0 {
            assert_real_slice_close(&format!("{label}.step{s}.act"), &rd.act, &cd.act, tol);
        }
        if r.nsensordata > 0 {
            assert_real_slice_close(
                &format!("{label}.step{s}.sensordata"),
                &rd.sensordata,
                &cd.sensordata,
                tol,
            );
        }
    }
}

#[test]
fn kinematic_tree_shapes_orientations_and_inertia_parity() {
    let xml = r#"
<mujoco model="tree_parity">
  <compiler angle="degree" alignfree="true" boundmass="0.01" boundinertia="1e-4" balanceinertia="true"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <light name="sun" directional="true" pos="0 0 5" dir="0.2 -0.3 -1" diffuse="0.8 0.8 0.8"/>
    <camera name="overview" pos="2 -2 1.5" xyaxes="1 1 0 -0.3 0.3 1" fovy="50"/>
    <camera name="pinhole" pos="0 -3 1" zaxis="0 -1 0" resolution="640 480" sensorsize="0.036 0.027" focal="0.05 0.05"/>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <site name="origin_site" pos="0 0 0.1" size="0.02"/>

    <body name="mocap_target" mocap="true" pos="0.5 0.2 0.8" euler="10 20 30">
      <geom name="mocap_box" type="box" size="0.05 0.05 0.05" contype="0" conaffinity="0"/>
    </body>

    <body name="free_box" pos="0 0 1.2" axisangle="1 1 0 35">
      <freejoint name="root_free"/>
      <geom name="fb_box" type="box" pos="0.1 -0.05 0.02" size="0.12 0.08 0.06" density="800"/>
      <geom name="fb_shell_sph" type="sphere" pos="-0.15 0.04 0.03" size="0.07" shellinertia="true" density="500"/>
    </body>

    <body name="chain_root" pos="-0.6 0 1.0">
      <joint name="j_slide" type="slide" axis="1 0 0" range="-0.5 0.5" stiffness="10" damping="0.5" armature="0.02" frictionloss="0.1" springref="0.1"/>
      <geom name="g_cyl" type="cylinder" size="0.06 0.15" euler="90 0 0" density="1000"/>
      <frame pos="0.2 0 0" euler="0 30 0">
        <body name="link1" pos="0.1 0 0">
          <joint name="j_hinge" type="hinge" axis="0 1 0" range="-60 60" ref="15" springdamper="0.1 1.0"/>
          <geom name="g_cap" type="capsule" fromto="0 0 0 0.3 0 -0.1" size="0.04" density="1200"/>
          <geom name="g_ellip" type="ellipsoid" pos="0.3 0 -0.1" size="0.08 0.05 0.04" shellinertia="true" density="900"/>
          <site name="link1_tip" pos="0.3 0 -0.1" size="0.015"/>
          <body name="link2" pos="0.3 0 -0.1">
            <inertial pos="0.05 0.02 -0.03" mass="1.5" fullinertia="0.04 0.05 0.06 0.005 -0.003 0.002"/>
            <joint name="j_ball" type="ball" range="0 45" damping="0.05"/>
            <geom name="g_ball" type="sphere" pos="0.05 0.02 -0.03" size="0.06"/>
          </body>
        </body>
      </frame>
    </body>
  </worldbody>
</mujoco>
"#;

    let mut spec = MjSpec::new("tree_parity");
    spec.compiler.degree = true;
    spec.compiler.alignfree = true;
    spec.compiler.boundmass = 0.01;
    spec.compiler.boundinertia = 1e-4;
    spec.compiler.balanceinertia = true;
    spec.option.timestep = f64_to_real(0.005);

    let mut sun = LightSpec::default();
    sun.name = "sun".to_owned();
    sun.kind = LightType::Directional;
    sun.pos = [0.0, 0.0, 5.0];
    sun.dir = [0.2, -0.3, -1.0];
    sun.diffuse = [0.8, 0.8, 0.8];
    spec.world.add_light(sun);

    let mut cam1 = CameraSpec::default();
    cam1.name = "overview".to_owned();
    cam1.pos = [2.0, -2.0, 1.5];
    cam1.alt = Orientation::from_xyaxes([1.0, 1.0, 0.0, -0.3, 0.3, 1.0]);
    cam1.fovy = 50.0;
    spec.world.add_camera(cam1);

    let mut cam2 = CameraSpec::default();
    cam2.name = "pinhole".to_owned();
    cam2.pos = [0.0, -3.0, 1.0];
    cam2.alt = Orientation::from_zaxis([0.0, -1.0, 0.0]);
    cam2.resolution = [640, 480];
    cam2.sensor_size = [0.036, 0.027];
    cam2.focal_length = [0.05, 0.05];
    spec.world.add_camera(cam2);

    let mut floor = GeomSpec::default();
    floor.name = "floor".to_owned();
    floor.kind = GeomType::Plane;
    floor.size = [5.0, 5.0, 0.1];
    spec.world.add_geom(floor);

    let mut osite = SiteSpec::default();
    osite.name = "origin_site".to_owned();
    osite.pos = [0.0, 0.0, 0.1];
    osite.size[0] = 0.02;
    spec.world.add_site(osite);

    let mut mocap = BodySpec::new("mocap_target");
    mocap.mocap = true;
    mocap.pos = [0.5, 0.2, 0.8];
    mocap.alt = Orientation::from_euler([10.0, 20.0, 30.0]);
    let mut mbox = GeomSpec::default();
    mbox.name = "mocap_box".to_owned();
    mbox.kind = GeomType::Box;
    mbox.size = [0.05, 0.05, 0.05];
    mbox.contype = 0;
    mbox.conaffinity = 0;
    mocap.add_geom(mbox);
    spec.world.add_body(mocap);

    let mut free_box = BodySpec::new("free_box");
    free_box.pos = [0.0, 0.0, 1.2];
    free_box.alt = Orientation::from_axisangle([1.0, 1.0, 0.0, 35.0]);
    let mut jfree = JointSpec::default();
    jfree.name = "root_free".to_owned();
    jfree.kind = JointType::Free;
    free_box.add_joint(jfree);
    let mut fb_box = GeomSpec::default();
    fb_box.name = "fb_box".to_owned();
    fb_box.kind = GeomType::Box;
    fb_box.pos = [0.1, -0.05, 0.02];
    fb_box.size = [0.12, 0.08, 0.06];
    fb_box.density = 800.0;
    free_box.add_geom(fb_box);
    let mut fb_sph = GeomSpec::default();
    fb_sph.name = "fb_shell_sph".to_owned();
    fb_sph.kind = GeomType::Sphere;
    fb_sph.pos = [-0.15, 0.04, 0.03];
    fb_sph.size[0] = 0.07;
    fb_sph.typeinertia = GeomInertia::Shell;
    fb_sph.density = 500.0;
    free_box.add_geom(fb_sph);
    spec.world.add_body(free_box);

    let mut chain_root = BodySpec::new("chain_root");
    chain_root.pos = [-0.6, 0.0, 1.0];
    let mut jslide = JointSpec::default();
    jslide.name = "j_slide".to_owned();
    jslide.kind = JointType::Slide;
    jslide.axis = [1.0, 0.0, 0.0];
    jslide.range = [-0.5, 0.5];
    jslide.stiffness[0] = 10.0;
    jslide.damping[0] = 0.5;
    jslide.armature = 0.02;
    jslide.frictionloss = 0.1;
    jslide.springref = 0.1;
    chain_root.add_joint(jslide);
    let mut gcyl = GeomSpec::default();
    gcyl.name = "g_cyl".to_owned();
    gcyl.kind = GeomType::Cylinder;
    gcyl.size = [0.06, 0.15, 0.0];
    gcyl.alt = Orientation::from_euler([90.0, 0.0, 0.0]);
    gcyl.density = 1000.0;
    chain_root.add_geom(gcyl);

    let mut frame = FrameSpec::default();
    frame.pos = [0.2, 0.0, 0.0];
    frame.alt = Orientation::from_euler([0.0, 30.0, 0.0]);
    let fidx = chain_root.add_frame(frame);

    let mut link1 = BodySpec::new("link1");
    link1.frame = Some(fidx);
    link1.pos = [0.1, 0.0, 0.0];
    let mut jhinge = JointSpec::default();
    jhinge.name = "j_hinge".to_owned();
    jhinge.kind = JointType::Hinge;
    jhinge.axis = [0.0, 1.0, 0.0];
    jhinge.range = [-60.0, 60.0];
    jhinge.ref_val = 15.0;
    jhinge.springdamper = [0.1, 1.0];
    link1.add_joint(jhinge);
    let mut gcap = GeomSpec::default();
    gcap.name = "g_cap".to_owned();
    gcap.kind = GeomType::Capsule;
    gcap.fromto = [0.0, 0.0, 0.0, 0.3, 0.0, -0.1];
    gcap.size[0] = 0.04;
    gcap.density = 1200.0;
    link1.add_geom(gcap);
    let mut gellip = GeomSpec::default();
    gellip.name = "g_ellip".to_owned();
    gellip.kind = GeomType::Ellipsoid;
    gellip.pos = [0.3, 0.0, -0.1];
    gellip.size = [0.08, 0.05, 0.04];
    gellip.typeinertia = GeomInertia::Shell;
    gellip.density = 900.0;
    link1.add_geom(gellip);
    let mut tip = SiteSpec::default();
    tip.name = "link1_tip".to_owned();
    tip.pos = [0.3, 0.0, -0.1];
    tip.size[0] = 0.015;
    link1.add_site(tip);

    let mut link2 = BodySpec::new("link2");
    link2.pos = [0.3, 0.0, -0.1];
    link2.explicitinertial = true;
    link2.ipos = [0.05, 0.02, -0.03];
    link2.mass = 1.5;
    link2.fullinertia = [0.04, 0.05, 0.06, 0.005, -0.003, 0.002];
    let mut jball = JointSpec::default();
    jball.name = "j_ball".to_owned();
    jball.kind = JointType::Ball;
    jball.range = [0.0, 45.0];
    jball.damping[0] = 0.05;
    link2.add_joint(jball);
    let mut gball = GeomSpec::default();
    gball.name = "g_ball".to_owned();
    gball.kind = GeomType::Sphere;
    gball.pos = [0.05, 0.02, -0.03];
    gball.size[0] = 0.06;
    link2.add_geom(gball);

    link1.add_body(link2);
    chain_root.add_body(link1);
    spec.world.add_body(chain_root);

    let r = compile_spec(&spec, None).expect("Rust compiles tree_parity");
    let c = compile_c_xml(xml);

    assert_core_model_parity("tree_parity", &r, &c, 1e-10);

    // Camera & light parity.
    assert_real_slice_close("cam_pos", &r.cam_pos, &c.cam_pos, 1e-10);
    assert_quat_slice_close("cam_quat", &r.cam_quat, &c.cam_quat, 1e-10);
    assert_real_slice_close("cam_fovy", &r.cam_fovy, &c.cam_fovy, 1e-6);
    assert_eq!(r.cam_resolution, c.cam_resolution);
    assert_f32_slice_close("cam_intrinsic", &r.cam_intrinsic, &c.cam_intrinsic, 1e-6);
    assert_real_slice_close("light_pos", &r.light_pos, &c.light_pos, 1e-10);
    assert_real_slice_close("light_dir", &r.light_dir, &c.light_dir, 1e-10);
    assert_eq!(r.light_type, c.light_type);

    // Name table parity.
    for (ot, name) in [
        (ObjType::Body, "mocap_target"),
        (ObjType::Body, "free_box"),
        (ObjType::Body, "link2"),
        (ObjType::Joint, "j_hinge"),
        (ObjType::Geom, "g_ellip"),
        (ObjType::Site, "link1_tip"),
        (ObjType::Camera, "pinhole"),
        (ObjType::Light, "sun"),
    ] {
        assert_eq!(
            r.name2id(ot, name),
            c.name2id(ot, name),
            "name2id({ot:?}, {name})"
        );
    }

    // Dynamic trajectory parity across 25 steps.
    assert_step_trajectory_parity("tree_parity", &r, &c, 25, &[], None, 1e-9);
}

#[test]
fn pairs_excludes_equalities_tendons_and_wrapping_parity() {
    let xml = r#"
<mujoco model="objects_parity">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.9 0.01 0.001" priority="2"/>
    <site name="w_s0" pos="-0.3 0 1.0" size="0.015"/>
    <site name="w_side" pos="0 0.2 1.0" size="0.015"/>
    <geom name="wrap_cyl" type="cylinder" pos="0 0 1.0" size="0.08 0.1" contype="0" conaffinity="0"/>
    <geom name="wrap_sph" type="sphere" pos="0.2 0.05 0.9" size="0.05" contype="0" conaffinity="0"/>

    <body name="b1" pos="-0.3 0 0.6">
      <joint name="j1" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.1"/>
      <geom name="g1" type="box" size="0.08 0.08 0.08" friction="0.4 0.005 0.0005"/>
      <site name="s1" pos="0 0 0.08" size="0.015"/>
    </body>

    <body name="b2" pos="0.3 0 0.6">
      <joint name="j2" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.1"/>
      <geom name="g2" type="sphere" size="0.08" friction="0.6 0.008 0.0008"/>
      <site name="s2" pos="0 0 0.08" size="0.015"/>
    </body>

    <body name="b3" pos="0.6 0 0.6">
      <freejoint/>
      <geom name="g3" type="box" size="0.06 0.06 0.06"/>
      <site name="s3" pos="-0.06 0 0" size="0.015"/>
    </body>
  </worldbody>

  <contact>
    <pair name="p_prio" geom1="floor" geom2="g1" condim="4" margin="0.01"/>
    <pair name="p_mix" geom1="g1" geom2="g2" condim="3"/>
    <exclude name="ex1" body1="b1" body2="b2"/>
  </contact>

  <tendon>
    <fixed name="t_fixed" limited="true" range="-1.0 1.0" stiffness="5.0" damping="0.2" springlength="0.0">
      <joint joint="j1" coef="1.0"/>
      <joint joint="j2" coef="-0.5"/>
    </fixed>
    <spatial name="t_spatial" width="0.005" stiffness="15.0" damping="0.3" limited="true" range="0.1 2.0">
      <site site="w_s0"/>
      <geom geom="wrap_cyl" sidesite="w_side"/>
      <site site="s1"/>
      <pulley divisor="2.0"/>
      <site site="s1"/>
      <geom geom="wrap_sph"/>
      <site site="s2"/>
    </spatial>
  </tendon>

  <equality>
    <connect name="eq_conn" site1="s2" site2="s3"/>
    <weld name="eq_weld" body1="b1" body2="b2" active="false"/>
    <joint name="eq_jnt" joint1="j1" joint2="j2" polycoef="0 1 0.1 0 0"/>
    <tendon name="eq_ten" tendon1="t_fixed" polycoef="0.05 0 0 0 0" active="false"/>
  </equality>
</mujoco>
"#;

    let mut spec = MjSpec::new("objects_parity");
    spec.compiler.degree = false;
    spec.option.timestep = f64_to_real(0.005);

    let mut floor = GeomSpec::default();
    floor.name = "floor".to_owned();
    floor.kind = GeomType::Plane;
    floor.size = [5.0, 5.0, 0.1];
    floor.friction = [0.9, 0.01, 0.001];
    floor.priority = 2;
    spec.world.add_geom(floor);

    let mut ws0 = SiteSpec::default();
    ws0.name = "w_s0".to_owned();
    ws0.pos = [-0.3, 0.0, 1.0];
    ws0.size[0] = 0.015;
    spec.world.add_site(ws0);

    let mut wside = SiteSpec::default();
    wside.name = "w_side".to_owned();
    wside.pos = [0.0, 0.2, 1.0];
    wside.size[0] = 0.015;
    spec.world.add_site(wside);

    let mut wcyl = GeomSpec::default();
    wcyl.name = "wrap_cyl".to_owned();
    wcyl.kind = GeomType::Cylinder;
    wcyl.pos = [0.0, 0.0, 1.0];
    wcyl.size = [0.08, 0.1, 0.0];
    wcyl.contype = 0;
    wcyl.conaffinity = 0;
    spec.world.add_geom(wcyl);

    let mut wsph = GeomSpec::default();
    wsph.name = "wrap_sph".to_owned();
    wsph.kind = GeomType::Sphere;
    wsph.pos = [0.2, 0.05, 0.9];
    wsph.size[0] = 0.05;
    wsph.contype = 0;
    wsph.conaffinity = 0;
    spec.world.add_geom(wsph);

    let mut b1 = BodySpec::new("b1");
    b1.pos = [-0.3, 0.0, 0.6];
    let mut j1 = JointSpec::default();
    j1.name = "j1".to_owned();
    j1.kind = JointType::Hinge;
    j1.axis = [0.0, 1.0, 0.0];
    j1.range = [-1.5, 1.5];
    j1.damping[0] = 0.1;
    b1.add_joint(j1);
    let mut g1 = GeomSpec::default();
    g1.name = "g1".to_owned();
    g1.kind = GeomType::Box;
    g1.size = [0.08, 0.08, 0.08];
    g1.friction = [0.4, 0.005, 0.0005];
    b1.add_geom(g1);
    let mut s1 = SiteSpec::default();
    s1.name = "s1".to_owned();
    s1.pos = [0.0, 0.0, 0.08];
    s1.size[0] = 0.015;
    b1.add_site(s1);
    spec.world.add_body(b1);

    let mut b2 = BodySpec::new("b2");
    b2.pos = [0.3, 0.0, 0.6];
    let mut j2 = JointSpec::default();
    j2.name = "j2".to_owned();
    j2.kind = JointType::Hinge;
    j2.axis = [0.0, 1.0, 0.0];
    j2.range = [-1.5, 1.5];
    j2.damping[0] = 0.1;
    b2.add_joint(j2);
    let mut g2 = GeomSpec::default();
    g2.name = "g2".to_owned();
    g2.kind = GeomType::Sphere;
    g2.size[0] = 0.08;
    g2.friction = [0.6, 0.008, 0.0008];
    b2.add_geom(g2);
    let mut s2 = SiteSpec::default();
    s2.name = "s2".to_owned();
    s2.pos = [0.0, 0.0, 0.08];
    s2.size[0] = 0.015;
    b2.add_site(s2);
    spec.world.add_body(b2);

    let mut b3 = BodySpec::new("b3");
    b3.pos = [0.6, 0.0, 0.6];
    let mut j3 = JointSpec::default();
    j3.kind = JointType::Free;
    b3.add_joint(j3);
    let mut g3 = GeomSpec::default();
    g3.name = "g3".to_owned();
    g3.kind = GeomType::Box;
    g3.size = [0.06, 0.06, 0.06];
    b3.add_geom(g3);
    let mut s3 = SiteSpec::default();
    s3.name = "s3".to_owned();
    s3.pos = [-0.06, 0.0, 0.0];
    s3.size[0] = 0.015;
    b3.add_site(s3);
    spec.world.add_body(b3);

    let mut p_prio = PairSpec::default();
    p_prio.name = "p_prio".to_owned();
    p_prio.geomname1 = "floor".to_owned();
    p_prio.geomname2 = "g1".to_owned();
    p_prio.condim = 4;
    p_prio.margin = 0.01;
    spec.pairs.push(p_prio);

    let mut p_mix = PairSpec::default();
    p_mix.name = "p_mix".to_owned();
    p_mix.geomname1 = "g1".to_owned();
    p_mix.geomname2 = "g2".to_owned();
    p_mix.condim = 3;
    spec.pairs.push(p_mix);

    spec.excludes.push(ExcludeSpec {
        name: "ex1".to_owned(),
        bodyname1: "b1".to_owned(),
        bodyname2: "b2".to_owned(),
        info: String::new(),
    });

    let mut t_fixed = TendonSpec::default();
    t_fixed.name = "t_fixed".to_owned();
    t_fixed.limited = mujoco::compile::spec::Limited::True;
    t_fixed.range = [-1.0, 1.0];
    t_fixed.stiffness[0] = 5.0;
    t_fixed.damping[0] = 0.2;
    t_fixed.springlength = [0.0, 0.0];
    t_fixed.wrap_joint("j1", 1.0);
    t_fixed.wrap_joint("j2", -0.5);
    spec.tendons.push(t_fixed);

    let mut t_spatial = TendonSpec::default();
    t_spatial.name = "t_spatial".to_owned();
    t_spatial.width = 0.005;
    t_spatial.stiffness[0] = 15.0;
    t_spatial.damping[0] = 0.3;
    t_spatial.limited = mujoco::compile::spec::Limited::True;
    t_spatial.range = [0.1, 2.0];
    t_spatial.wrap_site("w_s0");
    t_spatial.wrap_geom("wrap_cyl", "w_side", None);
    t_spatial.wrap_site("s1");
    t_spatial.wrap_pulley(2.0);
    t_spatial.wrap_site("s1");
    t_spatial.wrap_geom("wrap_sph", "", None);
    t_spatial.wrap_site("s2");
    spec.tendons.push(t_spatial);

    let mut eq_conn = EqualitySpec::default();
    eq_conn.name = "eq_conn".to_owned();
    eq_conn.kind = EqualityType::Connect;
    eq_conn.objtype = ObjType::Site;
    eq_conn.name1 = "s2".to_owned();
    eq_conn.name2 = "s3".to_owned();
    spec.equalities.push(eq_conn);

    let mut eq_weld = EqualitySpec::default();
    eq_weld.name = "eq_weld".to_owned();
    eq_weld.kind = EqualityType::Weld;
    eq_weld.objtype = ObjType::Body;
    eq_weld.name1 = "b1".to_owned();
    eq_weld.name2 = "b2".to_owned();
    eq_weld.data[0..3].copy_from_slice(&[0.0, 0.0, 0.0]);
    eq_weld.active = false;
    spec.equalities.push(eq_weld);

    let mut eq_jnt = EqualitySpec::default();
    eq_jnt.name = "eq_jnt".to_owned();
    eq_jnt.kind = EqualityType::Joint;
    eq_jnt.name1 = "j1".to_owned();
    eq_jnt.name2 = "j2".to_owned();
    eq_jnt.data[0..5].copy_from_slice(&[0.0, 1.0, 0.1, 0.0, 0.0]);
    spec.equalities.push(eq_jnt);

    let mut eq_ten = EqualitySpec::default();
    eq_ten.name = "eq_ten".to_owned();
    eq_ten.kind = EqualityType::Tendon;
    eq_ten.name1 = "t_fixed".to_owned();
    eq_ten.data[0..5].copy_from_slice(&[0.05, 0.0, 0.0, 0.0, 0.0]);
    eq_ten.active = false;
    spec.equalities.push(eq_ten);

    let r = compile_spec(&spec, None).expect("Rust compiles objects_parity");
    let c = compile_c_xml(xml);

    assert_core_model_parity("objects_parity", &r, &c, 1e-10);

    // Pairs & excludes.
    assert_eq!(r.npair, c.npair);
    assert_eq!(r.pair_signature, c.pair_signature);
    assert_eq!(r.pair_geom1, c.pair_geom1);
    assert_eq!(r.pair_geom2, c.pair_geom2);
    assert_eq!(r.pair_dim, c.pair_dim);
    assert_real_slice_close("pair_friction", &r.pair_friction, &c.pair_friction, 1e-12);
    assert_real_slice_close("pair_solref", &r.pair_solref, &c.pair_solref, 1e-12);
    assert_real_slice_close("pair_solimp", &r.pair_solimp, &c.pair_solimp, 1e-12);
    assert_real_slice_close("pair_margin", &r.pair_margin, &c.pair_margin, 1e-12);
    assert_eq!(r.nexclude, c.nexclude);
    assert_eq!(r.exclude_signature, c.exclude_signature);

    // Tendons & wraps.
    assert_eq!(r.ntendon, c.ntendon);
    assert_eq!(r.nwrap, c.nwrap);
    assert_eq!(r.nJten, c.nJten);
    assert_eq!(r.tendon_adr, c.tendon_adr);
    assert_eq!(r.tendon_num, c.tendon_num);
    assert_eq!(r.tendon_limited, c.tendon_limited);
    assert_eq!(r.wrap_type, c.wrap_type);
    assert_eq!(r.wrap_objid, c.wrap_objid);
    assert_real_slice_close("wrap_prm", &r.wrap_prm, &c.wrap_prm, 1e-12);
    assert_real_slice_close(
        "tendon_length0",
        &r.tendon_length0,
        &c.tendon_length0,
        1e-10,
    );
    assert_real_slice_close(
        "tendon_lengthspring",
        &r.tendon_lengthspring,
        &c.tendon_lengthspring,
        1e-10,
    );
    assert_real_slice_close(
        "tendon_invweight0",
        &r.tendon_invweight0,
        &c.tendon_invweight0,
        1e-10,
    );

    // Equalities.
    assert_eq!(r.neq, c.neq);
    assert_eq!(r.eq_type, c.eq_type);
    assert_eq!(r.eq_obj1id, c.eq_obj1id);
    assert_eq!(r.eq_obj2id, c.eq_obj2id);
    assert_eq!(r.eq_objtype, c.eq_objtype);
    assert_eq!(r.eq_active0, c.eq_active0);
    assert_real_slice_close("eq_data", &r.eq_data, &c.eq_data, 1e-10);

    assert_step_trajectory_parity("objects_parity", &r, &c, 20, &[], None, 1e-9);
}

#[test]
fn actuators_sensors_keys_and_history_parity() {
    let xml = r#"
<mujoco model="act_sens_parity">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <site name="world_ref" pos="0 0 1.0" size="0.015"/>

    <body name="arm1" pos="0 0 1.0">
      <joint name="j1" type="hinge" axis="0 1 0" range="-1.2 1.2" damping="0.1"/>
      <geom name="g1" type="capsule" fromto="0 0 0 0.4 0 0" size="0.04"/>
      <site name="s1" pos="0.4 0 0" size="0.02"/>

      <body name="arm2" pos="0.4 0 0">
        <joint name="j2" type="hinge" axis="0 1 0" range="-1.0 1.0" damping="0.1"/>
        <geom name="g2" type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
        <site name="s2" pos="0.3 0 0" size="0.02"/>
      </body>
    </body>

    <body name="ball_body" pos="0 0.5 1.0">
      <joint name="j_ball" type="ball" damping="0.05"/>
      <geom name="g_ball" type="sphere" size="0.08"/>
      <site name="s_ball" pos="0 0 0.08" size="0.015"/>
    </body>

    <body name="slider_body" pos="0 -0.5 1.0">
      <joint name="j_slide" type="slide" axis="1 0 0" range="-0.4 0.4" damping="0.2"/>
      <geom name="g_slide" type="box" size="0.06 0.06 0.06"/>
      <site name="s_slide" pos="0 0 0" size="0.015"/>
    </body>
  </worldbody>

  <tendon>
    <fixed name="t_arm">
      <joint joint="j1" coef="1.0"/>
    </fixed>
  </tendon>

  <actuator>
    <motor name="a_motor" joint="j1" gear="2.0" ctrlrange="-1 1"/>
    <position name="a_pos" joint="j1" kp="30" kv="2" inheritrange="0.8"/>
    <velocity name="a_vel" joint="j2" kv="5" ctrlrange="-3 3"/>
    <intvelocity name="a_intvel" joint="j2" kp="20" kv="1" actrange="-0.8 0.8" ctrlrange="-2 2"/>
    <damper name="a_damp" joint="j2" kv="3" ctrlrange="0 2"/>
    <cylinder name="a_cyl" joint="j_slide" timeconst="0.5" area="0.02" ctrlrange="-10 10"/>
    <muscle name="a_mus" joint="j1" force="100" scale="150"/>
    <adhesion name="a_adh" body="slider_body" gain="5" ctrlrange="0 1"/>
    <pid name="a_pid" joint="j_slide" kp="40" ki="5" kv="4" imax="2" slewmax="10" input="pos vel ff" posrange="-0.3 0.3" velrange="-1 1" ffrange="-5 5"/>
    <orientation name="a_so3_ball" joint="j_ball" kp="15" kv="1.5" input="quat"/>
    <orientation name="a_so3_site" site="s2" refsite="world_ref" kp="10" kv="1.0"/>
    <dcmotor name="a_dc" joint="j1" motorconst="0.5" resistance="2.0" inductance="0.05" ctrlrange="-12 12"/>
    <motor name="a_delayed" joint="j2" nsample="4" delay="0.01" interp="linear" ctrlrange="-1 1"/>
  </actuator>

  <sensor>
    <touch name="sn_touch" site="s1"/>
    <accelerometer name="sn_acc" site="s1"/>
    <velocimeter name="sn_vel" site="s1"/>
    <gyro name="sn_gyro" site="s1"/>
    <force name="sn_frc" site="s1"/>
    <torque name="sn_trq" site="s1"/>
    <jointpos name="sn_jpos" joint="j1"/>
    <jointvel name="sn_jvel" joint="j1"/>
    <tendonpos name="sn_tpos" tendon="t_arm"/>
    <tendonvel name="sn_tvel" tendon="t_arm"/>
    <actuatorpos name="sn_apos" actuator="a_motor"/>
    <actuatorvel name="sn_avel" actuator="a_motor"/>
    <actuatorfrc name="sn_afrc" actuator="a_motor"/>
    <ballquat name="sn_bquat" joint="j_ball"/>
    <ballangvel name="sn_bvel" joint="j_ball"/>
    <framepos name="sn_fpos" objtype="site" objname="s2" reftype="site" refname="world_ref"/>
    <framequat name="sn_fquat" objtype="body" objname="arm2"/>
    <framelinvel name="sn_flvel" objtype="site" objname="s2"/>
    <frameangvel name="sn_favel" objtype="site" objname="s2"/>
    <subtreecom name="sn_scom" body="arm1"/>
    <subtreelinvel name="sn_slvel" body="arm1"/>
    <subtreeangmom name="sn_samom" body="arm1"/>
    <distance name="sn_gdist" geom1="g1" geom2="g_slide" cutoff="2.0"/>
    <clock name="sn_clk"/>
    <e_potential name="sn_epot"/>
    <e_kinetic name="sn_ekin"/>
    <user name="sn_user" objtype="site" objname="s1" dim="3" needstage="pos"/>
    <jointpos name="sn_jpos_del" joint="j1" nsample="4" delay="0.01"/>
  </sensor>

  <custom>
    <numeric name="num_a" size="3" data="1.5 2.5 3.5"/>
    <text name="txt_a" data="hello_mujoco"/>
    <tuple name="tup_a">
      <element objtype="body" objname="arm1" prm="1.25"/>
      <element objtype="site" objname="s2" prm="2.5"/>
    </tuple>
  </custom>

  <keyframe>
    <key name="k0" time="0.1" qpos="0.2 -0.3 2 0 0 0 0.05" qvel="0.1 0.2 0 0 0 0.05"/>
  </keyframe>
</mujoco>
"#;

    let mut spec = MjSpec::new("act_sens_parity");
    spec.compiler.degree = false;
    spec.option.timestep = f64_to_real(0.005);

    let mut floor = GeomSpec::default();
    floor.name = "floor".to_owned();
    floor.kind = GeomType::Plane;
    floor.size = [5.0, 5.0, 0.1];
    spec.world.add_geom(floor);

    let mut wref = SiteSpec::default();
    wref.name = "world_ref".to_owned();
    wref.pos = [0.0, 0.0, 1.0];
    wref.size[0] = 0.015;
    spec.world.add_site(wref);

    let mut arm1 = BodySpec::new("arm1");
    arm1.pos = [0.0, 0.0, 1.0];
    let mut j1 = JointSpec::default();
    j1.name = "j1".to_owned();
    j1.kind = JointType::Hinge;
    j1.axis = [0.0, 1.0, 0.0];
    j1.range = [-1.2, 1.2];
    j1.damping[0] = 0.1;
    arm1.add_joint(j1);
    let mut g1 = GeomSpec::default();
    g1.name = "g1".to_owned();
    g1.kind = GeomType::Capsule;
    g1.fromto = [0.0, 0.0, 0.0, 0.4, 0.0, 0.0];
    g1.size[0] = 0.04;
    arm1.add_geom(g1);
    let mut s1 = SiteSpec::default();
    s1.name = "s1".to_owned();
    s1.pos = [0.4, 0.0, 0.0];
    s1.size[0] = 0.02;
    arm1.add_site(s1);

    let mut arm2 = BodySpec::new("arm2");
    arm2.pos = [0.4, 0.0, 0.0];
    let mut j2 = JointSpec::default();
    j2.name = "j2".to_owned();
    j2.kind = JointType::Hinge;
    j2.axis = [0.0, 1.0, 0.0];
    j2.range = [-1.0, 1.0];
    j2.damping[0] = 0.1;
    arm2.add_joint(j2);
    let mut g2 = GeomSpec::default();
    g2.name = "g2".to_owned();
    g2.kind = GeomType::Capsule;
    g2.fromto = [0.0, 0.0, 0.0, 0.3, 0.0, 0.0];
    g2.size[0] = 0.03;
    arm2.add_geom(g2);
    let mut s2 = SiteSpec::default();
    s2.name = "s2".to_owned();
    s2.pos = [0.3, 0.0, 0.0];
    s2.size[0] = 0.02;
    arm2.add_site(s2);
    arm1.add_body(arm2);
    spec.world.add_body(arm1);

    let mut ball_body = BodySpec::new("ball_body");
    ball_body.pos = [0.0, 0.5, 1.0];
    let mut jball = JointSpec::default();
    jball.name = "j_ball".to_owned();
    jball.kind = JointType::Ball;
    jball.damping[0] = 0.05;
    ball_body.add_joint(jball);
    let mut gball = GeomSpec::default();
    gball.name = "g_ball".to_owned();
    gball.kind = GeomType::Sphere;
    gball.size[0] = 0.08;
    ball_body.add_geom(gball);
    let mut sball = SiteSpec::default();
    sball.name = "s_ball".to_owned();
    sball.pos = [0.0, 0.0, 0.08];
    sball.size[0] = 0.015;
    ball_body.add_site(sball);
    spec.world.add_body(ball_body);

    let mut slider_body = BodySpec::new("slider_body");
    slider_body.pos = [0.0, -0.5, 1.0];
    let mut jslide = JointSpec::default();
    jslide.name = "j_slide".to_owned();
    jslide.kind = JointType::Slide;
    jslide.axis = [1.0, 0.0, 0.0];
    jslide.range = [-0.4, 0.4];
    jslide.damping[0] = 0.2;
    slider_body.add_joint(jslide);
    let mut gslide = GeomSpec::default();
    gslide.name = "g_slide".to_owned();
    gslide.kind = GeomType::Box;
    gslide.size = [0.06, 0.06, 0.06];
    slider_body.add_geom(gslide);
    let mut sslide = SiteSpec::default();
    sslide.name = "s_slide".to_owned();
    sslide.size[0] = 0.015;
    slider_body.add_site(sslide);
    spec.world.add_body(slider_body);

    let mut ten = TendonSpec::default();
    ten.name = "t_arm".to_owned();
    ten.wrap_joint("j1", 1.0);
    spec.tendons.push(ten);

    // Actuators.
    let mut a_motor = ActuatorSpec::default();
    a_motor.name = "a_motor".to_owned();
    a_motor.trntype = TrnType::Joint;
    a_motor.target = "j1".to_owned();
    a_motor.gear[0] = 2.0;
    a_motor.ctrlrange = [-1.0, 1.0];
    a_motor.set_to_motor();
    spec.actuators.push(a_motor);

    let mut a_pos = ActuatorSpec::default();
    a_pos.name = "a_pos".to_owned();
    a_pos.trntype = TrnType::Joint;
    a_pos.target = "j1".to_owned();
    a_pos
        .set_to_position(30.0, Some(2.0), None, None, 0.8)
        .unwrap();
    spec.actuators.push(a_pos);

    let mut a_vel = ActuatorSpec::default();
    a_vel.name = "a_vel".to_owned();
    a_vel.trntype = TrnType::Joint;
    a_vel.target = "j2".to_owned();
    a_vel.ctrlrange = [-3.0, 3.0];
    a_vel.set_to_velocity(5.0);
    spec.actuators.push(a_vel);

    let mut a_intvel = ActuatorSpec::default();
    a_intvel.name = "a_intvel".to_owned();
    a_intvel.trntype = TrnType::Joint;
    a_intvel.target = "j2".to_owned();
    a_intvel.actrange = [-0.8, 0.8];
    a_intvel.ctrlrange = [-2.0, 2.0];
    a_intvel
        .set_to_intvelocity(20.0, Some(1.0), None, None, 0.0)
        .unwrap();
    spec.actuators.push(a_intvel);

    let mut a_damp = ActuatorSpec::default();
    a_damp.name = "a_damp".to_owned();
    a_damp.trntype = TrnType::Joint;
    a_damp.target = "j2".to_owned();
    a_damp.ctrlrange = [0.0, 2.0];
    a_damp.set_to_damper(3.0).unwrap();
    spec.actuators.push(a_damp);

    let mut a_cyl = ActuatorSpec::default();
    a_cyl.name = "a_cyl".to_owned();
    a_cyl.trntype = TrnType::Joint;
    a_cyl.target = "j_slide".to_owned();
    a_cyl.ctrlrange = [-10.0, 10.0];
    a_cyl.set_to_cylinder(0.5, 0.0, 0.02, None);
    spec.actuators.push(a_cyl);

    let mut a_mus = ActuatorSpec::default();
    a_mus.name = "a_mus".to_owned();
    a_mus.trntype = TrnType::Joint;
    a_mus.target = "j1".to_owned();
    a_mus
        .set_to_muscle(MuscleParams {
            force: 100.0,
            scale: 150.0,
            ..MuscleParams::default()
        })
        .unwrap();
    spec.actuators.push(a_mus);

    let mut a_adh = ActuatorSpec::default();
    a_adh.name = "a_adh".to_owned();
    a_adh.trntype = TrnType::Body;
    a_adh.target = "slider_body".to_owned();
    a_adh.ctrlrange = [0.0, 1.0];
    a_adh.set_to_adhesion(5.0).unwrap();
    spec.actuators.push(a_adh);

    let mut a_pid = ActuatorSpec::default();
    a_pid.name = "a_pid".to_owned();
    a_pid.trntype = TrnType::Joint;
    a_pid.target = "j_slide".to_owned();
    a_pid.ctrlrange = [-0.3, 0.3];
    a_pid.velrange = [-1.0, 1.0];
    a_pid.ffrange = [-5.0, 5.0];
    a_pid
        .set_to_pid(
            40.0,
            Some(4.0),
            None,
            Some(5.0),
            Some(2.0),
            Some(10.0),
            0.0,
            7,
        )
        .unwrap();
    spec.actuators.push(a_pid);

    let mut a_so3_ball = ActuatorSpec::default();
    a_so3_ball.name = "a_so3_ball".to_owned();
    a_so3_ball.trntype = TrnType::Joint;
    a_so3_ball.target = "j_ball".to_owned();
    a_so3_ball
        .set_to_orientation(15.0, Some(1.5), None, mujoco::CtrlChart::Quat as i32)
        .unwrap();
    spec.actuators.push(a_so3_ball);

    let mut a_so3_site = ActuatorSpec::default();
    a_so3_site.name = "a_so3_site".to_owned();
    a_so3_site.trntype = TrnType::Site;
    a_so3_site.target = "s2".to_owned();
    a_so3_site.refsite = "world_ref".to_owned();
    a_so3_site
        .set_to_orientation(10.0, Some(1.0), None, mujoco::CtrlChart::ExpMap as i32)
        .unwrap();
    spec.actuators.push(a_so3_site);

    let mut a_dc = ActuatorSpec::default();
    a_dc.name = "a_dc".to_owned();
    a_dc.trntype = TrnType::Joint;
    a_dc.target = "j1".to_owned();
    a_dc.ctrlrange = [-12.0, 12.0];
    a_dc.set_to_dcmotor(DcMotorParams {
        motorconst: [0.5, 0.0],
        resistance: 2.0,
        inductance: [0.05, 0.0],
        ..DcMotorParams::default()
    })
    .unwrap();
    spec.actuators.push(a_dc);

    let mut a_del = ActuatorSpec::default();
    a_del.name = "a_delayed".to_owned();
    a_del.trntype = TrnType::Joint;
    a_del.target = "j2".to_owned();
    a_del.nsample = 4;
    a_del.delay = 0.01;
    a_del.interp = 1;
    a_del.ctrlrange = [-1.0, 1.0];
    a_del.set_to_motor();
    spec.actuators.push(a_del);

    // Sensors.
    let add_s = |spec: &mut MjSpec, name: &str, kind: SensorType, ot: ObjType, on: &str| {
        let mut s = SensorSpec::default();
        s.name = name.to_owned();
        s.kind = kind;
        s.objtype = ot;
        s.objname = on.to_owned();
        spec.sensors.push(s);
    };
    add_s(
        &mut spec,
        "sn_touch",
        SensorType::Touch,
        ObjType::Site,
        "s1",
    );
    add_s(
        &mut spec,
        "sn_acc",
        SensorType::Accelerometer,
        ObjType::Site,
        "s1",
    );
    add_s(
        &mut spec,
        "sn_vel",
        SensorType::Velocimeter,
        ObjType::Site,
        "s1",
    );
    add_s(&mut spec, "sn_gyro", SensorType::Gyro, ObjType::Site, "s1");
    add_s(&mut spec, "sn_frc", SensorType::Force, ObjType::Site, "s1");
    add_s(&mut spec, "sn_trq", SensorType::Torque, ObjType::Site, "s1");
    add_s(
        &mut spec,
        "sn_jpos",
        SensorType::JointPos,
        ObjType::Joint,
        "j1",
    );
    add_s(
        &mut spec,
        "sn_jvel",
        SensorType::JointVel,
        ObjType::Joint,
        "j1",
    );
    add_s(
        &mut spec,
        "sn_tpos",
        SensorType::TendonPos,
        ObjType::Tendon,
        "t_arm",
    );
    add_s(
        &mut spec,
        "sn_tvel",
        SensorType::TendonVel,
        ObjType::Tendon,
        "t_arm",
    );
    add_s(
        &mut spec,
        "sn_apos",
        SensorType::ActuatorPos,
        ObjType::Actuator,
        "a_motor",
    );
    add_s(
        &mut spec,
        "sn_avel",
        SensorType::ActuatorVel,
        ObjType::Actuator,
        "a_motor",
    );
    add_s(
        &mut spec,
        "sn_afrc",
        SensorType::ActuatorFrc,
        ObjType::Actuator,
        "a_motor",
    );
    add_s(
        &mut spec,
        "sn_bquat",
        SensorType::BallQuat,
        ObjType::Joint,
        "j_ball",
    );
    add_s(
        &mut spec,
        "sn_bvel",
        SensorType::BallAngVel,
        ObjType::Joint,
        "j_ball",
    );
    {
        let mut s = SensorSpec::default();
        s.name = "sn_fpos".to_owned();
        s.kind = SensorType::FramePos;
        s.objtype = ObjType::Site;
        s.objname = "s2".to_owned();
        s.reftype = ObjType::Site;
        s.refname = "world_ref".to_owned();
        spec.sensors.push(s);
    }
    add_s(
        &mut spec,
        "sn_fquat",
        SensorType::FrameQuat,
        ObjType::Body,
        "arm2",
    );
    add_s(
        &mut spec,
        "sn_flvel",
        SensorType::FrameLinVel,
        ObjType::Site,
        "s2",
    );
    add_s(
        &mut spec,
        "sn_favel",
        SensorType::FrameAngVel,
        ObjType::Site,
        "s2",
    );
    add_s(
        &mut spec,
        "sn_scom",
        SensorType::SubtreeCom,
        ObjType::Body,
        "arm1",
    );
    add_s(
        &mut spec,
        "sn_slvel",
        SensorType::SubtreeLinVel,
        ObjType::Body,
        "arm1",
    );
    add_s(
        &mut spec,
        "sn_samom",
        SensorType::SubtreeAngMom,
        ObjType::Body,
        "arm1",
    );
    {
        let mut s = SensorSpec::default();
        s.name = "sn_gdist".to_owned();
        s.kind = SensorType::GeomDist;
        s.objtype = ObjType::Geom;
        s.objname = "g1".to_owned();
        s.reftype = ObjType::Geom;
        s.refname = "g_slide".to_owned();
        s.cutoff = 2.0;
        spec.sensors.push(s);
    }
    add_s(&mut spec, "sn_clk", SensorType::Clock, ObjType::Unknown, "");
    add_s(
        &mut spec,
        "sn_epot",
        SensorType::EPotential,
        ObjType::Unknown,
        "",
    );
    add_s(
        &mut spec,
        "sn_ekin",
        SensorType::EKinetic,
        ObjType::Unknown,
        "",
    );
    {
        let mut s = SensorSpec::default();
        s.name = "sn_user".to_owned();
        s.kind = SensorType::User;
        s.objtype = ObjType::Site;
        s.objname = "s1".to_owned();
        s.dim = 3;
        s.needstage = mujoco::Stage::Pos;
        spec.sensors.push(s);
    }
    {
        let mut s = SensorSpec::default();
        s.name = "sn_jpos_del".to_owned();
        s.kind = SensorType::JointPos;
        s.objtype = ObjType::Joint;
        s.objname = "j1".to_owned();
        s.nsample = 4;
        s.delay = 0.01;
        spec.sensors.push(s);
    }

    // Custom elements & keyframe.
    spec.numerics.push(NumericSpec {
        name: "num_a".to_owned(),
        size: 3,
        data: vec![1.5, 2.5, 3.5],
        info: String::new(),
    });
    spec.texts.push(TextSpec {
        name: "txt_a".to_owned(),
        data: "hello_mujoco".to_owned(),
        info: String::new(),
    });
    spec.tuples.push(TupleSpec {
        name: "tup_a".to_owned(),
        objtype: vec![ObjType::Body, ObjType::Site],
        objname: vec!["arm1".to_owned(), "s2".to_owned()],
        objprm: vec![1.25, 2.5],
        info: String::new(),
    });
    let mut k0 = KeySpec::default();
    k0.name = "k0".to_owned();
    k0.time = 0.1;
    k0.qpos = vec![0.2, -0.3, 2.0, 0.0, 0.0, 0.0, 0.05];
    k0.qvel = vec![0.1, 0.2, 0.0, 0.0, 0.0, 0.05];
    spec.keys.push(k0);

    let r = compile_spec(&spec, None).expect("Rust compiles act_sens_parity");
    let c = compile_c_xml(xml);

    assert_core_model_parity("act_sens_parity", &r, &c, 1e-10);

    // Actuators.
    assert_eq!(r.nactuator, c.nactuator);
    assert_eq!(r.nu, c.nu);
    assert_eq!(r.na, c.na);
    assert_eq!(r.nout, c.nout);
    assert_eq!(r.nhistory, c.nhistory);
    assert_eq!(r.actuator_trntype, c.actuator_trntype);
    assert_eq!(r.actuator_dyntype, c.actuator_dyntype);
    assert_eq!(r.actuator_gaintype, c.actuator_gaintype);
    assert_eq!(r.actuator_biastype, c.actuator_biastype);
    assert_eq!(r.actuator_trnid, c.actuator_trnid);
    assert_eq!(r.actuator_actadr, c.actuator_actadr);
    assert_eq!(r.actuator_actnum, c.actuator_actnum);
    assert_eq!(r.actuator_ctrladr, c.actuator_ctrladr);
    assert_eq!(r.actuator_ctrlnum, c.actuator_ctrlnum);
    assert_eq!(r.actuator_ctrlspec, c.actuator_ctrlspec);
    assert_eq!(r.actuator_ctrllimited, c.actuator_ctrllimited);
    assert_eq!(r.actuator_forcelimited, c.actuator_forcelimited);
    assert_eq!(r.actuator_actlimited, c.actuator_actlimited);
    assert_eq!(r.actuator_history, c.actuator_history);
    assert_eq!(r.actuator_historyadr, c.actuator_historyadr);
    assert_real_slice_close(
        "actuator_dynprm",
        &r.actuator_dynprm,
        &c.actuator_dynprm,
        1e-10,
    );
    assert_real_slice_close(
        "actuator_gainprm",
        &r.actuator_gainprm,
        &c.actuator_gainprm,
        1e-10,
    );
    assert_real_slice_close(
        "actuator_biasprm",
        &r.actuator_biasprm,
        &c.actuator_biasprm,
        1e-10,
    );
    assert_real_slice_close(
        "actuator_ctrlrange",
        &r.actuator_ctrlrange,
        &c.actuator_ctrlrange,
        1e-10,
    );
    assert_real_slice_close(
        "actuator_actrange",
        &r.actuator_actrange,
        &c.actuator_actrange,
        1e-10,
    );
    assert_real_slice_close(
        "actuator_lengthrange",
        &r.actuator_lengthrange,
        &c.actuator_lengthrange,
        1e-5,
    );

    // Sensors.
    assert_eq!(r.nsensor, c.nsensor);
    assert_eq!(r.nsensordata, c.nsensordata);
    assert_eq!(r.sensor_type, c.sensor_type);
    assert_eq!(r.sensor_datatype, c.sensor_datatype);
    assert_eq!(r.sensor_needstage, c.sensor_needstage);
    assert_eq!(r.sensor_objtype, c.sensor_objtype);
    assert_eq!(r.sensor_objid, c.sensor_objid);
    assert_eq!(r.sensor_reftype, c.sensor_reftype);
    assert_eq!(r.sensor_refid, c.sensor_refid);
    assert_eq!(r.sensor_dim, c.sensor_dim);
    assert_eq!(r.sensor_adr, c.sensor_adr);
    assert_eq!(r.sensor_history, c.sensor_history);
    assert_eq!(r.sensor_historyadr, c.sensor_historyadr);

    // Custom elements & keyframe.
    assert_eq!(r.nnumeric, c.nnumeric);
    assert_real_slice_close("numeric_data", &r.numeric_data, &c.numeric_data, 1e-12);
    assert_eq!(r.ntext, c.ntext);
    assert_eq!(r.text_data, c.text_data);
    assert_eq!(r.ntuple, c.ntuple);
    assert_eq!(r.tuple_objtype, c.tuple_objtype);
    assert_eq!(r.tuple_objid, c.tuple_objid);
    assert_real_slice_close("tuple_objprm", &r.tuple_objprm, &c.tuple_objprm, 1e-12);
    assert_eq!(r.nkey, c.nkey);
    assert_real_slice_close("key_time", &r.key_time, &c.key_time, 1e-12);
    assert_real_slice_close("key_qpos", &r.key_qpos, &c.key_qpos, 1e-12);
    assert_real_slice_close("key_qvel", &r.key_qvel, &c.key_qvel, 1e-12);

    // Build deterministic non-zero control vector and step 20 steps from keyframe 0!
    let mut ctrl = vec![f64_to_real(0.0); r.nu as usize];
    for (i, v) in ctrl.iter_mut().enumerate() {
        *v = f64_to_real(0.05 * ((i as f64) % 3.0 - 1.0));
    }
    // Set unit quaternion for the quaternion SO(3) orientation actuator (ctrlnum == 4).
    for ai in 0..(r.nactuator as usize) {
        if r.actuator_trntype[ai] == (TrnType::So3 as i32) && r.actuator_ctrlnum[ai] == 4 {
            let ca = r.actuator_ctrladr[ai] as usize;
            ctrl[ca] = f64_to_real(1.0);
            ctrl[ca + 1] = f64_to_real(0.0);
            ctrl[ca + 2] = f64_to_real(0.0);
            ctrl[ca + 3] = f64_to_real(0.0);
        }
    }
    assert_step_trajectory_parity("act_sens_parity", &r, &c, 20, &ctrl, Some(0), 1e-6);
}

#[test]
fn assets_meshes_hfields_textures_materials_skins_parity() {
    let xml = r#"
<mujoco model="assets_parity">
  <option timestep="0.005"/>
  <asset>
    <mesh name="m_sphere" builtin="sphere" params="1" scale="0.2 0.25 0.3"/>
    <mesh name="m_tetra" vertex="0 0 0 0.2 0 0 0 0.3 0 0 0 0.4" inertia="exact"/>
    <hfield name="hf0" nrow="3" ncol="3" size="1 1 0.5 0.1" elevation="0 0.5 1 0.2 0.8 0.4 0.1 0.3 0.6"/>
    <texture name="tex_chk" type="2d" builtin="checker" mark="cross" rgb1="0.1 0.2 0.3" rgb2="0.8 0.7 0.6" markrgb="1 0 0" width="8" height="8"/>
    <material name="mat0" texture="tex_chk" texrepeat="2 2" rgba="0.9 0.8 0.7 1"/>
  </asset>
  <worldbody>
    <geom name="g_hf" type="hfield" hfield="hf0" material="mat0"/>
    <body name="b_mesh" pos="0 0 1.0">
      <freejoint/>
      <geom name="g_mesh" type="mesh" mesh="m_sphere" material="mat0"/>
      <geom name="g_fit_box" type="box" mesh="m_tetra" pos="0.4 0 0"/>
    </body>
    <body name="b_sdf" pos="0.5 0 1.2">
      <freejoint/>
      <geom name="g_sdf" type="sdf" mesh="m_tetra"/>
    </body>
  </worldbody>
</mujoco>
"#;

    let mut spec = MjSpec::new("assets_parity");
    spec.option.timestep = f64_to_real(0.005);

    let mut m_sph = MeshSpec::default();
    m_sph.name = "m_sphere".to_owned();
    m_sph.builtin = Some((MeshBuiltin::Sphere, vec![1.0]));
    m_sph.scale = [0.2, 0.25, 0.3];
    spec.meshes.push(m_sph);

    let mut m_tet = MeshSpec::default();
    m_tet.name = "m_tetra".to_owned();
    m_tet.uservert = vec![0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.4];
    m_tet.inertia = MeshInertia::Exact;
    spec.meshes.push(m_tet);

    let mut hf = HFieldSpec::default();
    hf.name = "hf0".to_owned();
    hf.nrow = 3;
    hf.ncol = 3;
    hf.size = [1.0, 1.0, 0.5, 0.1];
    // XML `elevation` stores rows top-to-bottom and flips into bottom-to-top `hfield->userdata`.
    hf.userdata = vec![0.1, 0.3, 0.6, 0.2, 0.8, 0.4, 0.0, 0.5, 1.0];
    spec.hfields.push(hf);

    let mut tex = TextureSpec::default();
    tex.name = "tex_chk".to_owned();
    tex.kind = TextureType::Tex2d;
    tex.builtin = BuiltinType::Checker;
    tex.mark = MarkType::Cross;
    tex.rgb1 = [0.1, 0.2, 0.3];
    tex.rgb2 = [0.8, 0.7, 0.6];
    tex.markrgb = [1.0, 0.0, 0.0];
    tex.width = 8;
    tex.height = 8;
    spec.textures.push(tex);

    let mut mat = MaterialSpec::default();
    mat.name = "mat0".to_owned();
    mat.textures[1] = "tex_chk".to_owned(); // mjTEXROLE_RGB == 1
    mat.texrepeat = [2.0, 2.0];
    mat.rgba = [0.9, 0.8, 0.7, 1.0];
    spec.materials.push(mat);

    let mut ghf = GeomSpec::default();
    ghf.name = "g_hf".to_owned();
    ghf.kind = GeomType::Hfield;
    ghf.hfieldname = "hf0".to_owned();
    ghf.material = "mat0".to_owned();
    spec.world.add_geom(ghf);

    let mut b_mesh = BodySpec::new("b_mesh");
    b_mesh.pos = [0.0, 0.0, 1.0];
    let mut jf1 = JointSpec::default();
    jf1.kind = JointType::Free;
    b_mesh.add_joint(jf1);
    let mut gm = GeomSpec::default();
    gm.name = "g_mesh".to_owned();
    gm.kind = GeomType::Mesh;
    gm.meshname = "m_sphere".to_owned();
    gm.material = "mat0".to_owned();
    b_mesh.add_geom(gm);
    let mut gfit = GeomSpec::default();
    gfit.name = "g_fit_box".to_owned();
    gfit.kind = GeomType::Box;
    gfit.meshname = "m_tetra".to_owned();
    gfit.pos = [0.4, 0.0, 0.0];
    b_mesh.add_geom(gfit);
    spec.world.add_body(b_mesh);

    let mut b_sdf = BodySpec::new("b_sdf");
    b_sdf.pos = [0.5, 0.0, 1.2];
    let mut jf2 = JointSpec::default();
    jf2.kind = JointType::Free;
    b_sdf.add_joint(jf2);
    let mut gsdf = GeomSpec::default();
    gsdf.name = "g_sdf".to_owned();
    gsdf.kind = GeomType::Sdf;
    gsdf.meshname = "m_tetra".to_owned();
    b_sdf.add_geom(gsdf);
    spec.world.add_body(b_sdf);

    let r = compile_spec(&spec, None).expect("Rust compiles assets_parity");
    let c = compile_c_xml(xml);

    assert_core_model_parity("assets_parity", &r, &c, 1e-6);

    assert_eq!(r.nmesh, c.nmesh);
    assert_eq!(r.mesh_vertnum, c.mesh_vertnum);
    assert_eq!(r.mesh_facenum, c.mesh_facenum);
    assert_real_slice_close("mesh_scale", &r.mesh_scale, &c.mesh_scale, 1e-10);
    assert_real_slice_close("mesh_pos", &r.mesh_pos, &c.mesh_pos, 1e-6);
    assert!(r.noct > 0 && c.noct > 0, "SDF octree compiled on both");

    assert_eq!(r.nhfield, c.nhfield);
    assert_eq!(r.hfield_nrow, c.hfield_nrow);
    assert_eq!(r.hfield_ncol, c.hfield_ncol);
    assert_f32_slice_close("hfield_data", &r.hfield_data, &c.hfield_data, 1e-6);

    assert_eq!(r.ntex, c.ntex);
    assert_eq!(r.tex_data, c.tex_data);
    assert_eq!(r.nmat, c.nmat);
    assert_eq!(r.mat_texid, c.mat_texid);

    // Also verify inline SkinSpec compilation independently (weight normalization & bone binding).
    let mut skin_spec = MjSpec::new("skin_test");
    let mut sb = BodySpec::new("bone0");
    let mut sg = GeomSpec::default();
    sg.kind = GeomType::Sphere;
    sg.size[0] = 0.1;
    sb.add_geom(sg);
    skin_spec.world.add_body(sb);
    let mut sk = SkinSpec::default();
    sk.name = "sk0".to_owned();
    sk.vert = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    sk.face = vec![0, 1, 2];
    sk.bodyname = vec!["bone0".to_owned()];
    sk.bindpos = vec![0.0, 0.0, 0.0];
    sk.bindquat = vec![2.0, 0.0, 0.0, 0.0];
    sk.vertid = vec![vec![0, 1, 2]];
    sk.vertweight = vec![vec![2.0, 2.0, 2.0]];
    skin_spec.skins.push(sk);
    let ms = compile_spec(&skin_spec, None).expect("compile skin");
    assert_eq!(ms.nskin, 1);
    assert_eq!(ms.skin_bonebodyid, vec![1]);
    assert_f32_slice_close(
        "skin_bonebindquat",
        &ms.skin_bonebindquat,
        &[1.0, 0.0, 0.0, 0.0],
        1e-6,
    );
    assert_f32_slice_close(
        "skin_bonevertweight",
        &ms.skin_bonevertweight,
        &[1.0, 1.0, 1.0],
        1e-6,
    );
}

#[test]
fn defaults_replicate_attach_fusestatic_discardvisual_parity() {
    // 1. Default class inheritance + <replicate>.
    let rep_xml = r#"
<mujoco model="rep_parity">
  <compiler angle="degree"/>
  <default>
    <default class="robot">
      <geom rgba="0.2 0.4 0.8 1" density="600"/>
      <default class="limb">
        <geom size="0.06 0.08 0.1"/>
        <joint damping="0.3"/>
      </default>
    </default>
  </default>
  <worldbody>
    <replicate count="3" offset="0.4 0 0" euler="0 0 15" sep="_">
      <body name="unit" pos="0 0 1.0">
        <joint name="j" class="limb" type="hinge" axis="0 1 0"/>
        <geom name="g" class="limb" type="box"/>
      </body>
    </replicate>
  </worldbody>
</mujoco>
"#;

    let mut rep_spec = MjSpec::new("rep_parity");
    rep_spec.compiler.degree = true;
    {
        let robot = rep_spec.defaults.add_default("robot", None).unwrap();
        robot.geom.rgba = [0.2, 0.4, 0.8, 1.0];
        robot.geom.density = 600.0;
    }
    {
        let limb = rep_spec
            .defaults
            .add_default("limb", Some("robot"))
            .unwrap();
        limb.geom.size = [0.06, 0.08, 0.1];
        limb.joint.damping[0] = 0.3;
    }
    let mut tmpl = BodySpec::new("tmpl");
    let mut unit = BodySpec::new("unit");
    unit.pos = [0.0, 0.0, 1.0];
    let mut j = rep_spec.default_joint("limb");
    j.name = "j".to_owned();
    j.kind = JointType::Hinge;
    j.axis = [0.0, 1.0, 0.0];
    unit.add_joint(j);
    let mut g = rep_spec.default_geom("limb");
    g.name = "g".to_owned();
    g.kind = GeomType::Box;
    unit.add_geom(g);
    tmpl.add_body(unit);

    replicate_into_body(
        &mut rep_spec.world,
        None,
        &tmpl,
        true,
        *b"xyz",
        ReplicateOptions {
            count: 3,
            offset: [0.4, 0.0, 0.0],
            euler: [0.0, 0.0, 15.0],
            separator: "_",
        },
    )
    .expect("replicate");

    let r_rep = compile_spec(&rep_spec, None).expect("Rust compiles rep_parity");
    let c_rep = compile_c_xml(rep_xml);
    assert_core_model_parity("rep_parity", &r_rep, &c_rep, 1e-10);
    assert_eq!(
        r_rep.name2id(ObjType::Body, "unit_0"),
        c_rep.name2id(ObjType::Body, "unit_0")
    );
    assert_eq!(
        r_rep.name2id(ObjType::Body, "unit_2"),
        c_rep.name2id(ObjType::Body, "unit_2")
    );

    // 2. FuseStatic parity (multi-level static chain + referenced static body preserved).
    let fuse_xml = r#"
<mujoco model="fuse_parity">
  <compiler fusestatic="true"/>
  <worldbody>
    <body name="moving" pos="0 0 1.0">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <geom name="g0" type="box" size="0.1 0.1 0.1"/>
      <body name="static1" pos="0.2 0 0" euler="0 0 30">
        <geom name="g1" type="sphere" size="0.06"/>
        <body name="static2" pos="0.15 0.05 0">
          <geom name="g2" type="capsule" fromto="0 0 0 0 0 0.1" size="0.03"/>
        </body>
      </body>
      <body name="kept_ref" pos="-0.2 0 0">
        <geom name="g_ref" type="sphere" size="0.05"/>
      </body>
    </body>
  </worldbody>
  <sensor>
    <framepos name="s_ref" objtype="body" objname="kept_ref"/>
  </sensor>
</mujoco>
"#;
    let mut fuse_spec = MjSpec::new("fuse_parity");
    fuse_spec.compiler.fusestatic = true;
    let mut moving = BodySpec::new("moving");
    moving.pos = [0.0, 0.0, 1.0];
    let mut j0 = JointSpec::default();
    j0.name = "j0".to_owned();
    j0.kind = JointType::Hinge;
    j0.axis = [0.0, 1.0, 0.0];
    moving.add_joint(j0);
    let mut g0 = GeomSpec::default();
    g0.name = "g0".to_owned();
    g0.kind = GeomType::Box;
    g0.size = [0.1, 0.1, 0.1];
    moving.add_geom(g0);

    let mut static1 = BodySpec::new("static1");
    static1.pos = [0.2, 0.0, 0.0];
    static1.alt = Orientation::from_euler([0.0, 0.0, 30.0]);
    let mut g1 = GeomSpec::default();
    g1.name = "g1".to_owned();
    g1.kind = GeomType::Sphere;
    g1.size[0] = 0.06;
    static1.add_geom(g1);

    let mut static2 = BodySpec::new("static2");
    static2.pos = [0.15, 0.05, 0.0];
    let mut g2 = GeomSpec::default();
    g2.name = "g2".to_owned();
    g2.kind = GeomType::Capsule;
    g2.fromto = [0.0, 0.0, 0.0, 0.0, 0.0, 0.1];
    g2.size[0] = 0.03;
    static2.add_geom(g2);
    static1.add_body(static2);
    moving.add_body(static1);

    let mut kept_ref = BodySpec::new("kept_ref");
    kept_ref.pos = [-0.2, 0.0, 0.0];
    let mut g_ref = GeomSpec::default();
    g_ref.name = "g_ref".to_owned();
    g_ref.kind = GeomType::Sphere;
    g_ref.size[0] = 0.05;
    kept_ref.add_geom(g_ref);
    moving.add_body(kept_ref);
    fuse_spec.world.add_body(moving);

    let mut s_ref = SensorSpec::default();
    s_ref.name = "s_ref".to_owned();
    s_ref.kind = SensorType::FramePos;
    s_ref.objtype = ObjType::Body;
    s_ref.objname = "kept_ref".to_owned();
    fuse_spec.sensors.push(s_ref);

    let r_fuse = compile_spec(&fuse_spec, None).expect("Rust compiles fuse_parity");
    let c_fuse = compile_c_xml(fuse_xml);
    assert_core_model_parity("fuse_parity", &r_fuse, &c_fuse, 1e-10);
    assert_step_trajectory_parity("fuse_parity", &r_fuse, &c_fuse, 15, &[], None, 1e-9);

    // 3. DiscardVisual parity (mass-bearing visual geom discarded after inertia adoption;
    //    referenced visual geom retained).
    let dv_xml = r#"
<mujoco model="dv_parity">
  <compiler discardvisual="true"/>
  <worldbody>
    <body name="b" pos="0 0 1.0">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom name="col" type="sphere" size="0.05"/>
      <geom name="vis_drop" type="box" pos="0.1 0 0" size="0.1 0.05 0.05" contype="0" conaffinity="0"/>
      <geom name="vis_keep" type="sphere" pos="-0.1 0 0" size="0.04" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <sensor>
    <framepos name="s_vis" objtype="geom" objname="vis_keep"/>
  </sensor>
</mujoco>
"#;
    let mut dv_spec = MjSpec::new("dv_parity");
    dv_spec.compiler.discardvisual = true;
    let mut b = BodySpec::new("b");
    b.pos = [0.0, 0.0, 1.0];
    let mut j = JointSpec::default();
    j.name = "j".to_owned();
    j.kind = JointType::Hinge;
    j.axis = [0.0, 1.0, 0.0];
    b.add_joint(j);
    let mut col = GeomSpec::default();
    col.name = "col".to_owned();
    col.kind = GeomType::Sphere;
    col.size[0] = 0.05;
    b.add_geom(col);
    let mut vis_drop = GeomSpec::default();
    vis_drop.name = "vis_drop".to_owned();
    vis_drop.kind = GeomType::Box;
    vis_drop.pos = [0.1, 0.0, 0.0];
    vis_drop.size = [0.1, 0.05, 0.05];
    vis_drop.contype = 0;
    vis_drop.conaffinity = 0;
    b.add_geom(vis_drop);
    let mut vis_keep = GeomSpec::default();
    vis_keep.name = "vis_keep".to_owned();
    vis_keep.kind = GeomType::Sphere;
    vis_keep.pos = [-0.1, 0.0, 0.0];
    vis_keep.size[0] = 0.04;
    vis_keep.contype = 0;
    vis_keep.conaffinity = 0;
    b.add_geom(vis_keep);
    dv_spec.world.add_body(b);
    let mut s_vis = SensorSpec::default();
    s_vis.name = "s_vis".to_owned();
    s_vis.kind = SensorType::FramePos;
    s_vis.objtype = ObjType::Geom;
    s_vis.objname = "vis_keep".to_owned();
    dv_spec.sensors.push(s_vis);

    let r_dv = compile_spec(&dv_spec, None).expect("Rust compiles dv_parity");
    let c_dv = compile_c_xml(dv_xml);
    assert_core_model_parity("dv_parity", &r_dv, &c_dv, 1e-10);
    assert_eq!(r_dv.ngeom, 2);

    // 4. Attach spec with Conflict::Error / Conflict::Merge (both parent & child author timestep).
    let mut parent = MjSpec::new("parent");
    parent.option.timestep = f64_to_real(0.004);
    parent.compiler.conflict = Conflict::Error;
    let mut child = MjSpec::new("child");
    child.option.timestep = f64_to_real(0.01);
    let mut cb = BodySpec::new("leaf");
    let mut cg = GeomSpec::default();
    cg.kind = GeomType::Sphere;
    cg.size[0] = 0.1;
    cb.add_geom(cg);
    child.world.add_body(cb);
    assert!(
        attach_spec(&mut parent, "world", None, &child, "sub_", "").is_err(),
        "Conflict::Error rejects mismatched timestep"
    );
    parent.compiler.conflict = Conflict::Merge;
    attach_spec(&mut parent, "world", None, &child, "sub_", "").expect("Conflict::Merge succeeds");
    assert_real_close(
        "merged timestep",
        parent.option.timestep,
        f64_to_real(0.004),
        1e-12,
    );
    let m_att = compile_spec(&parent, None).expect("compile attached");
    assert_eq!(m_att.name2id(ObjType::Body, "sub_leaf"), Some(1));
}

#[test]
fn phase6b_safety_divergences_verified() {
    // 1. D-CODE-BUILT: programmatic `nuser_* < -1` returns Err instead of crashing / UB.
    for setter in [
        (|s: &mut MjSpec| s.nuser_body = -2) as fn(&mut MjSpec),
        |s: &mut MjSpec| s.nuser_jnt = -10,
        |s: &mut MjSpec| s.nuser_geom = -3,
        |s: &mut MjSpec| s.nuser_site = -4,
        |s: &mut MjSpec| s.nuser_cam = -5,
        |s: &mut MjSpec| s.nuser_tendon = -6,
        |s: &mut MjSpec| s.nuser_actuator = -7,
        |s: &mut MjSpec| s.nuser_sensor = -8,
    ] {
        let mut spec = MjSpec::new("bad_nuser");
        setter(&mut spec);
        assert!(
            compile_spec(&spec, None).is_err(),
            "D-CODE-BUILT must reject nuser_* < -1"
        );
    }

    // 2. D-TREE-DEPTH: deep kinematic chain (> 1024) returns Err cleanly without stack overflow
    //    on construction, cloning, compilation, or drop.
    {
        let mut deep = MjSpec::new("deep");
        let mut leaf = BodySpec::new("leaf");
        for i in 0..1030 {
            let mut next = BodySpec::new(format!("b{i}"));
            next.add_body(leaf);
            leaf = next;
        }
        deep.world.add_body(leaf);
        let cloned = deep.clone();
        assert!(
            compile_spec(&cloned, None).is_err(),
            "D-TREE-DEPTH must reject chains deeper than 1024"
        );
    }

    // 3. D-HISTORY-SIZE: 64-bit checked history size prevents 32-bit overflow in HistorySize and
    //    cumulative nhistory > i32::MAX.
    let big_hist = history_buffer_size(1 << 24, 128)
        .expect("64-bit usize arithmetic does not wrap for nsample=2^24, dim=128");
    assert!(
        big_hist > i64::from(i32::MAX),
        "D-HISTORY-SIZE must detect size {big_hist} exceeding i32::MAX"
    );
    assert!(
        history_buffer_size(i32::MAX, usize::MAX).is_none(),
        "D-HISTORY-SIZE checked 64-bit overflow returns None"
    );
    {
        let mut ovf = MjSpec::new("hist_ovf");
        let mut s = SensorSpec::default();
        s.name = "big_user".to_owned();
        s.kind = SensorType::User;
        s.dim = 128;
        s.nsample = 1 << 24;
        ovf.sensors.push(s);
        assert!(
            compile_spec(&ovf, None).is_err(),
            "D-HISTORY-SIZE rejects sensor history overflowing i32"
        );
    }

    // 4. Blank active plugin instance returns Err cleanly (no null deref).
    {
        let mut bp = MjSpec::new("blank_plugin");
        let mut b = BodySpec::new("b");
        b.plugin.active = true;
        bp.world.add_body(b);
        assert!(
            compile_spec(&bp, None).is_err(),
            "blank active plugin must return Err"
        );
    }
}

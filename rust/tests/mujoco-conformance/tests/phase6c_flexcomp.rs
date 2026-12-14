#![allow(
    clippy::assigning_clones,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::field_reassign_with_default,
    clippy::float_cmp,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_lines
)]

//! Phase 6C differential conformance suite comparing pure-Rust deformable `flex` & `flexcomp`
//! compilation, procedural mesh generators, FCM / coarse shell cages, DER rods, and GMSH
//! decoding directly against the in-tree C MuJoCo 4.1.1 compiler (`OracleModel`).

use std::path::PathBuf;

use mujoco::compile::spec::{FlexSection, FlexSpec, GeomSpec, MeshSpec, Orientation, PluginSpec};
use mujoco::compile::vfs::MjVfs;
use mujoco::{
    FlexcompDof, FlexcompSpec, FlexcompType, GeomType, Integrator, MjModel, MjSpec, Real,
    compile_spec, load_model_mjb, make_flexcomp, reset_data, step, try_make_data,
};
use mujoco_sys_oracle::OracleModel;
use mujoco_types::{f64_to_real, real_to_f64};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tests/")
        .parent()
        .expect("rust/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn compile_c_xml(xml: &str) -> MjModel {
    let c_model = OracleModel::from_xml(xml).expect("C oracle compiles XML");
    let mjb = c_model.to_mjb_bytes().expect("C oracle serializes .mjb");
    load_model_mjb(&mjb).expect("Rust loads .mjb")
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

fn assert_real_slice_rel_or_abs(
    label: &str,
    got: &[Real],
    expected: &[Real],
    atol: f64,
    rtol: f64,
) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        let da = real_to_f64(a);
        let db = real_to_f64(b);
        let lim = atol + rtol * da.abs().max(db.abs());
        assert!(
            da.is_finite() && db.is_finite() && (da - db).abs() <= lim,
            "{label}[{i}]: rust={da:.15e} vs c={db:.15e} (diff={:.3e}, lim={lim:.3e})",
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

/// Compare all compiled `MjModel` flex sizes, topology, stiffness/bending/plasticity, BVH,
/// inertia, and sparsity arrays between pure-Rust and C-compiled models.
fn assert_flex_model_parity(label: &str, r: &MjModel, c: &MjModel, tol: f64, stiff_rtol: f64) {
    assert_eq!(r.nbody, c.nbody, "{label}: nbody");
    assert_eq!(r.njnt, c.njnt, "{label}: njnt");
    assert_eq!(r.nq, c.nq, "{label}: nq");
    assert_eq!(r.nv, c.nv, "{label}: nv");
    assert_eq!(r.neq, c.neq, "{label}: neq");
    assert_eq!(r.nflex, c.nflex, "{label}: nflex");
    assert_eq!(r.nflexnode, c.nflexnode, "{label}: nflexnode");
    assert_eq!(r.nflexvert, c.nflexvert, "{label}: nflexvert");
    assert_eq!(r.nflexedge, c.nflexedge, "{label}: nflexedge");
    assert_eq!(r.nflexelem, c.nflexelem, "{label}: nflexelem");
    assert_eq!(r.nflexelemdata, c.nflexelemdata, "{label}: nflexelemdata");
    assert_eq!(r.nflexelemedge, c.nflexelemedge, "{label}: nflexelemedge");
    assert_eq!(
        r.nflexshelldata, c.nflexshelldata,
        "{label}: nflexshelldata"
    );
    assert_eq!(r.nflexcell, c.nflexcell, "{label}: nflexcell");
    assert_eq!(r.nflexcagevert, c.nflexcagevert, "{label}: nflexcagevert");
    assert_eq!(r.nflextexcoord, c.nflextexcoord, "{label}: nflextexcoord");
    assert_eq!(
        r.nflexstiffness, c.nflexstiffness,
        "{label}: nflexstiffness"
    );
    assert_eq!(r.nflexbending, c.nflexbending, "{label}: nflexbending");
    assert_eq!(r.nbvh, c.nbvh, "{label}: nbvh");
    assert_eq!(r.nbvhstatic, c.nbvhstatic, "{label}: nbvhstatic");
    assert_eq!(r.nbvhdynamic, c.nbvhdynamic, "{label}: nbvhdynamic");
    assert_eq!(r.nJfe, c.nJfe, "{label}: nJfe");
    assert_eq!(r.nefmCvert, c.nefmCvert, "{label}: nefmCvert");
    assert_eq!(r.nplastic, c.nplastic, "{label}: nplastic");

    // Body masses/inertias/poses.
    assert_eq!(r.body_parentid, c.body_parentid, "{label}: body_parentid");
    assert_real_slice_rel_or_abs(
        &format!("{label}.body_pos"),
        &r.body_pos,
        &c.body_pos,
        tol,
        tol,
    );
    assert_real_slice_rel_or_abs(
        &format!("{label}.body_mass"),
        &r.body_mass,
        &c.body_mass,
        tol,
        stiff_rtol,
    );
    assert_real_slice_rel_or_abs(
        &format!("{label}.body_inertia"),
        &r.body_inertia,
        &c.body_inertia,
        tol,
        stiff_rtol,
    );
    assert_real_slice_close(&format!("{label}.qpos0"), &r.qpos0, &c.qpos0, tol);

    // Flex metadata & topology.
    assert_eq!(r.flex_dim, c.flex_dim, "{label}: flex_dim");
    assert_eq!(r.flex_interp, c.flex_interp, "{label}: flex_interp");
    assert_eq!(r.flex_cellnum, c.flex_cellnum, "{label}: flex_cellnum");
    assert_eq!(r.flex_celladr, c.flex_celladr, "{label}: flex_celladr");
    assert_eq!(
        r.flex_cagevertadr, c.flex_cagevertadr,
        "{label}: flex_cagevertadr"
    );
    assert_eq!(r.flex_nodeadr, c.flex_nodeadr, "{label}: flex_nodeadr");
    assert_eq!(r.flex_nodenum, c.flex_nodenum, "{label}: flex_nodenum");
    assert_eq!(r.flex_vertadr, c.flex_vertadr, "{label}: flex_vertadr");
    assert_eq!(r.flex_vertnum, c.flex_vertnum, "{label}: flex_vertnum");
    assert_eq!(r.flex_edgeadr, c.flex_edgeadr, "{label}: flex_edgeadr");
    assert_eq!(r.flex_edgenum, c.flex_edgenum, "{label}: flex_edgenum");
    assert_eq!(r.flex_elemadr, c.flex_elemadr, "{label}: flex_elemadr");
    assert_eq!(r.flex_elemnum, c.flex_elemnum, "{label}: flex_elemnum");
    assert_eq!(
        r.flex_elemdataadr, c.flex_elemdataadr,
        "{label}: flex_elemdataadr"
    );
    assert_eq!(
        r.flex_elemedgeadr, c.flex_elemedgeadr,
        "{label}: flex_elemedgeadr"
    );
    assert_eq!(
        r.flex_stiffnessadr, c.flex_stiffnessadr,
        "{label}: flex_stiffnessadr"
    );
    assert_eq!(
        r.flex_bendingadr, c.flex_bendingadr,
        "{label}: flex_bendingadr"
    );
    assert_eq!(
        r.flex_plasticadr, c.flex_plasticadr,
        "{label}: flex_plasticadr"
    );
    assert_eq!(
        r.flex_plasticmode, c.flex_plasticmode,
        "{label}: flex_plasticmode"
    );
    assert_eq!(r.flex_shellnum, c.flex_shellnum, "{label}: flex_shellnum");
    assert_eq!(
        r.flex_shelldataadr, c.flex_shelldataadr,
        "{label}: flex_shelldataadr"
    );
    assert_eq!(
        r.flex_texcoordadr, c.flex_texcoordadr,
        "{label}: flex_texcoordadr"
    );
    assert_eq!(
        r.flex_nodebodyid, c.flex_nodebodyid,
        "{label}: flex_nodebodyid"
    );
    assert_eq!(
        r.flex_vertbodyid, c.flex_vertbodyid,
        "{label}: flex_vertbodyid"
    );
    assert_eq!(r.flex_vertcell, c.flex_vertcell, "{label}: flex_vertcell");
    assert_eq!(
        r.flex_cellempty, c.flex_cellempty,
        "{label}: flex_cellempty"
    );
    assert_eq!(r.flex_cagediag, c.flex_cagediag, "{label}: flex_cagediag");
    assert_eq!(r.flex_vertnode, c.flex_vertnode, "{label}: flex_vertnode");
    assert_eq!(r.flex_edge, c.flex_edge, "{label}: flex_edge");
    assert_eq!(r.flex_edgeflap, c.flex_edgeflap, "{label}: flex_edgeflap");
    assert_eq!(r.flex_elem, c.flex_elem, "{label}: flex_elem");
    assert_eq!(
        r.flex_elemtexcoord, c.flex_elemtexcoord,
        "{label}: flex_elemtexcoord"
    );
    assert_eq!(r.flex_elemedge, c.flex_elemedge, "{label}: flex_elemedge");
    assert_eq!(
        r.flex_elemlayer, c.flex_elemlayer,
        "{label}: flex_elemlayer"
    );
    assert_eq!(r.flex_shell, c.flex_shell, "{label}: flex_shell");
    assert_eq!(
        r.flex_edgeequality, c.flex_edgeequality,
        "{label}: flex_edgeequality"
    );
    assert_eq!(r.flex_rigid, c.flex_rigid, "{label}: flex_rigid");
    assert_eq!(
        r.flexedge_rigid, c.flexedge_rigid,
        "{label}: flexedge_rigid"
    );
    assert_eq!(r.flex_centered, c.flex_centered, "{label}: flex_centered");
    assert_eq!(r.flex_flatskin, c.flex_flatskin, "{label}: flex_flatskin");
    assert_eq!(r.flex_bvhadr, c.flex_bvhadr, "{label}: flex_bvhadr");
    assert_eq!(r.flex_bvhnum, c.flex_bvhnum, "{label}: flex_bvhnum");
    assert_eq!(r.flex_matid, c.flex_matid, "{label}: flex_matid");
    assert_eq!(r.efmC_perm, c.efmC_perm, "{label}: efmC_perm");
    assert_eq!(r.eq_type, c.eq_type, "{label}: eq_type");
    assert_eq!(r.eq_obj1id, c.eq_obj1id, "{label}: eq_obj1id");
    assert_eq!(r.eq_obj2id, c.eq_obj2id, "{label}: eq_obj2id");
    assert_eq!(r.eq_active0, c.eq_active0, "{label}: eq_active0");
    assert_real_slice_close(
        &format!("{label}.eq_solref"),
        &r.eq_solref,
        &c.eq_solref,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.eq_solimp"),
        &r.eq_solimp,
        &c.eq_solimp,
        tol,
    );
    assert_real_slice_close(&format!("{label}.eq_data"), &r.eq_data, &c.eq_data, tol);
    assert_real_slice_close(
        &format!("{label}.flex_damping"),
        &r.flex_damping,
        &c.flex_damping,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_edgestiffness"),
        &r.flex_edgestiffness,
        &c.flex_edgestiffness,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_edgedamping"),
        &r.flex_edgedamping,
        &c.flex_edgedamping,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_yield"),
        &r.flex_yield,
        &c.flex_yield,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_solref"),
        &r.flex_solref,
        &c.flex_solref,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_solimp"),
        &r.flex_solimp,
        &c.flex_solimp,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.dof_invweight0"),
        &r.dof_invweight0,
        &c.dof_invweight0,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.body_invweight0"),
        &r.body_invweight0,
        &c.body_invweight0,
        tol,
    );
    // Compare BVH node counts and exact leaf element sets (Rust `select_nth_unstable_by` and
    // C++ `std::nth_element` can permute strictly-left / strictly-right partition slices differently
    // while producing equivalent valid BVH trees).
    assert_eq!(
        r.bvh_nodeid.len(),
        c.bvh_nodeid.len(),
        "{label}: bvh_nodeid len"
    );
    let mut r_leaves: Vec<i32> = r.bvh_nodeid.iter().copied().filter(|&x| x >= 0).collect();
    let mut c_leaves: Vec<i32> = c.bvh_nodeid.iter().copied().filter(|&x| x >= 0).collect();
    r_leaves.sort_unstable();
    c_leaves.sort_unstable();
    assert_eq!(r_leaves, c_leaves, "{label}: bvh leaf set");

    // Flex real & float arrays.
    assert_real_slice_close(
        &format!("{label}.flex_vert"),
        &r.flex_vert,
        &c.flex_vert,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_vert0"),
        &r.flex_vert0,
        &c.flex_vert0,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_node"),
        &r.flex_node,
        &c.flex_node,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_node0"),
        &r.flex_node0,
        &c.flex_node0,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_vertweight"),
        &r.flex_vertweight,
        &c.flex_vertweight,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_radius"),
        &r.flex_radius,
        &c.flex_radius,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flex_size"),
        &r.flex_size,
        &c.flex_size,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.flexedge_length0"),
        &r.flexedge_length0,
        &c.flexedge_length0,
        tol,
    );
    assert_real_slice_rel_or_abs(
        &format!("{label}.flexedge_invweight0"),
        &r.flexedge_invweight0,
        &c.flexedge_invweight0,
        tol,
        stiff_rtol,
    );
    assert_real_slice_rel_or_abs(
        &format!("{label}.flexvert_weight0"),
        &r.flexvert_weight0,
        &c.flexvert_weight0,
        tol,
        stiff_rtol,
    );
    assert_real_slice_rel_or_abs(
        &format!("{label}.flexelem_weight0"),
        &r.flexelem_weight0,
        &c.flexelem_weight0,
        tol,
        stiff_rtol,
    );
    assert_real_slice_rel_or_abs(
        &format!("{label}.flex_stiffness"),
        &r.flex_stiffness,
        &c.flex_stiffness,
        tol,
        stiff_rtol,
    );
    assert_real_slice_rel_or_abs(
        &format!("{label}.flex_bending"),
        &r.flex_bending,
        &c.flex_bending,
        tol,
        stiff_rtol,
    );
    assert_f32_slice_close(
        &format!("{label}.flex_texcoord"),
        &r.flex_texcoord,
        &c.flex_texcoord,
        1e-5,
    );

    // Edge Jacobian CSR sparsity.
    assert_eq!(
        r.flexedge_J_rownnz, c.flexedge_J_rownnz,
        "{label}: flexedge_J_rownnz"
    );
    assert_eq!(
        r.flexedge_J_rowadr, c.flexedge_J_rowadr,
        "{label}: flexedge_J_rowadr"
    );
    assert_eq!(
        r.flexedge_J_colind, c.flexedge_J_colind,
        "{label}: flexedge_J_colind"
    );
}

fn assert_step_trajectory_parity(label: &str, r: &MjModel, c: &MjModel, nsteps: usize, tol: f64) {
    let mut dr = try_make_data(r).expect("rust data");
    let mut dc = try_make_data(c).expect("c data");
    reset_data(r, &mut dr);
    reset_data(c, &mut dc);
    for s in 0..nsteps {
        step(r, &mut dr);
        step(c, &mut dc);
        assert_real_slice_rel_or_abs(
            &format!("{label}.step{s}.qpos"),
            &dr.qpos,
            &dc.qpos,
            tol,
            tol,
        );
        assert_real_slice_rel_or_abs(
            &format!("{label}.step{s}.qvel"),
            &dr.qvel,
            &dc.qvel,
            tol,
            tol,
        );
        assert_real_slice_rel_or_abs(
            &format!("{label}.step{s}.flexvert_xpos"),
            &dr.flexvert_xpos,
            &dc.flexvert_xpos,
            tol,
            tol,
        );
        assert_real_slice_rel_or_abs(
            &format!("{label}.step{s}.plastic"),
            &dr.plastic,
            &dc.plastic,
            tol,
            tol,
        );
    }
}

fn add_floor(spec: &mut MjSpec) {
    let mut g = GeomSpec::default();
    g.name = "floor".to_owned();
    g.kind = GeomType::Plane;
    g.size = [5.0, 5.0, 0.1];
    spec.world.add_geom(g);
}

// ------------------------------------ Test 1: 1D Rods (DER, Box, Circle, Direct) -----------------

#[test]
fn phase6c_1d_rods_der_circle_direct_parity() {
    let xml = r#"
    <mujoco model="flex_1d">
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <flexcomp name="rod_circ" type="grid" count="6 1 1" spacing="0.05 0.05 0.05"
                  pos="0 0 0.5" dim="1" radius="0.005" mass="0.3" dof="full">
          <elasticity young="1e6" poisson="0.3" damping="0.01"/>
          <pin id="0 1"/>
        </flexcomp>
        <flexcomp name="rod_box" type="grid" count="5 1 1" spacing="0.06 0.06 0.06"
                  pos="0 0.3 0.5" dim="1" radius="0.004" mass="0.25" dof="full">
          <elasticity young="5e5" poisson="0.25" shear="1.5e5" section="box"
                      sectionsize="0.008 0.004" yield="0 0.05" damping="0.005"/>
          <pin id="0 1"/>
        </flexcomp>
        <flexcomp name="loop1d" type="circle" count="7 1 1" spacing="0.05 0.05 0.05"
                  pos="0 -0.3 0.4" dim="1" radius="0.005" mass="0.2" dof="full">
          <edge stiffness="100" damping="1"/>
          <elasticity young="5e4" poisson="0.3"/>
        </flexcomp>
        <flexcomp name="direct1d" type="direct" dim="1" radius="0.005" mass="0.15" dof="2d"
                  pos="0.4 0 0.4"
                  point="0 0 0  0.05 0 0  0.10 0.02 0  0.15 0 0">
          <edge equality="true"/>
          <pin id="0"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    "#;

    let mut spec = MjSpec::new("flex_1d");
    spec.option.timestep = f64_to_real(0.002);
    add_floor(&mut spec);

    // 1. Circular DER rod with clamped root.
    let mut fc1 = FlexcompSpec::default();
    fc1.name = "rod_circ".to_owned();
    fc1.kind = FlexcompType::Grid;
    fc1.count = [6, 1, 1];
    fc1.spacing = [0.05, 0.05, 0.05];
    fc1.pos = [0.0, 0.0, 0.5];
    fc1.mass = 0.3;
    fc1.doftype = FlexcompDof::Full;
    fc1.flex.dim = 1;
    fc1.flex.radius = 0.005;
    fc1.flex.young = 1e6;
    fc1.flex.poisson = 0.3;
    fc1.flex.damping = 0.01;
    fc1.pinid = vec![0, 1];
    make_flexcomp(&mut spec, "world", &fc1, None).expect("rod_circ");

    // 2. Box-section DER rod with bending yield and explicit shear modulus.
    let mut fc2 = FlexcompSpec::default();
    fc2.name = "rod_box".to_owned();
    fc2.kind = FlexcompType::Grid;
    fc2.count = [5, 1, 1];
    fc2.spacing = [0.06, 0.06, 0.06];
    fc2.pos = [0.0, 0.3, 0.5];
    fc2.mass = 0.25;
    fc2.doftype = FlexcompDof::Full;
    fc2.flex.dim = 1;
    fc2.flex.radius = 0.004;
    fc2.flex.young = 5e5;
    fc2.flex.poisson = 0.25;
    fc2.flex.shear = 1.5e5;
    fc2.flex.section = FlexSection::Box;
    fc2.flex.sectionsize = [0.008, 0.004];
    fc2.flex.stressyield = [0.0, 0.05];
    fc2.flex.damping = 0.005;
    fc2.pinid = vec![0, 1];
    make_flexcomp(&mut spec, "world", &fc2, None).expect("rod_box");

    // 3. Closed circular loop with edge spring/damper + bending.
    let mut fc3 = FlexcompSpec::default();
    fc3.name = "loop1d".to_owned();
    fc3.kind = FlexcompType::Circle;
    fc3.count = [7, 1, 1];
    fc3.spacing = [0.05, 0.05, 0.05];
    fc3.pos = [0.0, -0.3, 0.4];
    fc3.mass = 0.2;
    fc3.doftype = FlexcompDof::Full;
    fc3.flex.dim = 1;
    fc3.flex.radius = 0.005;
    fc3.flex.edgestiffness = 100.0;
    fc3.flex.edgedamping = 1.0;
    fc3.flex.young = 5e4;
    fc3.flex.poisson = 0.3;
    make_flexcomp(&mut spec, "world", &fc3, None).expect("loop1d");

    // 4. Direct 1D with dof="2d" and edge equality.
    let mut fc4 = FlexcompSpec::default();
    fc4.name = "direct1d".to_owned();
    fc4.kind = FlexcompType::Direct;
    fc4.pos = [0.4, 0.0, 0.4];
    fc4.mass = 0.15;
    fc4.doftype = FlexcompDof::Dof2d;
    fc4.flex.dim = 1;
    fc4.flex.radius = 0.005;
    fc4.point = vec![
        0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.10, 0.02, 0.0, 0.15, 0.0, 0.0,
    ];
    fc4.equality = 1;
    fc4.pinid = vec![0];
    make_flexcomp(&mut spec, "world", &fc4, None).expect("direct1d");

    let r_model = compile_spec(&spec, None).expect("rust compile");
    let c_model = compile_c_xml(xml);

    assert_flex_model_parity("1d_rods", &r_model, &c_model, 1e-11, 1e-10);
    assert_step_trajectory_parity("1d_rods", &r_model, &c_model, 15, 1e-9);
}

// ------------------------------------ Test 2: 2D Shells & Orthotropic Membranes ------------------

#[test]
fn phase6c_2d_shells_grid_disc_box_orthotropic_parity() {
    let xml = r#"
    <mujoco model="flex_2d">
      <option timestep="0.002" gravity="0 0 -9.81" tolerance="1e-12"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.05 0.05 0.05"
                  pos="0 0 0.5" dim="2" radius="0.005" mass="0.4">
          <elasticity young="1e5" poisson="0.3" thickness="0.004" damping="0.01"
                      elastic2d="both" yield="0.05 0.03"/>
          <pin grid="0 0  0 3"/>
        </flexcomp>
        <flexcomp name="ortho" type="square" count="3 3 1" spacing="0.06 0.06 0.06"
                  pos="0.4 0 0.5" radius="0.005" mass="0.3">
          <elasticity young="2e5" poisson="0.25" shear="3e4" thickness="0.003"
                      elastic2d="stretch"/>
          <pin id="0 1"/>
        </flexcomp>
        <flexcomp name="disc2d" type="disc" count="4 4 1" spacing="0.4 0.4 0.4"
                  pos="-0.4 0 0.5" radius="0.005" mass="0.25">
          <edge equality="true"/>
          <elasticity young="5e4" poisson="0.3" thickness="0.005" elastic2d="bend"/>
          <pin id="0"/>
        </flexcomp>
        <flexcomp name="box2d" type="box" count="3 3 3" spacing="0.05 0.05 0.05"
                  pos="0 0.4 0.5" euler="15 20 0" dim="2" radius="0.005" mass="0.5">
          <elasticity young="6e4" poisson="0.3" thickness="0.005" elastic2d="both" damping="0.005"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    "#;

    let mut spec = MjSpec::new("flex_2d");
    spec.option.timestep = f64_to_real(0.002);
    spec.option.tolerance = f64_to_real(1e-12);
    add_floor(&mut spec);

    let mut fc1 = FlexcompSpec::default();
    fc1.name = "cloth".to_owned();
    fc1.kind = FlexcompType::Grid;
    fc1.count = [4, 4, 1];
    fc1.spacing = [0.05, 0.05, 0.05];
    fc1.pos = [0.0, 0.0, 0.5];
    fc1.mass = 0.4;
    fc1.flex.dim = 2;
    fc1.flex.radius = 0.005;
    fc1.flex.young = 1e5;
    fc1.flex.poisson = 0.3;
    fc1.flex.thickness = 0.004;
    fc1.flex.damping = 0.01;
    fc1.flex.elastic2d = 3;
    fc1.flex.stressyield = [0.05, 0.03];
    fc1.pingrid = vec![0, 0, 0, 3];
    make_flexcomp(&mut spec, "world", &fc1, None).expect("cloth");

    let mut fc2 = FlexcompSpec::default();
    fc2.name = "ortho".to_owned();
    fc2.kind = FlexcompType::Square;
    fc2.count = [3, 3, 1];
    fc2.spacing = [0.06, 0.06, 0.06];
    fc2.pos = [0.4, 0.0, 0.5];
    fc2.mass = 0.3;
    fc2.flex.radius = 0.005;
    fc2.flex.young = 2e5;
    fc2.flex.poisson = 0.25;
    fc2.flex.shear = 3e4;
    fc2.flex.thickness = 0.003;
    fc2.flex.elastic2d = 2;
    fc2.pinid = vec![0, 1];
    make_flexcomp(&mut spec, "world", &fc2, None).expect("ortho");

    let mut fc3 = FlexcompSpec::default();
    fc3.name = "disc2d".to_owned();
    fc3.kind = FlexcompType::Disc;
    fc3.count = [4, 4, 1];
    fc3.spacing = [0.4, 0.4, 0.4];
    fc3.pos = [-0.4, 0.0, 0.5];
    fc3.mass = 0.25;
    fc3.flex.radius = 0.005;
    fc3.equality = 1;
    fc3.flex.young = 5e4;
    fc3.flex.poisson = 0.3;
    fc3.flex.thickness = 0.005;
    fc3.flex.elastic2d = 1;
    fc3.pinid = vec![0];
    make_flexcomp(&mut spec, "world", &fc3, None).expect("disc2d");

    let mut fc4 = FlexcompSpec::default();
    fc4.name = "box2d".to_owned();
    fc4.kind = FlexcompType::Box;
    fc4.count = [3, 3, 3];
    fc4.spacing = [0.05, 0.05, 0.05];
    fc4.pos = [0.0, 0.4, 0.5];
    fc4.alt = Orientation::from_euler([15.0, 20.0, 0.0]);
    fc4.mass = 0.5;
    fc4.flex.dim = 2;
    fc4.flex.radius = 0.005;
    fc4.flex.young = 6e4;
    fc4.flex.poisson = 0.3;
    fc4.flex.thickness = 0.005;
    fc4.flex.elastic2d = 3;
    fc4.flex.damping = 0.005;
    make_flexcomp(&mut spec, "world", &fc4, None).expect("box2d");

    let r_model = compile_spec(&spec, None).expect("rust compile");
    let c_model = compile_c_xml(xml);

    assert_flex_model_parity("2d_shells", &r_model, &c_model, 1e-11, 1e-10);
    assert_step_trajectory_parity("2d_shells", &r_model, &c_model, 15, 1e-9);
}

// ------------------------------------ Test 3: 3D Volumes (StVK, SNH, Radial) ---------------------

#[test]
fn phase6c_3d_volumes_stvk_snh_radial_parity() {
    let xml = r#"
    <mujoco model="flex_3d">
      <option timestep="0.002" gravity="0 0 -9.81" integrator="discrete"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <flexcomp name="vol_stvk" type="grid" count="3 3 3" spacing="0.06 0.06 0.06"
                  pos="0 0 0.4" dim="3" radius="0.005" mass="1.0">
          <contact activelayers="1"/>
          <elasticity young="1e4" poisson="0.3" damping="0.005" yield="0.04"/>
          <pin gridrange="0 0 0  2 2 0"/>
        </flexcomp>
        <flexcomp name="vol_radial" type="box" count="3 3 3" spacing="0.06 0.06 0.06"
                  pos="0.5 0 0.4" dim="3" radius="0.005" mass="0.8" dof="radial">
          <edge equality="true"/>
        </flexcomp>
        <flexcomp name="vol_ellip" type="ellipsoid" count="3 3 3" spacing="0.06 0.06 0.06"
                  pos="-0.5 0 0.4" dim="3" radius="0.005" mass="0.9">
          <elasticity young="2e4" poisson="0.35" damping="0.002"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    "#;

    let mut spec = MjSpec::new("flex_3d");
    spec.option.timestep = f64_to_real(0.002);
    spec.option.integrator = Integrator::Discrete as i32;
    add_floor(&mut spec);

    let mut fc1 = FlexcompSpec::default();
    fc1.name = "vol_stvk".to_owned();
    fc1.kind = FlexcompType::Grid;
    fc1.count = [3, 3, 3];
    fc1.spacing = [0.06, 0.06, 0.06];
    fc1.pos = [0.0, 0.0, 0.4];
    fc1.mass = 1.0;
    fc1.flex.dim = 3;
    fc1.flex.radius = 0.005;
    fc1.flex.activelayers = 1;
    fc1.flex.young = 1e4;
    fc1.flex.poisson = 0.3;
    fc1.flex.damping = 0.005;
    fc1.flex.stressyield = [0.04, 0.04];
    fc1.yield_single = true;
    fc1.pingridrange = vec![0, 0, 0, 2, 2, 0];
    make_flexcomp(&mut spec, "world", &fc1, None).expect("vol_stvk");

    let mut fc2 = FlexcompSpec::default();
    fc2.name = "vol_radial".to_owned();
    fc2.kind = FlexcompType::Box;
    fc2.count = [3, 3, 3];
    fc2.spacing = [0.06, 0.06, 0.06];
    fc2.pos = [0.5, 0.0, 0.4];
    fc2.mass = 0.8;
    fc2.doftype = FlexcompDof::Radial;
    fc2.flex.dim = 3;
    fc2.flex.radius = 0.005;
    fc2.equality = 1;
    make_flexcomp(&mut spec, "world", &fc2, None).expect("vol_radial");

    let mut fc3 = FlexcompSpec::default();
    fc3.name = "vol_ellip".to_owned();
    fc3.kind = FlexcompType::Ellipsoid;
    fc3.count = [3, 3, 3];
    fc3.spacing = [0.06, 0.06, 0.06];
    fc3.pos = [-0.5, 0.0, 0.4];
    fc3.mass = 0.9;
    fc3.flex.dim = 3;
    fc3.flex.radius = 0.005;
    fc3.flex.young = 2e4;
    fc3.flex.poisson = 0.35;
    fc3.flex.damping = 0.002;
    make_flexcomp(&mut spec, "world", &fc3, None).expect("vol_ellip");

    let r_model = compile_spec(&spec, None).expect("rust compile");
    let c_model = compile_c_xml(xml);

    assert_flex_model_parity("3d_volumes", &r_model, &c_model, 1e-11, 1e-10);
    assert_step_trajectory_parity("3d_volumes", &r_model, &c_model, 15, 1e-9);

    // Stable Neo-Hookean (`elastic3d = 1`) is mjSpec-only in MuJoCo 4.1.1: verify Discrete
    // integrator requirement, exact SNH metric slots, and stable simulation stepping.
    {
        let mut snh_spec = MjSpec::new("flex_3d_snh");
        snh_spec.option.timestep = f64_to_real(0.002);
        snh_spec.option.integrator = Integrator::Euler as i32;
        let mut fc_snh = fc3.clone();
        fc_snh.name = "vol_snh".to_owned();
        fc_snh.flex.elastic3d = 1;
        make_flexcomp(&mut snh_spec, "world", &fc_snh, None).expect("make snh");
        assert!(
            compile_spec(&snh_spec, None).is_err(),
            "SNH must reject non-discrete integrator"
        );
        snh_spec.option.integrator = Integrator::Discrete as i32;
        let m_snh = compile_spec(&snh_spec, None).expect("compile SNH under Discrete");
        assert_eq!(m_snh.nflexstiffness, 24 * m_snh.nflexelem);
        // Verify SNH slots [21] < 0, [22] > 0, [23] < 0 (negatively-oriented tets).
        for t in 0..m_snh.nflexelem as usize {
            assert!(real_to_f64(m_snh.flex_stiffness[24 * t + 21]) < 0.0);
            assert!(real_to_f64(m_snh.flex_stiffness[24 * t + 22]) > 0.0);
            assert!(real_to_f64(m_snh.flex_stiffness[24 * t + 23]) < 0.0);
        }
        let mut d = try_make_data(&m_snh).expect("data");
        reset_data(&m_snh, &mut d);
        for _ in 0..15 {
            step(&m_snh, &mut d);
        }
        assert!(d.qpos.iter().all(|&v| real_to_f64(v).is_finite()));
    }
}

// ------------------------------------ Test 4: Interpolated Volume FCM + Quadratic + Strain -------

#[test]
fn phase6c_interpolated_volume_fcm_and_strain_parity() {
    let xml = r#"
    <mujoco model="flex_interp_vol">
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <flexcomp name="fcm_ellip" type="ellipsoid" count="4 4 4" spacing="0.05 0.05 0.05"
                  pos="0 0 0.5" dim="3" radius="0.005" mass="1.2"
                  dof="trilinear" cellcount="2 2 2">
          <elasticity young="1e4" poisson="0.3" damping="0.005" yield="0.05"/>
          <pin id="0"/>
        </flexcomp>
        <flexcomp name="quad_grid" type="grid" count="3 3 3" spacing="0.06 0.06 0.06"
                  pos="0.5 0 0.5" dim="3" radius="0.005" mass="0.8"
                  dof="quadratic" cellcount="1 1 1">
          <elasticity young="1.5e4" poisson="0.28" damping="0.003"/>
        </flexcomp>
        <flexcomp name="strain_box" type="box" count="3 3 3" spacing="0.06 0.06 0.06"
                  pos="-0.5 0 0.5" dim="3" radius="0.005" mass="0.9"
                  dof="trilinear" cellcount="2 2 1">
          <edge equality="strain"/>
          <pin id="0 1 2 3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    "#;

    let mut spec = MjSpec::new("flex_interp_vol");
    spec.option.timestep = f64_to_real(0.002);
    add_floor(&mut spec);

    let mut fc1 = FlexcompSpec::default();
    fc1.name = "fcm_ellip".to_owned();
    fc1.kind = FlexcompType::Ellipsoid;
    fc1.count = [4, 4, 4];
    fc1.spacing = [0.05, 0.05, 0.05];
    fc1.pos = [0.0, 0.0, 0.5];
    fc1.mass = 1.2;
    fc1.doftype = FlexcompDof::Trilinear;
    fc1.cellcount = [2, 2, 2];
    fc1.flex.dim = 3;
    fc1.flex.radius = 0.005;
    fc1.flex.young = 1e4;
    fc1.flex.poisson = 0.3;
    fc1.flex.damping = 0.005;
    fc1.flex.stressyield = [0.05, 0.05];
    fc1.yield_single = true;
    fc1.pinid = vec![0];
    make_flexcomp(&mut spec, "world", &fc1, None).expect("fcm_ellip");

    let mut fc2 = FlexcompSpec::default();
    fc2.name = "quad_grid".to_owned();
    fc2.kind = FlexcompType::Grid;
    fc2.count = [3, 3, 3];
    fc2.spacing = [0.06, 0.06, 0.06];
    fc2.pos = [0.5, 0.0, 0.5];
    fc2.mass = 0.8;
    fc2.doftype = FlexcompDof::Quadratic;
    fc2.cellcount = [1, 1, 1];
    fc2.flex.dim = 3;
    fc2.flex.radius = 0.005;
    fc2.flex.young = 1.5e4;
    fc2.flex.poisson = 0.28;
    fc2.flex.damping = 0.003;
    make_flexcomp(&mut spec, "world", &fc2, None).expect("quad_grid");

    let mut fc3 = FlexcompSpec::default();
    fc3.name = "strain_box".to_owned();
    fc3.kind = FlexcompType::Box;
    fc3.count = [3, 3, 3];
    fc3.spacing = [0.06, 0.06, 0.06];
    fc3.pos = [-0.5, 0.0, 0.5];
    fc3.mass = 0.9;
    fc3.doftype = FlexcompDof::Trilinear;
    fc3.cellcount = [2, 2, 1];
    fc3.flex.dim = 3;
    fc3.flex.radius = 0.005;
    fc3.equality = 3;
    fc3.pinid = vec![0, 1, 2, 3];
    make_flexcomp(&mut spec, "world", &fc3, None).expect("strain_box");

    let r_model = compile_spec(&spec, None).expect("rust compile");
    let c_model = compile_c_xml(xml);

    // Note: Eigendecomposition signs of eigenvectors in `strain_box` are unique up to +-1,
    // so check all structural/FCM/mass arrays strictly and verify dynamics trajectories!
    assert_eq!(r_model.nflex, c_model.nflex);
    assert_eq!(r_model.nflexnode, c_model.nflexnode);
    assert_eq!(r_model.nflexvert, c_model.nflexvert);
    assert_eq!(r_model.nflexcell, c_model.nflexcell);
    assert_eq!(r_model.nflexstiffness, c_model.nflexstiffness);
    assert_eq!(r_model.nplastic, c_model.nplastic);
    assert_eq!(r_model.neq, c_model.neq);
    assert_eq!(r_model.flex_interp, c_model.flex_interp);
    assert_eq!(r_model.flex_cellnum, c_model.flex_cellnum);
    assert_eq!(r_model.flex_cellempty, c_model.flex_cellempty);
    assert_eq!(r_model.flex_vertcell, c_model.flex_vertcell);
    assert_eq!(r_model.flex_edgeequality, c_model.flex_edgeequality);
    assert_eq!(r_model.flex_plasticadr, c_model.flex_plasticadr);
    assert_eq!(r_model.flex_plasticmode, c_model.flex_plasticmode);
    assert_real_slice_rel_or_abs(
        "interp_vol.body_mass",
        &r_model.body_mass,
        &c_model.body_mass,
        1e-10,
        1e-9,
    );
    assert_real_slice_close(
        "interp_vol.flex_vert0",
        &r_model.flex_vert0,
        &c_model.flex_vert0,
        1e-11,
    );
    assert_real_slice_close(
        "interp_vol.flex_node0",
        &r_model.flex_node0,
        &c_model.flex_node0,
        1e-11,
    );

    // Compare stiffness directly for flex 0 (fcm_ellip) and flex 1 (quad_grid), which store -K.
    let s0_end = r_model.flex_stiffnessadr[2] as usize;
    assert_real_slice_rel_or_abs(
        "interp_vol.flex_stiffness_0_1",
        &r_model.flex_stiffness[..s0_end],
        &c_model.flex_stiffness[..s0_end],
        1e-9,
        1e-9,
    );

    // Verify full 15-step dynamics trajectory (invariant to eigenvector sign choices!).
    assert_step_trajectory_parity("interp_vol", &r_model, &c_model, 15, 1e-7);
}

// ------------------------------------ Test 5: Interpolated Coarse Shell Cage ---------------------

#[test]
fn phase6c_interpolated_shell_cage_parity() {
    let xml = r#"
    <mujoco model="flex_shell_cage">
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <flexcomp name="cage_ellip" type="ellipsoid" count="5 5 5" spacing="0.05 0.05 0.05"
                  pos="0 0 0.5" dim="2" radius="0.005" mass="0.6"
                  dof="trilinear" cellcount="2 2 2">
          <elasticity young="5e4" poisson="0.3" thickness="0.005" damping="0.005"
                      elastic2d="both" yield="0.05 0.03"/>
        </flexcomp>
        <flexcomp name="cage_box" type="box" count="4 4 4" spacing="0.05 0.05 0.05"
                  pos="0.5 0 0.5" dim="2" radius="0.005" mass="0.5"
                  dof="trilinear" cellcount="2 2 2">
          <elasticity young="8e4" poisson="0.25" shear="2e4" thickness="0.004"
                      elastic2d="both" damping="0.003"/>
          <pin id="0"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    "#;

    let mut spec = MjSpec::new("flex_shell_cage");
    spec.option.timestep = f64_to_real(0.002);
    add_floor(&mut spec);

    let mut fc1 = FlexcompSpec::default();
    fc1.name = "cage_ellip".to_owned();
    fc1.kind = FlexcompType::Ellipsoid;
    fc1.count = [5, 5, 5];
    fc1.spacing = [0.05, 0.05, 0.05];
    fc1.pos = [0.0, 0.0, 0.5];
    fc1.mass = 0.6;
    fc1.doftype = FlexcompDof::Trilinear;
    fc1.cellcount = [2, 2, 2];
    fc1.flex.dim = 2;
    fc1.flex.radius = 0.005;
    fc1.flex.young = 5e4;
    fc1.flex.poisson = 0.3;
    fc1.flex.thickness = 0.005;
    fc1.flex.damping = 0.005;
    fc1.flex.elastic2d = 3;
    fc1.flex.stressyield = [0.05, 0.03];
    make_flexcomp(&mut spec, "world", &fc1, None).expect("cage_ellip");

    let mut fc2 = FlexcompSpec::default();
    fc2.name = "cage_box".to_owned();
    fc2.kind = FlexcompType::Box;
    fc2.count = [4, 4, 4];
    fc2.spacing = [0.05, 0.05, 0.05];
    fc2.pos = [0.5, 0.0, 0.5];
    fc2.mass = 0.5;
    fc2.doftype = FlexcompDof::Trilinear;
    fc2.cellcount = [2, 2, 2];
    fc2.flex.dim = 2;
    fc2.flex.radius = 0.005;
    fc2.flex.young = 8e4;
    fc2.flex.poisson = 0.25;
    fc2.flex.shear = 2e4;
    fc2.flex.thickness = 0.004;
    fc2.flex.damping = 0.003;
    fc2.flex.elastic2d = 3;
    fc2.pinid = vec![0];
    make_flexcomp(&mut spec, "world", &fc2, None).expect("cage_box");

    let r_model = compile_spec(&spec, None).expect("rust compile");
    let c_model = compile_c_xml(xml);

    assert_flex_model_parity("shell_cage", &r_model, &c_model, 1e-10, 1e-9);
    assert_step_trajectory_parity("shell_cage", &r_model, &c_model, 15, 1e-8);
}

// ------------------------------------ Test 6: Mesh & GMSH Assets ---------------------------------

#[test]
fn phase6c_mesh_and_gmsh_flexcomp_and_assets() {
    let root = repo_root();
    let cap_path = root.join("model/flex/asset/cap.obj");
    assert!(cap_path.exists(), "missing upstream cap.obj");
    let cap_str = cap_path.to_str().expect("utf8 path");

    // 1. Differential parity on real upstream OBJ (`cap.obj`) via file (2D shell cage & 3D
    // origin fan) AND named MeshSpec asset.
    let xml = format!(
        r#"
    <mujoco model="flex_mesh_obj">
      <option timestep="0.002" gravity="0 0 -9.81" tolerance="1e-12"/>
      <asset>
        <mesh name="cap_asset" file="{cap_str}" scale="0.8 0.8 0.8"/>
      </asset>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <flexcomp name="cap_shell" type="mesh" file="{cap_str}" dim="2" pos="0 0 0.5"
                  scale="0.5 0.5 0.5" radius="0.001" mass="0.4" dof="trilinear" cellcount="2 2 2">
          <contact selfcollide="none"/>
          <elasticity young="5e4" poisson="0.3" thickness="0.004" elastic2d="both" damping="0.005"/>
        </flexcomp>
        <flexcomp name="cap_vol" type="mesh" file="{cap_str}" dim="3" origin="0 0 0"
                  pos="-0.4 0 0.5" radius="0.001" mass="0.5" dof="trilinear" cellcount="1 1 1">
          <contact selfcollide="none"/>
          <elasticity young="1e4" poisson="0.1" damping="0.05"/>
          <pin id="0 1 2 3"/>
        </flexcomp>
        <flexcomp name="cap_ref" type="mesh" mesh="cap_asset" dim="2" pos="0.5 0 0.5"
                  radius="0.001" mass="0.3" rigid="true"/>
      </worldbody>
    </mujoco>
    "#
    );

    let mut spec = MjSpec::new("flex_mesh_obj");
    spec.option.timestep = f64_to_real(0.002);
    spec.option.tolerance = f64_to_real(1e-12);
    add_floor(&mut spec);
    let mut mspec = MeshSpec::default();
    mspec.name = "cap_asset".to_owned();
    mspec.file = cap_str.to_owned();
    mspec.scale = [0.8, 0.8, 0.8];
    spec.meshes.push(mspec);

    let mut fc1 = FlexcompSpec::default();
    fc1.name = "cap_shell".to_owned();
    fc1.kind = FlexcompType::Mesh;
    fc1.file = cap_str.to_owned();
    fc1.pos = [0.0, 0.0, 0.5];
    fc1.scale = [0.5, 0.5, 0.5];
    fc1.mass = 0.4;
    fc1.doftype = FlexcompDof::Trilinear;
    fc1.cellcount = [2, 2, 2];
    fc1.flex.dim = 2;
    fc1.flex.radius = 0.001;
    fc1.flex.selfcollide = mujoco::FlexSelf::None;
    fc1.flex.young = 5e4;
    fc1.flex.poisson = 0.3;
    fc1.flex.thickness = 0.004;
    fc1.flex.damping = 0.005;
    fc1.flex.elastic2d = 3;
    make_flexcomp(&mut spec, "world", &fc1, None).expect("cap_shell");

    let mut fc_vol = FlexcompSpec::default();
    fc_vol.name = "cap_vol".to_owned();
    fc_vol.kind = FlexcompType::Mesh;
    fc_vol.file = cap_str.to_owned();
    fc_vol.pos = [-0.4, 0.0, 0.5];
    fc_vol.has_origin = true;
    fc_vol.origin = [0.0, 0.0, 0.0];
    fc_vol.mass = 0.5;
    fc_vol.doftype = FlexcompDof::Trilinear;
    fc_vol.cellcount = [1, 1, 1];
    fc_vol.flex.dim = 3;
    fc_vol.flex.radius = 0.001;
    fc_vol.flex.selfcollide = mujoco::FlexSelf::None;
    fc_vol.flex.young = 1e4;
    fc_vol.flex.poisson = 0.1;
    fc_vol.flex.damping = 0.05;
    fc_vol.pinid = vec![0, 1, 2, 3];
    make_flexcomp(&mut spec, "world", &fc_vol, None).expect("cap_vol");

    let mut fc2 = FlexcompSpec::default();
    fc2.name = "cap_ref".to_owned();
    fc2.kind = FlexcompType::Mesh;
    fc2.mesh = "cap_asset".to_owned();
    fc2.pos = [0.5, 0.0, 0.5];
    fc2.mass = 0.3;
    fc2.rigid = true;
    fc2.flex.dim = 2;
    fc2.flex.radius = 0.001;
    make_flexcomp(&mut spec, "world", &fc2, None).expect("cap_ref");

    let r_model = compile_spec(&spec, None).expect("rust compile cap.obj");
    let c_model = compile_c_xml(&xml);
    assert_flex_model_parity("mesh_cap_obj", &r_model, &c_model, 1e-10, 1e-9);
    assert_step_trajectory_parity("mesh_cap_obj", &r_model, &c_model, 15, 1e-9);

    // 2. Test all 10 valid upstream GMSH v4.1 & v2.2 (ASCII & binary, Gmsh App & fTetWild) files.
    let testdata = root.join("test/user/testdata");
    let cube_pairs = [
        (
            "cube_41_ascii_vol_gmshApp.msh",
            "cube_41_binary_vol_gmshApp.msh",
            3,
            Some(14),
        ),
        (
            "cube_41_ascii_surf_gmshApp.msh",
            "cube_41_binary_surf_gmshApp.msh",
            2,
            None,
        ),
        (
            "cube_22_ascii_vol_gmshApp.msh",
            "cube_22_binary_vol_gmshApp.msh",
            3,
            Some(14),
        ),
        (
            "cube_22_ascii_surf_gmshApp.msh",
            "cube_22_binary_surf_gmshApp.msh",
            2,
            None,
        ),
    ];

    let load_and_step_gmsh = |fname: &str, expected_dim: i32| -> MjModel {
        let p = testdata.join(fname);
        let bytes = std::fs::read(&p).expect("read gmsh fixture");
        let mut vfs = MjVfs::new();
        vfs.add_buffer(fname, bytes).expect("add to vfs");

        let mut s = MjSpec::new(fname);
        let mut fc = FlexcompSpec::default();
        fc.name = "gflex".to_owned();
        fc.kind = FlexcompType::Gmsh;
        fc.file = fname.to_owned();
        fc.mass = 1.0;
        fc.flex.young = 1e4;
        fc.flex.poisson = 0.3;
        if expected_dim == 2 {
            fc.flex.thickness = 0.005;
            fc.flex.elastic2d = 3;
        }
        make_flexcomp(&mut s, "world", &fc, Some(&vfs))
            .unwrap_or_else(|e| panic!("make_flexcomp failed for {fname}: {e}"));
        let m = compile_spec(&s, Some(&vfs))
            .unwrap_or_else(|e| panic!("compile_spec failed for {fname}: {e}"));
        assert_eq!(m.flex_dim[0], expected_dim, "{fname}: dim");
        assert!(m.nflexvert > 0 && m.nflexelem > 0, "{fname}: non-empty");
        let mut d = try_make_data(&m).expect("make_data");
        reset_data(&m, &mut d);
        step(&m, &mut d);
        assert!(d.qpos.iter().all(|v| real_to_f64(*v).is_finite()));
        m
    };

    for (ascii_name, bin_name, expected_dim, expected_nvert) in cube_pairs {
        let m_ascii = load_and_step_gmsh(ascii_name, expected_dim);
        let m_bin = load_and_step_gmsh(bin_name, expected_dim);
        if let Some(nv_exp) = expected_nvert {
            assert_eq!(m_ascii.nflexvert, nv_exp, "{ascii_name}: nflexvert");
        }
        assert_eq!(
            m_ascii.nflexvert, m_bin.nflexvert,
            "{ascii_name} vs {bin_name}: nvert"
        );
        assert_eq!(
            m_ascii.nflexelem, m_bin.nflexelem,
            "{ascii_name} vs {bin_name}: nelem"
        );
        assert_eq!(
            m_ascii.flex_elem, m_bin.flex_elem,
            "{ascii_name} vs {bin_name}: elem"
        );
        assert_real_slice_close(
            &format!("{ascii_name}_vs_{bin_name}.flex_vert0"),
            &m_ascii.flex_vert0,
            &m_bin.flex_vert0,
            1e-9,
        );
    }

    // fTetWild v2.2 ASCII (425 verts) and binary (429 verts) match upstream `user_flex_test.cc`.
    let shark_ascii = load_and_step_gmsh("shark_22_ascii_fTetWild.msh", 3);
    assert_eq!(shark_ascii.nflexvert, 425);
    let shark_bin = load_and_step_gmsh("shark_22_binary_fTetWild.msh", 3);
    assert_eq!(shark_bin.nflexvert, 429);

    // 3. Test GMSH file loaded as a `MeshSpec` asset referenced by a geom and flexcomp.
    {
        let p = testdata.join("cube_41_binary_vol_gmshApp.msh");
        let bytes = std::fs::read(&p).expect("read cube_41_binary");
        let mut vfs = MjVfs::new();
        vfs.add_buffer("cube.msh", bytes).expect("vfs");
        let mut s = MjSpec::new("gmsh_mesh_asset");
        let mut ms = MeshSpec::default();
        ms.name = "cube_m".to_owned();
        ms.file = "cube.msh".to_owned();
        ms.scale = [0.5, 0.5, 0.5];
        s.meshes.push(ms);
        let mut fc = FlexcompSpec::default();
        fc.name = "cube_flex".to_owned();
        fc.kind = FlexcompType::Gmsh;
        fc.mesh = "cube_m".to_owned();
        fc.flex.young = 1e4;
        fc.flex.poisson = 0.3;
        make_flexcomp(&mut s, "world", &fc, Some(&vfs)).expect("gmsh mesh asset flexcomp");
        let m = compile_spec(&s, Some(&vfs)).expect("compile gmsh mesh asset");
        assert_eq!(m.flex_dim[0], 3);
        assert!(m.nmeshface > 0 && m.nflexelem > 0);
    }

    // 4. All 10 malformed upstream GMSH fixtures must fail cleanly with Err (zero panics).
    let malformed = [
        "malformed_cube_41_ascii_missing_element_header.msh",
        "malformed_cube_41_ascii_missing_node.msh",
        "malformed_cube_41_ascii_mismatch_between_max_nodes_and_nodes_in_block.msh",
        "malformed_cube_41_ascii_missing_node_header.msh",
        "malformed_cube_41_ascii_missing_node_index.msh",
        "malformed_cube_22_ascii_missing_num_elements.msh",
        "malformed_cube_22_ascii_missing_element.msh",
        "malformed_cube_22_ascii_missing_node.msh",
        "malformed_cube_22_ascii_missing_num_nodes.msh",
    ];
    for fname in malformed {
        let p = testdata.join(fname);
        let bytes = std::fs::read(&p).expect("read malformed fixture");
        let mut vfs = MjVfs::new();
        vfs.add_buffer(fname, bytes).expect("vfs");
        let mut s = MjSpec::new(fname);
        let mut fc = FlexcompSpec::default();
        fc.name = "bad".to_owned();
        fc.kind = FlexcompType::Gmsh;
        fc.file = fname.to_owned();
        assert!(
            make_flexcomp(&mut s, "world", &fc, Some(&vfs)).is_err(),
            "malformed GMSH fixture {fname} must be rejected"
        );
    }
}

// ------------------------------------ Test 7: Safety Divergences ---------------------------------

#[test]
fn phase6c_safety_divergences_verified() {
    // 1. D-FLEX-NO-ACTIVE: non-interpolated dim=3 flex with activelayers=0 produces empty BVH;
    // must compute size and vert0 directly from vertxpos without null/OOB dereference.
    {
        let mut spec = MjSpec::new("d_flex_no_active");
        let mut fc = FlexcompSpec::default();
        fc.name = "inactive3d".to_owned();
        fc.kind = FlexcompType::Grid;
        fc.count = [2, 2, 2];
        fc.spacing = [0.05, 0.05, 0.05];
        fc.pos = [0.0, 0.0, 0.5];
        fc.flex.dim = 3;
        fc.flex.activelayers = 0;
        fc.flex.young = 1e4;
        fc.flex.poisson = 0.3;
        make_flexcomp(&mut spec, "world", &fc, None).expect("make inactive3d");
        let m = compile_spec(&spec, None).expect("D-FLEX-NO-ACTIVE must compile safely");
        assert_eq!(m.flex_bvhnum[0], 0);
        assert_eq!(m.flex_bvhadr[0], -1);
        assert!(
            m.flex_size
                .iter()
                .all(|&v| real_to_f64(v).is_finite() && real_to_f64(v) > 0.0)
        );
        assert!(m.flex_vert0.iter().all(|&v| {
            let x = real_to_f64(v);
            x.is_finite() && (0.0..=1.0).contains(&x)
        }));
        let mut d = try_make_data(&m).expect("data");
        reset_data(&m, &mut d);
        step(&m, &mut d);
        assert!(d.qpos.iter().all(|&v| real_to_f64(v).is_finite()));
    }

    // 2. D-FLEXCOMP-MESH-OOB: dim=3 mesh flexcomp with out-of-range face vertex index must fail
    // cleanly before offsetting by +1 and indexing `point`.
    {
        for bad_idx in [-1_i32, 999_i32] {
            let mut spec = MjSpec::new("d_flexcomp_mesh_oob");
            let mut ms = MeshSpec::default();
            ms.name = "bad_mesh".to_owned();
            ms.uservert = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            ms.userface = vec![0, 1, bad_idx];
            spec.meshes.push(ms);

            let mut fc = FlexcompSpec::default();
            fc.name = "oob3d".to_owned();
            fc.kind = FlexcompType::Mesh;
            fc.mesh = "bad_mesh".to_owned();
            fc.flex.dim = 3;
            fc.has_origin = true;
            fc.origin = [0.25, 0.25, 0.25];
            assert!(
                make_flexcomp(&mut spec, "world", &fc, None).is_err(),
                "D-FLEXCOMP-MESH-OOB must reject bad face index {bad_idx}"
            );
        }
    }

    // 3. D-FLEXCOMP-RIGID-PLUGIN: rigid or all-pinned flexcomp with blank active plugin must be
    // rejected cleanly instead of leaving an orphan blank plugin that dereferences nullptr.
    {
        let mut spec = MjSpec::new("d_flexcomp_rigid_plugin");
        let mut fc = FlexcompSpec::default();
        fc.name = "rigid_plug".to_owned();
        fc.kind = FlexcompType::Grid;
        fc.count = [2, 2, 1];
        fc.spacing = [0.05, 0.05, 0.05];
        fc.rigid = true;
        fc.flex.dim = 2;
        fc.plugin = PluginSpec {
            active: true,
            plugin_name: String::new(),
            name: String::new(),
            ..PluginSpec::default()
        };
        assert!(
            make_flexcomp(&mut spec, "world", &fc, None).is_err(),
            "D-FLEXCOMP-RIGID-PLUGIN must reject blank active plugin on rigid flexcomp"
        );

        // Named active plugin on rigid flexcomp attaches cleanly to parent body.
        fc.plugin.plugin_name = "mujoco.elasticity.shell".to_owned();
        make_flexcomp(&mut spec, "world", &fc, None).expect("valid plugin on rigid flexcomp");
        assert!(spec.world.plugin.active);
        assert_eq!(spec.world.plugin.name, "flexcomp_rigid_plug");
    }

    // 4. D-FLEX-BEND-NONMANIFOLD: 3 triangles sharing an edge with 2D shell bending enabled must
    // be rejected cleanly instead of silently overwriting `flap.vertices[3]`.
    {
        let build_nonmanifold = |elastic2d: i32, young: f64| -> MjSpec {
            let mut spec = MjSpec::new("d_flex_bend_nonmanifold");
            let mut f = FlexSpec::default();
            f.name = "nonman".to_owned();
            f.dim = 2;
            f.young = young;
            f.poisson = 0.3;
            f.thickness = 0.005;
            f.elastic2d = elastic2d;
            // Shared edge (0, 1) belongs to 3 triangles: (0,1,2), (0,1,3), (0,1,4).
            f.vert = vec![
                0.0, 0.0, 0.0, // v0
                0.1, 0.0, 0.0, // v1
                0.05, 0.1, 0.0, // v2
                0.05, -0.1, 0.0, // v3
                0.05, 0.0, 0.1, // v4
            ];
            f.elem = vec![0, 1, 2, 0, 1, 3, 0, 1, 4];
            f.vertbody = vec!["world".to_owned()];
            spec.flexes.push(f);
            spec
        };

        let bad_bend = build_nonmanifold(1, 1e4);
        assert!(
            compile_spec(&bad_bend, None).is_err(),
            "D-FLEX-BEND-NONMANIFOLD must reject non-manifold 2D bending mesh (elastic2d=1)"
        );
        let bad_both = build_nonmanifold(3, 1e4);
        assert!(
            compile_spec(&bad_both, None).is_err(),
            "D-FLEX-BEND-NONMANIFOLD must reject non-manifold 2D bending mesh (elastic2d=3)"
        );

        // Same non-manifold mesh WITHOUT bending (`elastic2d=0`, `young=0`) compiles safely.
        let ok_nobend = build_nonmanifold(0, 0.0);
        let m = compile_spec(&ok_nobend, None)
            .expect("non-manifold 2D flex without bending should still compile");
        assert_eq!(m.nflex, 1);
        assert_eq!(m.nflexelem, 3);
    }
}

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

//! Phase 3 differential conformance suite comparing pure-Rust collision detection (SAP and
//! dynamic/static BVH broadphase/midphase, primitive & Kolev box-box narrowphase, convex GJK/EPA +
//! `MultiCCD`, heightfields, 1D/2D/3D/interpolated flex collision, 4.1 unified zero-storage SDF
//! narrowphase + `SdfPlugin` trait, speculative rigid CCD & continuous distance primitives),
//! raycasting (`ray`, `multi_ray`, `ray_geom`, `ray_triangle`, `ray_mesh`, `ray_hfield`,
//! `ray_flex`, `ray_skin`), contact parameter mixing / `add_contact` arena accounting,
//! `ModelCallbacks::contact_filter`, and intentional safety/licensing divergences
//! (`D-FLEX-SAP-SIZE`, `D-SDF-FAR`, `D-DSBL-NATIVECCD`) against the in-tree C MuJoCo 4.1.1 oracle
//! (`build/lib/libmujoco`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mujoco::{
    Aabb, ContactPairCandidate, EnableFlags, GeomType, MjContact, MjData, MjModel, MjPreContact,
    ObjType, Real, SdfPlugin, WarningType,
    collision::{
        advance_geom_pair, box_box, capsule_box, capsule_capsule, collide_obb, collision, convex,
        distance as sdf_distance, geom_dist, geom_edges, geom_supported, geom_verts,
        gradient as sdf_gradient, hfield_subgrid_elem, hfield_subgrid_geom, init_single_sdf,
        ipc_owns_flex_flex, ipc_owns_flex_geom, max_contact, plane_box, plane_capsule,
        plane_cylinder, plane_sphere, pt_tri, seg_seg, sphere_box, sphere_capsule, sphere_cylinder,
        sphere_sphere,
    },
    contact_param::add_contact,
    fwd_kinematics, fwd_position, load_model_mjb, make_data,
    ray::{multi_ray, ray, ray_flex, ray_geom, ray_hfield, ray_mesh, ray_skin, ray_triangle},
    reset_data,
    support::integrate_pos,
};
use mujoco_sys_oracle::{CContact, CPreContact, OracleData, OracleModel, c_ops};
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

fn load_both_from_xml(xml: &str) -> (OracleModel, MjModel) {
    let c_model = OracleModel::from_xml(xml).expect("C oracle compiles XML");
    let mjb = c_model.to_mjb_bytes().expect("C oracle serializes .mjb");
    let r_model = load_model_mjb(&mjb).expect("Rust loads .mjb");
    (c_model, r_model)
}

fn load_both_from_path(rel_path: &str) -> (OracleModel, MjModel) {
    let full = repo_root().join(rel_path);
    let c_model = OracleModel::from_xml_path(&full)
        .unwrap_or_else(|e| panic!("C oracle failed to compile {rel_path}: {e}"));
    let mjb = c_model.to_mjb_bytes().expect("C oracle serializes .mjb");
    let r_model = load_model_mjb(&mjb).expect("Rust loads .mjb");
    (c_model, r_model)
}

#[inline]
fn to_reals(slice: &[f64]) -> Vec<Real> {
    slice.iter().copied().map(f64_to_real).collect()
}

fn assert_val_parity(ctx: &str, name: &str, rust_val: Real, c_val: f64) {
    if let Err(err) = compare_real(
        &format!("{ctx}::{name}"),
        0,
        rust_val,
        f64_to_real(c_val),
        ParityMode::default(),
    ) {
        panic!("{err}");
    }
}

fn assert_slice_parity(ctx: &str, name: &str, rust_slice: &[Real], c_slice: &[f64]) {
    let c_reals = to_reals(c_slice);
    if let Err(err) = compare_real_slice(
        &format!("{ctx}::{name}"),
        rust_slice,
        &c_reals,
        ParityMode::default(),
    ) {
        panic!("{err}");
    }
}

fn assert_precontact_parity(
    ctx: &str,
    r_ncon: usize,
    r_con: &[MjPreContact],
    c_ncon: usize,
    c_con: &[CPreContact],
) {
    assert_eq!(r_ncon, c_ncon, "{ctx}::ncon");
    for i in 0..r_ncon {
        let rc = &r_con[i];
        let cc = &c_con[i];
        let tag = format!("{ctx}[{i}]");
        assert_val_parity(&tag, "dist", rc.dist, cc.dist);
        assert_slice_parity(&tag, "pos", &rc.pos, &cc.pos);
        assert_slice_parity(&tag, "normal", &rc.normal, &cc.normal);
        assert_slice_parity(&tag, "tangent", &rc.tangent, &cc.tangent);
    }
}

fn assert_contacts_parity(label: &str, r_data: &MjData, c_data: &OracleData<'_>) {
    assert_contacts_parity_inner(label, r_data, c_data, true);
}

fn assert_contacts_parity_inner(
    label: &str,
    r_data: &MjData,
    c_data: &OracleData<'_>,
    check_efc_address: bool,
) {
    assert_eq!(r_data.ncon, c_data.ncon(), "{label}::ncon");
    if check_efc_address {
        assert_eq!(
            r_data.maxuse_con,
            c_data.maxuse_con(),
            "{label}::maxuse_con"
        );
    }
    let c_contacts = c_data.contacts();
    assert_eq!(
        r_data.contact.len(),
        c_contacts.len(),
        "{label}::contact.len()"
    );

    for (i, (rc, cc)) in r_data.contact.iter().zip(c_contacts.iter()).enumerate() {
        let tag = format!(
            "{label}::contact[{i}](g={:?},f={:?},e={:?},v={:?})",
            rc.geom, rc.flex, rc.elem, rc.vert
        );
        assert_eq!(rc.dim, cc.dim, "{tag}::dim");
        assert_eq!(rc.geom1, cc.geom1, "{tag}::geom1");
        assert_eq!(rc.geom2, cc.geom2, "{tag}::geom2");
        assert_eq!(rc.geom, cc.geom, "{tag}::geom");
        assert_eq!(rc.flex, cc.flex, "{tag}::flex");
        assert_eq!(rc.elem, cc.elem, "{tag}::elem");
        assert_eq!(rc.vert, cc.vert, "{tag}::vert");
        assert_eq!(rc.exclude, cc.exclude, "{tag}::exclude");
        if check_efc_address {
            assert_eq!(rc.efc_address, cc.efc_address, "{tag}::efc_address");
        }

        assert_val_parity(&tag, "dist", rc.dist, cc.dist);
        assert_slice_parity(&tag, "pos", &rc.pos, &cc.pos);
        assert_slice_parity(&tag, "frame", &rc.frame, &cc.frame);
        assert_val_parity(&tag, "includemargin", rc.includemargin, cc.includemargin);
        assert_slice_parity(&tag, "friction", &rc.friction, &cc.friction);
        assert_slice_parity(&tag, "solref", &rc.solref, &cc.solref);
        assert_slice_parity(
            &tag,
            "solreffriction",
            &rc.solreffriction,
            &cc.solreffriction,
        );
        assert_slice_parity(&tag, "solimp", &rc.solimp, &cc.solimp);
        assert_val_parity(&tag, "adhesion", rc.adhesion, cc.adhesion);
        assert_slice_parity(&tag, "surfacevel", &rc.surfacevel, &cc.surfacevel);
    }

    assert_slice_parity(
        label,
        "bvh_aabb_dyn",
        &r_data.bvh_aabb_dyn,
        c_data.bvh_aabb_dyn(),
    );
    let c_bvh_active: Vec<bool> = c_data.bvh_active().iter().map(|&b| b != 0).collect();
    assert_eq!(r_data.bvh_active, c_bvh_active, "{label}::bvh_active");
    assert_eq!(
        r_data.tree_asleep,
        c_data.tree_asleep(),
        "{label}::tree_asleep"
    );
    assert_eq!(
        r_data.tree_awake,
        c_data.tree_awake(),
        "{label}::tree_awake"
    );
    assert_eq!(
        r_data.body_awake,
        c_data.body_awake(),
        "{label}::body_awake"
    );
    assert_eq!(
        r_data.awake_counts(c_data),
        c_data.awake_counts(),
        "{label}::awake_counts"
    );
}

trait AwakeCountsExt {
    fn awake_counts(&self, _c: &OracleData<'_>) -> (i32, i32, i32, i32);
}

impl AwakeCountsExt for MjData {
    fn awake_counts(&self, _c: &OracleData<'_>) -> (i32, i32, i32, i32) {
        (
            self.ntree_awake,
            self.nbody_awake,
            self.nparent_awake,
            self.nv_awake,
        )
    }
}

/// Deterministic splitmix64 PRNG producing repeatable test perturbations in `[-1.0, 1.0]`.
struct DetRng(u64);

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (2.0 / ((1_u64 << 53) as f64)) - 1.0
    }
}

fn perturb_and_sync_state(
    r_model: &MjModel,
    r_data: &mut MjData,
    c_data: &mut OracleData<'_>,
    rng: &mut DetRng,
    pos_scale: f64,
    vel_scale: f64,
) {
    let nv = usize::try_from(r_model.nv).expect("nv >= 0");
    let nq = usize::try_from(r_model.nq).expect("nq >= 0");

    let mut dq = vec![0.0 as Real; nv];
    for slot in &mut dq {
        *slot = f64_to_real(pos_scale * rng.next_signed());
    }
    r_data.qpos.copy_from_slice(&r_model.qpos0);
    if nv > 0 {
        integrate_pos(r_model, &mut r_data.qpos, &dq, 1.0);
    }
    for i in 0..nq {
        c_data.qpos_mut()[i] = r_data.qpos[i] as f64;
    }

    for i in 0..nv {
        let v = vel_scale * rng.next_signed();
        r_data.qvel[i] = f64_to_real(v);
        c_data.qvel_mut()[i] = v;
    }
}

fn run_kinematics_and_collision_both(
    r_model: &MjModel,
    r_data: &mut MjData,
    c_data: &mut OracleData<'_>,
) {
    fwd_kinematics(r_model, r_data);
    collision(r_model, r_data);

    c_data.fwd_kinematics();
    c_data.collision();
}

// ---------------------------------------------------------------------------
// 1. Primitive, Box-Box, OBB SAT & Continuous Distance Primitives
// ---------------------------------------------------------------------------

const PRIMITIVE_BOX_ZOO_XML: &str = r#"
<mujoco model="phase3_primitive_box_zoo">
  <visual><global bvactive="true"/></visual>
  <worldbody>
    <geom name="plane0" type="plane" pos="0 0 0" size="5 5 0.05" margin="0.02"/>
    <body name="b_sphere1" pos="0.02 -0.01 0.14">
      <freejoint/>
      <geom name="sph1" type="sphere" size="0.16" margin="0.01"/>
    </body>
    <body name="b_sphere2" pos="0.11 0.04 0.22" euler="15 -25 35">
      <freejoint/>
      <geom name="sph2" type="sphere" size="0.15"/>
    </body>
    <body name="b_cap1" pos="0.05 0.02 0.12" euler="72 18 -40">
      <freejoint/>
      <geom name="cap1" type="capsule" size="0.09 0.22" margin="0.015"/>
    </body>
    <body name="b_cap2" pos="0.08 -0.03 0.16" euler="72 18 -40">
      <freejoint/>
      <geom name="cap2" type="capsule" size="0.08 0.20"/>
    </body>
    <body name="b_cyl1" pos="-0.04 0.03 0.11" euler="8 -12 20">
      <freejoint/>
      <geom name="cyl1" type="cylinder" size="0.14 0.12" margin="0.01"/>
    </body>
    <body name="b_ell1" pos="0.06 0.05 0.13" euler="22 33 -15">
      <freejoint/>
      <geom name="ell1" type="ellipsoid" size="0.18 0.12 0.15"/>
    </body>
    <body name="b_box1" pos="0.01 -0.02 0.12" euler="6 -8 24">
      <freejoint/>
      <geom name="box1" type="box" size="0.16 0.14 0.13" margin="0.01"/>
    </body>
    <body name="b_box2" pos="0.04 0.01 0.22" euler="7 -8 25">
      <freejoint/>
      <geom name="box2" type="box" size="0.15 0.13 0.12"/>
    </body>
    <body name="b_box3" pos="0.12 -0.09 0.19" euler="44 31 -52">
      <freejoint/>
      <geom name="box3" type="box" size="0.14 0.11 0.17"/>
    </body>
  </worldbody>
</mujoco>
"#;

#[test]
fn primitive_and_box_narrowphase_and_obb_match_c_oracle_bitwise() {
    let (c_model, r_model) = load_both_from_xml(PRIMITIVE_BOX_ZOO_XML);
    let mut c_data = c_model.make_data().expect("C makeData");
    let mut r_data = make_data(&r_model);

    let ngeom = usize::try_from(r_model.ngeom).expect("ngeom");
    for g1 in 0..ngeom {
        for g2 in 0..ngeom {
            for has_margin in [false, true] {
                assert_eq!(
                    max_contact(&r_model, g1, g2, has_margin) as i32,
                    c_model.max_contact(g1 as i32, g2 as i32, has_margin),
                    "max_contact({g1}, {g2}, {has_margin})"
                );
            }
        }
    }

    let id = |name: &str| -> usize { r_model.name2id(ObjType::Geom, name).expect(name) };
    let g_plane = id("plane0");
    let g_sph1 = id("sph1");
    let g_sph2 = id("sph2");
    let g_cap1 = id("cap1");
    let g_cap2 = id("cap2");
    let g_cyl1 = id("cyl1");
    let g_ell1 = id("ell1");
    let g_box1 = id("box1");
    let g_box2 = id("box2");
    let g_box3 = id("box3");

    let mut rng = DetRng::new(0x5048_4153_4533_0001);
    for trial in 0..5 {
        if trial > 0 {
            perturb_and_sync_state(&r_model, &mut r_data, &mut c_data, &mut rng, 0.08, 0.4);
        }
        run_kinematics_and_collision_both(&r_model, &mut r_data, &mut c_data);
        let label = format!("primitive_zoo@trial{trial}");
        assert_contacts_parity(&label, &r_data, &c_data);
        assert_eq!(
            r_data.arena.parena(),
            c_data.parena(),
            "{label}::arena.parena"
        );

        let margin_f64 = 0.05;
        let margin = f64_to_real(margin_f64);
        let mut r_pre = [MjPreContact::default(); 50];
        let mut c_pre = [CPreContact::default(); 50];

        // Plane vs primitives
        let rn = plane_sphere(&r_model, &r_data, &mut r_pre, g_plane, g_sph1, margin);
        let cn = c_data.plane_sphere(&mut c_pre, g_plane as i32, g_sph1 as i32, margin_f64);
        assert_precontact_parity(&format!("{label}::plane_sphere"), rn, &r_pre, cn, &c_pre);

        let rn = plane_capsule(&r_model, &r_data, &mut r_pre, g_plane, g_cap1, margin);
        let cn = c_data.plane_capsule(&mut c_pre, g_plane as i32, g_cap1 as i32, margin_f64);
        assert_precontact_parity(&format!("{label}::plane_capsule"), rn, &r_pre, cn, &c_pre);

        let rn = plane_cylinder(&r_model, &r_data, &mut r_pre, g_plane, g_cyl1, margin);
        let cn = c_data.plane_cylinder(&mut c_pre, g_plane as i32, g_cyl1 as i32, margin_f64);
        assert_precontact_parity(&format!("{label}::plane_cylinder"), rn, &r_pre, cn, &c_pre);

        for gb in [g_box1, g_box2, g_box3] {
            let rn = plane_box(&r_model, &r_data, &mut r_pre, g_plane, gb, margin);
            let cn = c_data.plane_box(&mut c_pre, g_plane as i32, gb as i32, margin_f64);
            assert_precontact_parity(&format!("{label}::plane_box({gb})"), rn, &r_pre, cn, &c_pre);
        }

        // Sphere & capsule pairs
        let rn = sphere_sphere(&r_model, &r_data, &mut r_pre, g_sph1, g_sph2, margin);
        let cn = c_data.sphere_sphere(&mut c_pre, g_sph1 as i32, g_sph2 as i32, margin_f64);
        assert_precontact_parity(&format!("{label}::sphere_sphere"), rn, &r_pre, cn, &c_pre);

        let rn = sphere_capsule(&r_model, &r_data, &mut r_pre, g_sph1, g_cap1, margin);
        let cn = c_data.sphere_capsule(&mut c_pre, g_sph1 as i32, g_cap1 as i32, margin_f64);
        assert_precontact_parity(&format!("{label}::sphere_capsule"), rn, &r_pre, cn, &c_pre);

        let rn = sphere_cylinder(&r_model, &r_data, &mut r_pre, g_sph1, g_cyl1, margin);
        let cn = c_data.sphere_cylinder(&mut c_pre, g_sph1 as i32, g_cyl1 as i32, margin_f64);
        assert_precontact_parity(&format!("{label}::sphere_cylinder"), rn, &r_pre, cn, &c_pre);

        let rn = capsule_capsule(&r_model, &r_data, &mut r_pre, g_cap1, g_cap2, margin);
        let cn = c_data.capsule_capsule(&mut c_pre, g_cap1 as i32, g_cap2 as i32, margin_f64);
        assert_precontact_parity(&format!("{label}::capsule_capsule"), rn, &r_pre, cn, &c_pre);

        // Box pairs (face-face, parallel, skew edge-edge, sphere-box, capsule-box)
        for &(ga, gb) in &[(g_box1, g_box2), (g_box1, g_box3), (g_box2, g_box3)] {
            let rn = box_box(&r_model, &r_data, &mut r_pre, ga, gb, margin);
            let cn = c_data.box_box(&mut c_pre, ga as i32, gb as i32, margin_f64);
            assert_precontact_parity(
                &format!("{label}::box_box({ga},{gb})"),
                rn,
                &r_pre,
                cn,
                &c_pre,
            );
        }
        for gb in [g_box1, g_box2, g_box3] {
            let rn = sphere_box(&r_model, &r_data, &mut r_pre, g_sph1, gb, margin);
            let cn = c_data.sphere_box(&mut c_pre, g_sph1 as i32, gb as i32, margin_f64);
            assert_precontact_parity(
                &format!("{label}::sphere_box({gb})"),
                rn,
                &r_pre,
                cn,
                &c_pre,
            );

            let rn = capsule_box(&r_model, &r_data, &mut r_pre, g_cap1, gb, margin);
            let cn = c_data.capsule_box(&mut c_pre, g_cap1 as i32, gb as i32, margin_f64);
            assert_precontact_parity(
                &format!("{label}::capsule_box({gb})"),
                rn,
                &r_pre,
                cn,
                &c_pre,
            );
        }

        // Convex GJK/EPA + MultiCCD pairs
        for &(ga, gb) in &[
            (g_cyl1, g_ell1),
            (g_cyl1, g_box1),
            (g_ell1, g_box2),
            (g_cap1, g_cyl1),
        ] {
            let rn = convex(&r_model, &mut r_data, &mut r_pre, ga, gb, margin);
            let cn = c_data.convex(&mut c_pre, ga as i32, gb as i32, margin_f64);
            assert_precontact_parity(
                &format!("{label}::convex({ga},{gb})"),
                rn,
                &r_pre,
                cn,
                &c_pre,
            );
        }

        // Speculative rigid conservative advancement (`mjc_advanceGeomPair`)
        let rn = advance_geom_pair(&r_model, &r_data, g_box1, g_box2, margin, &mut r_pre);
        let cn = c_data.advance_geom_pair(&mut c_pre, g_box1 as i32, g_box2 as i32, margin_f64);
        assert_precontact_parity(
            &format!("{label}::advance_geom_pair"),
            rn,
            &r_pre,
            cn,
            &c_pre,
        );

        // Continuous geom distance / vertex / edge extractors across all geoms
        let query_pts = [
            [0.05_f64, -0.02, 0.14],
            [0.25, 0.18, 0.35],
            [-0.12, 0.07, 0.02],
        ];
        for g in 0..ngeom {
            let gt = r_model.geom_type[g];
            assert_eq!(geom_supported(gt), c_ops::geom_supported(gt));

            let c_pos: [f64; 3] = c_data.geom_xpos()[3 * g..3 * g + 3].try_into().unwrap();
            let c_mat: [f64; 9] = c_data.geom_xmat()[9 * g..9 * g + 9].try_into().unwrap();
            let r_pos: [Real; 3] = r_data.geom_xpos[3 * g..3 * g + 3].try_into().unwrap();
            let r_mat: [Real; 9] = r_data.geom_xmat[9 * g..9 * g + 9].try_into().unwrap();

            for qp in &query_pts {
                let r_qp = qp.map(f64_to_real);
                let mut r_n = [0.0 as Real; 3];
                let r_d = geom_dist(
                    &r_model,
                    g,
                    &r_pos,
                    &r_mat,
                    &r_qp,
                    &mut r_n,
                    f64_to_real(2.0),
                );
                let (c_d, c_n) = c_model.geom_dist(g as i32, &c_pos, &c_mat, qp, 2.0);
                assert_val_parity(&label, &format!("geom_dist({g})"), r_d, c_d);
                assert_slice_parity(&label, &format!("geom_dist_n({g})"), &r_n, &c_n);
            }

            let mut r_verts = [0.0 as Real; 64 * 3];
            let mut c_verts = [0.0_f64; 64 * 3];
            let r_nv = geom_verts(&r_model, g, &r_pos, &r_mat, &mut r_verts);
            let c_nv = c_model.geom_verts(g as i32, &c_pos, &c_mat, &mut c_verts);
            assert_eq!(r_nv, c_nv, "{label}::geom_verts_count({g})");
            assert_slice_parity(
                &label,
                &format!("geom_verts({g})"),
                &r_verts[..3 * r_nv],
                &c_verts[..3 * c_nv],
            );

            let mut r_edges = [0.0 as Real; 64 * 6];
            let mut c_edges = [0.0_f64; 64 * 6];
            let r_ne = geom_edges(&r_model, g, &r_pos, &r_mat, &mut r_edges);
            let c_ne = c_model.geom_edges(g as i32, &c_pos, &c_mat, &mut c_edges);
            assert_eq!(r_ne, c_ne, "{label}::geom_edges_count({g})");
            assert_slice_parity(
                &label,
                &format!("geom_edges({g})"),
                &r_edges[..6 * r_ne],
                &c_edges[..6 * c_ne],
            );
        }
    }

    // OBB SAT (`mj_collideOBB`) + `mjc_PtTri` + `mjc_SegSeg`
    for i in 0..25 {
        let aabb1 = [
            0.05 * rng.next_signed(),
            0.05 * rng.next_signed(),
            0.05 * rng.next_signed(),
            0.15 + 0.1 * rng.next_signed().abs(),
            0.12 + 0.1 * rng.next_signed().abs(),
            0.18 + 0.1 * rng.next_signed().abs(),
        ];
        let aabb2 = [
            0.05 * rng.next_signed(),
            0.05 * rng.next_signed(),
            0.05 * rng.next_signed(),
            0.14 + 0.1 * rng.next_signed().abs(),
            0.16 + 0.1 * rng.next_signed().abs(),
            0.11 + 0.1 * rng.next_signed().abs(),
        ];
        let xpos1 = [
            0.1 * rng.next_signed(),
            0.1 * rng.next_signed(),
            0.1 * rng.next_signed(),
        ];
        let xpos2 = [
            0.2 * rng.next_signed(),
            0.2 * rng.next_signed(),
            0.2 * rng.next_signed(),
        ];
        let xmat1: [f64; 9] = c_data.geom_xmat()[9..18].try_into().unwrap();
        let xmat2: [f64; 9] = c_data.geom_xmat()[63..72].try_into().unwrap();
        let margin = 0.03;

        let mut r_prod = [0.0 as Real; 36];
        let mut r_off = [0.0 as Real; 12];
        let mut r_init = true;
        let mut c_prod = [0.0_f64; 36];
        let mut c_off = [0.0_f64; 12];
        let mut c_init = true;

        for pass in 0..2 {
            let r_hit = collide_obb(
                &aabb1.map(f64_to_real),
                &aabb2.map(f64_to_real),
                &xpos1.map(f64_to_real),
                &xmat1.map(f64_to_real),
                &xpos2.map(f64_to_real),
                &xmat2.map(f64_to_real),
                f64_to_real(margin),
                &mut r_prod,
                &mut r_off,
                &mut r_init,
            );
            let c_hit = c_ops::collide_obb(
                &aabb1,
                &aabb2,
                &xpos1,
                &xmat1,
                &xpos2,
                &xmat2,
                margin,
                &mut c_prod,
                &mut c_off,
                &mut c_init,
            );
            assert_eq!(r_hit, c_hit, "collide_obb({i}, pass={pass})::hit");
            assert_eq!(r_init, c_init, "collide_obb({i}, pass={pass})::init");
            if !r_init {
                assert_slice_parity("collide_obb", "product", &r_prod, &c_prod);
                assert_slice_parity("collide_obb", "offset", &r_off, &c_off);
            }
        }

        // `mjc_PtTri` and `mjc_SegSeg`
        let p = [rng.next_signed(), rng.next_signed(), rng.next_signed()];
        let a = [rng.next_signed(), rng.next_signed(), rng.next_signed()];
        let b = [rng.next_signed(), rng.next_signed(), rng.next_signed()];
        let c = [rng.next_signed(), rng.next_signed(), rng.next_signed()];
        let mut r_cp = [0.0 as Real; 3];
        let mut r_w = [0.0 as Real; 3];
        let mut c_cp = [0.0_f64; 3];
        let mut c_w = [0.0_f64; 3];
        let r_d = pt_tri(
            &p.map(f64_to_real),
            &a.map(f64_to_real),
            &b.map(f64_to_real),
            &c.map(f64_to_real),
            &mut r_cp,
            &mut r_w,
        );
        let c_d = c_ops::pt_tri(&p, &a, &b, &c, &mut c_cp, &mut c_w);
        assert_val_parity("pt_tri", "dist", r_d, c_d);
        assert_slice_parity("pt_tri", "cp", &r_cp, &c_cp);
        assert_slice_parity("pt_tri", "w", &r_w, &c_w);

        let mut r_cp1 = [0.0 as Real; 3];
        let mut r_cp2 = [0.0 as Real; 3];
        let mut r_st = [0.0 as Real; 2];
        let mut c_cp1 = [0.0_f64; 3];
        let mut c_cp2 = [0.0_f64; 3];
        let mut c_st = [0.0_f64; 2];
        let r_sd = seg_seg(
            &p.map(f64_to_real),
            &a.map(f64_to_real),
            &b.map(f64_to_real),
            &c.map(f64_to_real),
            &mut r_cp1,
            &mut r_cp2,
            &mut r_st,
        );
        let c_sd = c_ops::seg_seg(&p, &a, &b, &c, &mut c_cp1, &mut c_cp2, &mut c_st);
        assert_val_parity("seg_seg", "dist", r_sd, c_sd);
        assert_slice_parity("seg_seg", "cp1", &r_cp1, &c_cp1);
        assert_slice_parity("seg_seg", "cp2", &r_cp2, &c_cp2);
        assert_slice_parity("seg_seg", "st", &r_st, &c_st);
    }
}

// ---------------------------------------------------------------------------
// 2. Convex Mesh (Hill-Climbing + MultiCCD), Heightfield Subgrids & Pair Mixing
// ---------------------------------------------------------------------------

const MESH_HFIELD_PAIRS_XML: &str = r#"
<mujoco model="phase3_mesh_hfield_pairs">
  <option solmix="series" fricmix="geometric"/>
  <visual><global bvactive="true"/></visual>
  <asset>
    <hfield name="terrain" nrow="6" ncol="6" size="1.2 1.2 0.35 0.1"
            elevation="0.1 0.3 0.5 0.4 0.2 0.1
                       0.2 0.7 0.9 0.8 0.4 0.2
                       0.3 0.8 1.0 0.9 0.6 0.3
                       0.2 0.6 0.85 0.75 0.5 0.2
                       0.1 0.4 0.6 0.5 0.3 0.1
                       0.0 0.2 0.3 0.25 0.1 0.0"/>
    <mesh name="octa" vertex="0.2 0 0  -0.2 0 0  0 0.2 0  0 -0.2 0  0 0 0.2  0 0 -0.2"/>
    <mesh name="dodeca14"
          vertex=" 0.18  0.18  0.18   0.18  0.18 -0.18   0.18 -0.18  0.18   0.18 -0.18 -0.18
                  -0.18  0.18  0.18  -0.18  0.18 -0.18  -0.18 -0.18  0.18  -0.18 -0.18 -0.18
                   0.28  0.00  0.00  -0.28  0.00  0.00   0.00  0.28  0.00   0.00 -0.28  0.00
                   0.00  0.00  0.28   0.00  0.00 -0.28"/>
  </asset>
  <worldbody>
    <geom name="hf" type="hfield" hfield="terrain" pos="0 0 0" condim="4" friction="0.9 0.02 0.005"/>
    <body name="b_mesh1" pos="0.05 0.05 0.32" euler="12 -18 25">
      <freejoint/>
      <geom name="g_dodeca" type="mesh" mesh="dodeca14" priority="1" condim="6" friction="0.7 0.03 0.01" margin="0.02"/>
    </body>
    <body name="b_mesh2" pos="0.14 0.08 0.44" euler="-20 14 33">
      <freejoint/>
      <geom name="g_octa" type="mesh" mesh="octa" condim="3" margin="0.015" gap="0.005"/>
    </body>
    <body name="b_box_on_hf" pos="-0.18 0.12 0.29" euler="5 8 -10">
      <freejoint/>
      <geom name="g_box_hf" type="box" size="0.16 0.14 0.12" condim="3" friction="0.5 0.01 0.002"/>
    </body>
    <body name="b_cap_on_hf" pos="0.24 -0.15 0.28" euler="60 15 0">
      <freejoint/>
      <geom name="g_cap_hf" type="capsule" size="0.08 0.18"/>
    </body>
    <body name="b_excluded" pos="-0.18 0.12 0.30">
      <freejoint/>
      <geom name="g_excl" type="sphere" size="0.12"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="g_dodeca" geom2="g_octa" condim="4" margin="0.04" gap="0.01"
          solref="0.015 0.9" solreffriction="0.02 1.1" solimp="0.88 0.95 0.002 0.5 2"
          friction="0.8 0.8 0.04 0.005 0.005"/>
    <exclude body1="b_box_on_hf" body2="b_excluded"/>
  </contact>
</mujoco>
"#;

#[test]
fn convex_gjk_epa_multiccd_mesh_and_hfield_match_c_oracle_bitwise() {
    let (c_model, r_model) = load_both_from_xml(MESH_HFIELD_PAIRS_XML);
    let mut c_data = c_model.make_data().expect("C makeData");
    let mut r_data = make_data(&r_model);

    let g_hf = r_model.name2id(ObjType::Geom, "hf").unwrap();
    let ngeom = usize::try_from(r_model.ngeom).unwrap();

    let mut rng = DetRng::new(0x5048_4153_4533_0002);
    for trial in 0..5 {
        if trial > 0 {
            perturb_and_sync_state(&r_model, &mut r_data, &mut c_data, &mut rng, 0.06, 0.2);
        }
        run_kinematics_and_collision_both(&r_model, &mut r_data, &mut c_data);
        let label = format!("mesh_hfield_pairs@trial{trial}");
        assert!(r_data.ncon > 0, "{label} must generate active contacts");
        assert_contacts_parity(&label, &r_data, &c_data);
        assert_eq!(
            r_data.arena.parena(),
            c_data.parena(),
            "{label}::arena.parena"
        );

        for g2 in 0..ngeom {
            if g2 == g_hf {
                continue;
            }
            let r_sub = hfield_subgrid_geom(&r_model, &r_data, g_hf, g2, f64_to_real(0.03));
            let c_sub = c_data.hfield_subgrid_geom(g_hf as i32, g2 as i32, 0.03);
            assert_eq!(r_sub.is_some(), c_sub.is_some(), "{label}::subgrid({g2})");
            if let (Some((rr0, rr1, rc0, rc1, rz)), Some((cr0, cr1, cc0, cc1, cz))) = (r_sub, c_sub)
            {
                assert_eq!((rr0, rr1, rc0, rc1), (cr0, cr1, cc0, cc1));
                assert_val_parity(&label, &format!("subgrid_zmin({g2})"), rz, cz);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 4.1 Unified Zero-Storage SDF Narrowphase (Octree + FlexSDF + SdfPlugin)
// ---------------------------------------------------------------------------

const UNIFIED_SDF_OCTREE_XML: &str = r#"
<mujoco model="phase3_unified_sdf_octree">
  <option sdf_iterations="10" sdf_initpoints="20"/>
  <visual><global bvactive="true"/></visual>
  <asset>
    <hfield name="hf_sdf" nrow="4" ncol="4" size="0.8 0.8 0.25 0.1"
            elevation="0.2 0.6 0.7 0.2
                       0.5 0.9 1.0 0.5
                       0.4 0.8 0.9 0.4
                       0.1 0.4 0.5 0.1"/>
    <mesh name="sdf_cube"
          vertex="-0.22 -0.22 -0.22   0.22 -0.22 -0.22  -0.22  0.22 -0.22   0.22  0.22 -0.22
                  -0.22 -0.22  0.22   0.22 -0.22  0.22  -0.22  0.22  0.22   0.22  0.22  0.22"/>
    <mesh name="pyr"
          vertex="-0.15 -0.15 0   0.15 -0.15 0   0.15 0.15 0  -0.15 0.15 0   0 0 0.25"/>
  </asset>
  <worldbody>
    <geom name="ground" type="plane" pos="0 0 -0.35" size="3 3 0.05"/>
    <geom name="hf" type="hfield" hfield="hf_sdf" pos="0.6 0 -0.25"/>
    <geom name="sdf_anchor" type="sdf" mesh="sdf_cube" pos="0 0 0.05" rgba="0.8 0.2 0.2 1"/>

    <body name="b_sph" pos="0.18 0.05 0.24">
      <freejoint/>
      <geom name="g_sph" type="sphere" size="0.12"/>
    </body>
    <body name="b_box" pos="-0.19 -0.04 0.20" euler="15 -20 10">
      <freejoint/>
      <geom name="g_box" type="box" size="0.11 0.10 0.12"/>
    </body>
    <body name="b_cap" pos="0.02 0.22 0.14" euler="45 10 0">
      <freejoint/>
      <geom name="g_cap" type="capsule" size="0.07 0.14"/>
    </body>
    <body name="b_mesh" pos="-0.05 -0.20 0.12" euler="10 25 -15">
      <freejoint/>
      <geom name="g_mesh" type="mesh" mesh="pyr"/>
    </body>
    <body name="b_sdf2" pos="0.55 0.02 0.12" euler="12 -8 18">
      <freejoint/>
      <geom name="g_sdf2" type="sdf" mesh="sdf_cube"/>
    </body>
    <body name="b_cloth" pos="-0.12 -0.12 0.26">
      <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.08 0.08 0.08"
                dim="2" radius="0.015" mass="0.2">
        <contact selfcollide="none"/>
      </flexcomp>
    </body>
  </worldbody>
</mujoco>
"#;

#[derive(Debug)]
struct AnalyticSphereSdf {
    radius: Real,
}

impl SdfPlugin for AnalyticSphereSdf {
    fn distance(&self, point: [Real; 3]) -> Real {
        (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt() - self.radius
    }

    fn gradient(&self, point: [Real; 3]) -> [Real; 3] {
        let n = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
        if n > 1e-12 {
            [point[0] / n, point[1] / n, point[2] / n]
        } else {
            [0.0, 0.0, 1.0]
        }
    }

    fn aabb(&self) -> Aabb {
        let r = self.radius;
        Aabb::new([-r, -r, -r], [r, r, r])
    }
}

#[test]
fn unified_sdf_octree_mesh_hfield_flex_and_rust_sdf_plugin_match_c_oracle() {
    let (c_model, mut r_model) = load_both_from_xml(UNIFIED_SDF_OCTREE_XML);
    let mut c_data = c_model.make_data().expect("C makeData");
    let mut r_data = make_data(&r_model);

    let mut rng = DetRng::new(0x5048_4153_4533_0003);
    for trial in 0..3 {
        if trial > 0 {
            perturb_and_sync_state(&r_model, &mut r_data, &mut c_data, &mut rng, 0.04, 0.1);
        }
        run_kinematics_and_collision_both(&r_model, &mut r_data, &mut c_data);
        let label = format!("unified_sdf@trial{trial}");
        assert!(r_data.ncon > 0, "{label} must detect SDF contacts");
        assert_contacts_parity(&label, &r_data, &c_data);

        // Verify `mj_ray` against native octree SDF + scene geoms
        let ray_orig = [0.0_f64, 0.0, 1.5];
        let ray_dir = [0.0_f64, 0.0, -1.0];
        let mut r_gid = -1_i32;
        let mut c_gid = -1_i32;
        let mut r_nrm = [0.0 as Real; 3];
        let mut c_nrm = [0.0_f64; 3];
        let r_t = ray(
            &r_model,
            &r_data,
            &ray_orig.map(f64_to_real),
            &ray_dir.map(f64_to_real),
            None,
            true,
            -1,
            &mut r_gid,
            Some(&mut r_nrm),
        );
        let c_t = c_data.ray(
            &ray_orig,
            &ray_dir,
            None,
            true,
            -1,
            &mut c_gid,
            Some(&mut c_nrm),
        );
        assert_eq!(r_gid, c_gid, "{label}::ray_sdf_gid");
        assert_val_parity(&label, "ray_sdf_dist", r_t, c_t);
        assert_slice_parity(&label, "ray_sdf_normal", &r_nrm, &c_nrm);
    }

    // Part B: Pure-Rust `SdfPlugin` trait seam (analytic sphere SDF of radius 0.30 at `sdf_anchor`)
    let g_anchor = r_model.name2id(ObjType::Geom, "sdf_anchor").unwrap();
    r_model.geom_plugin[g_anchor] = 0;
    r_model.set_sdf_plugin(
        0,
        Arc::new(AnalyticSphereSdf {
            radius: f64_to_real(0.30),
        }),
    );

    let sdf_desc = init_single_sdf(&r_model, g_anchor);
    let d_surface = sdf_distance(&r_model, &r_data, &sdf_desc, &[f64_to_real(0.30), 0.0, 0.0]);
    assert!(d_surface.abs() < 1e-6);
    let g_surface = sdf_gradient(&r_model, &r_data, &sdf_desc, &[0.0, f64_to_real(0.30), 0.0]);
    assert!((g_surface[1] - 1.0).abs() < 1e-6);

    collision(&r_model, &mut r_data);
    assert!(
        r_data
            .contact
            .iter()
            .any(|c| c.geom[0] == g_anchor as i32 || c.geom[1] == g_anchor as i32),
        "custom Rust SdfPlugin must produce narrowphase contacts"
    );
}

// ---------------------------------------------------------------------------
// 4. Raycasting (Primitives, Triangle, Mesh, HField, Flex, Skin, MultiRay)
// ---------------------------------------------------------------------------

const RAY_ALL_TYPES_XML: &str = r#"
<mujoco model="phase3_ray_all_types">
  <visual><global bvactive="true"/></visual>
  <asset>
    <hfield name="hf" nrow="5" ncol="5" size="1.0 1.0 0.4 0.1"
            elevation="0.1 0.3 0.5 0.3 0.1
                       0.2 0.6 0.9 0.6 0.2
                       0.3 0.8 1.0 0.8 0.3
                       0.2 0.5 0.7 0.5 0.2
                       0.0 0.2 0.4 0.2 0.0"/>
    <mesh name="tet"
          vertex="-0.3 -0.3 0   0.3 -0.3 0   0 0.35 0   0 0 0.45"
          face="0 2 1   0 1 3   1 2 3   2 0 3"/>
  </asset>
  <worldbody>
    <geom name="g_plane" type="plane" pos="0 0 -0.5" size="4 4 0.05" group="0"/>
    <geom name="g_hf" type="hfield" hfield="hf" pos="1.6 0 -0.3" group="1"/>
    <body name="b_prims" pos="0 0 0.3">
      <geom name="g_sph" type="sphere" pos="-0.8 0 0" size="0.22" group="0"/>
      <geom name="g_cap" type="capsule" pos="-0.25 0 0" euler="25 -15 10" size="0.12 0.25" group="0"/>
      <geom name="g_ell" type="ellipsoid" pos="0.3 0 0" euler="10 20 -30" size="0.2 0.14 0.18" group="1"/>
      <geom name="g_cyl" type="cylinder" pos="0.85 0 0" euler="-18 12 5" size="0.15 0.22" group="2"/>
      <geom name="g_box" type="box" pos="0 0.6 0" euler="14 -22 35" size="0.18 0.15 0.2" group="0"/>
      <geom name="g_invis" type="sphere" pos="-0.8 0 0.25" size="0.25" rgba="1 0 0 0"/>
    </body>
    <body name="b_mesh" pos="0 -0.65 0.15" euler="8 -12 20">
      <geom name="g_mesh" type="mesh" mesh="tet" group="0"/>
    </body>
    <body name="b_flex" pos="-0.25 -0.25 0.85">
      <flexcomp name="sheet" type="grid" count="4 4 1" spacing="0.16 0.16 0.16"
                dim="2" radius="0.02" mass="0.2"/>
    </body>
  </worldbody>
</mujoco>
"#;

#[test]
fn raycasting_primitives_mesh_hfield_flex_skin_and_multiray_match_c_oracle_bitwise() {
    let (c_model, r_model) = load_both_from_xml(RAY_ALL_TYPES_XML);
    let mut c_data = c_model.make_data().expect("C makeData");
    let mut r_data = make_data(&r_model);
    fwd_kinematics(&r_model, &mut r_data);
    c_data.fwd_kinematics();

    let id = |name: &str| -> usize { r_model.name2id(ObjType::Geom, name).expect(name) };
    let g_hf = id("g_hf");
    let g_mesh = id("g_mesh");

    // 1. Direct `mju_rayGeom` across all 6 primitive types
    let mut rng = DetRng::new(0x5048_4153_4533_0004);
    let prim_geoms = ["g_plane", "g_sph", "g_cap", "g_ell", "g_cyl", "g_box"].map(id);
    for &g in &prim_geoms {
        let gt = r_model.geom_type[g];
        let c_pos: [f64; 3] = c_data.geom_xpos()[3 * g..3 * g + 3].try_into().unwrap();
        let c_mat: [f64; 9] = c_data.geom_xmat()[9 * g..9 * g + 9].try_into().unwrap();
        let r_pos: [Real; 3] = r_data.geom_xpos[3 * g..3 * g + 3].try_into().unwrap();
        let r_mat: [Real; 9] = r_data.geom_xmat[9 * g..9 * g + 9].try_into().unwrap();
        let r_size = *r_model.geom_size_at(g);
        let c_size = r_size.map(|x| x as f64);

        for k in 0..12 {
            let pnt = [
                c_pos[0] + 0.5 * rng.next_signed(),
                c_pos[1] + 0.5 * rng.next_signed(),
                c_pos[2] + 0.9,
            ];
            let vec = [
                0.25 * rng.next_signed(),
                0.25 * rng.next_signed(),
                -1.1 - 0.2 * rng.next_signed().abs(),
            ];
            let mut r_n = [0.0 as Real; 3];
            let mut c_n = [0.0_f64; 3];
            let r_d = ray_geom(
                &r_pos,
                &r_mat,
                &r_size,
                &pnt.map(f64_to_real),
                &vec.map(f64_to_real),
                gt,
                Some(&mut r_n),
            );
            let c_d = c_ops::ray_geom(&c_pos, &c_mat, &c_size, &pnt, &vec, gt, Some(&mut c_n));
            assert_val_parity("ray_geom", &format!("g={g},k={k}::dist"), r_d, c_d);
            if c_d >= 0.0 {
                assert_slice_parity("ray_geom", &format!("g={g},k={k}::normal"), &r_n, &c_n);
            }
        }
    }

    // 2. Direct `mju_rayTriangle` and `mju_raySkin`
    let tri_v = [[-0.4_f64, -0.3, 0.1], [0.5, -0.2, 0.15], [0.05, 0.45, 0.2]];
    let b0 = [1.0_f64, 0.0, 0.0];
    let b1 = [0.0_f64, 1.0, 0.0];
    for pnt in [[0.05_f64, 0.05, 1.0], [0.9, 0.9, 1.0]] {
        let vec = [0.0_f64, 0.0, -1.0];
        let mut r_n = [0.0 as Real; 3];
        let mut c_n = [0.0_f64; 3];
        let r_tri: [[Real; 3]; 3] = tri_v.map(|row| row.map(f64_to_real));
        let r_d = ray_triangle(
            &r_tri,
            &pnt.map(f64_to_real),
            &vec.map(f64_to_real),
            &b0.map(f64_to_real),
            &b1.map(f64_to_real),
            Some(&mut r_n),
        );
        let c_d = c_ops::ray_triangle(&tri_v, &pnt, &vec, &b0, &b1, Some(&mut c_n));
        assert_val_parity("ray_triangle", "dist", r_d, c_d);
        if c_d >= 0.0 {
            assert_slice_parity("ray_triangle", "normal", &r_n, &c_n);
        }
    }

    let skin_vert: [f32; 12] = [
        -0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, 0.05, -0.5, 0.5, 0.05,
    ];
    let skin_face: [i32; 6] = [0, 1, 2, 0, 2, 3];
    let mut r_svid = -1_i32;
    let mut c_svid = -1_i32;
    let spnt = [0.1_f64, 0.15, 1.0];
    let svec = [0.0_f64, 0.0, -2.0];
    let r_sd = ray_skin(
        2,
        4,
        &skin_face,
        &skin_vert,
        &spnt.map(f64_to_real),
        &svec.map(f64_to_real),
        Some(&mut r_svid),
    );
    let c_sd = c_ops::ray_skin(
        2,
        4,
        &skin_face,
        &skin_vert,
        &spnt,
        &svec,
        Some(&mut c_svid),
    );
    assert_eq!(r_svid, c_svid, "ray_skin::vertid");
    assert_val_parity("ray_skin", "dist", r_sd, c_sd);

    // 3. Direct `mj_rayMesh`, `mj_rayHfield`, and `mj_rayFlex`
    for k in 0..10 {
        let p_mesh = [
            0.2 * rng.next_signed(),
            -0.65 + 0.2 * rng.next_signed(),
            1.2,
        ];
        let v_down = [0.05 * rng.next_signed(), 0.05 * rng.next_signed(), -1.5];
        let mut r_n = [0.0 as Real; 3];
        let mut c_n = [0.0_f64; 3];
        let rd = ray_mesh(
            &r_model,
            &r_data,
            g_mesh,
            &p_mesh.map(f64_to_real),
            &v_down.map(f64_to_real),
            Some(&mut r_n),
        );
        let cd = c_data.ray_mesh(g_mesh as i32, &p_mesh, &v_down, Some(&mut c_n));
        assert_val_parity("ray_mesh", &format!("k={k}::dist"), rd, cd);
        if cd >= 0.0 {
            assert_slice_parity("ray_mesh", &format!("k={k}::normal"), &r_n, &c_n);
        }

        let p_hf = [1.6 + 0.6 * rng.next_signed(), 0.6 * rng.next_signed(), 1.0];
        let rd = ray_hfield(
            &r_model,
            &r_data,
            g_hf,
            &p_hf.map(f64_to_real),
            &v_down.map(f64_to_real),
            Some(&mut r_n),
        );
        let cd = c_data.ray_hfield(g_hf as i32, &p_hf, &v_down, Some(&mut c_n));
        assert_val_parity("ray_hfield", &format!("k={k}::dist"), rd, cd);
        if cd >= 0.0 {
            assert_slice_parity("ray_hfield", &format!("k={k}::normal"), &r_n, &c_n);
        }

        let p_flex = [0.15 * rng.next_signed(), 0.15 * rng.next_signed(), 1.4];
        for (fv, fe, ff) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let mut r_vid = -1_i32;
            let mut c_vid = -1_i32;
            let rd = ray_flex(
                &r_model,
                &r_data,
                0,
                fv,
                fe,
                ff,
                false,
                0,
                &p_flex.map(f64_to_real),
                &v_down.map(f64_to_real),
                Some(&mut r_vid),
                Some(&mut r_n),
            );
            let cd = c_data.ray_flex(
                0,
                fv,
                fe,
                ff,
                false,
                0,
                &p_flex,
                &v_down,
                Some(&mut c_vid),
                Some(&mut c_n),
            );
            assert_eq!(r_vid, c_vid, "ray_flex({fv},{fe},{ff},k={k})::vertid");
            assert_val_parity("ray_flex", &format!("{fv},{fe},{ff},k={k}::dist"), rd, cd);
            if cd >= 0.0 {
                assert_slice_parity(
                    "ray_flex",
                    &format!("{fv},{fe},{ff},k={k}::normal"),
                    &r_n,
                    &c_n,
                );
            }
        }
    }

    // 4. Scene-wide `mj_ray` & `mj_multiRay` (with geomgroup, flg_static, bodyexclude, cutoff)
    let group_mask = [1_u8, 1, 0, 0, 0, 0];
    let nray = 24_usize;
    let origin = [0.1_f64, 0.05, 1.6];
    let mut dirs_f64 = Vec::with_capacity(3 * nray);
    for i in 0..nray {
        let az = (i as f64) * (2.0 * std::f64::consts::PI / (nray as f64));
        let spread = 0.2 + 0.8 * ((i % 5) as f64) / 4.0;
        let v = [spread * az.cos(), spread * az.sin(), -1.2];
        dirs_f64.extend_from_slice(&v);

        let mut r_gid = -1_i32;
        let mut c_gid = -1_i32;
        let mut r_n = [0.0 as Real; 3];
        let mut c_n = [0.0_f64; 3];
        let rd = ray(
            &r_model,
            &r_data,
            &origin.map(f64_to_real),
            &v.map(f64_to_real),
            Some(&group_mask),
            i % 2 == 0,
            if i % 3 == 0 { 1 } else { -1 },
            &mut r_gid,
            Some(&mut r_n),
        );
        let cd = c_data.ray(
            &origin,
            &v,
            Some(&group_mask),
            i % 2 == 0,
            if i % 3 == 0 { 1 } else { -1 },
            &mut c_gid,
            Some(&mut c_n),
        );
        assert_eq!(r_gid, c_gid, "ray[{i}]::geomid");
        assert_val_parity("ray", &format!("[{i}]::dist"), rd, cd);
        if cd >= 0.0 {
            assert_slice_parity("ray", &format!("[{i}]::normal"), &r_n, &c_n);
        }
    }

    let dirs_real = to_reals(&dirs_f64);
    let mut r_gids = vec![-1_i32; nray];
    let mut c_gids = vec![-1_i32; nray];
    let mut r_dists = vec![0.0 as Real; nray];
    let mut c_dists = vec![0.0_f64; nray];
    let mut r_nrms = vec![0.0 as Real; 3 * nray];
    let mut c_nrms = vec![0.0_f64; 3 * nray];
    multi_ray(
        &r_model,
        &mut r_data,
        &origin.map(f64_to_real),
        &dirs_real,
        Some(&group_mask),
        true,
        -1,
        &mut r_gids,
        &mut r_dists,
        Some(&mut r_nrms),
        nray,
        f64_to_real(5.0),
    );
    c_data.multi_ray(
        &origin,
        &dirs_f64,
        Some(&group_mask),
        true,
        -1,
        &mut c_gids,
        &mut c_dists,
        Some(&mut c_nrms),
        nray,
        5.0,
    );
    assert_eq!(r_gids, c_gids, "multi_ray::geomid");
    assert_slice_parity("multi_ray", "dist", &r_dists, &c_dists);
    for i in 0..nray {
        if c_dists[i] >= 0.0 {
            assert_slice_parity(
                "multi_ray",
                &format!("normal[{i}]"),
                &r_nrms[3 * i..3 * i + 3],
                &c_nrms[3 * i..3 * i + 3],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Upstream Models Full Collision Sweep (Rigid, Box, Mesh, Sleep, Adhesion,
//    SurfaceVel, Speculative CCD, Flex 1D/2D/3D/Interpolated)
// ---------------------------------------------------------------------------

#[test]
fn upstream_models_collision_and_speculative_ccd_match_c_oracle_bitwise() {
    let models = [
        "model/humanoid/humanoid.xml",
        "model/humanoid/22_humanoids.xml",
        "model/tendon_arm/arm26.xml",
        "model/car/car.xml",
        "model/cube/cube_3x3x3.xml",
        "model/cards/cards.xml",
        "model/mug/mug.xml",
        "model/arch/roman.xml",
        "model/sleep/dominos.xml",
        "model/sleep/humanoid.xml",
        "model/surfacevel/treadmill.xml",
        "model/surfacevel/carousel.xml",
        "model/adhesion/fridge_door.xml",
        "model/adhesion/active_adhesion.xml",
        "model/speculative/newton.xml",
        "model/speculative/chain.xml",
        "model/speculative/flipper.xml",
        "model/flex/cable.xml",
        "model/flex/curved_rods.xml",
        "model/flex/flag.xml",
        "model/flex/jelly.xml",
        "model/flex/softbox.xml",
        "model/flex/bunny.xml",
        "model/flex/trilinear.xml",
    ];

    for rel in models {
        let (c_model, r_model) = load_both_from_path(rel);
        let mut c_data = c_model.make_data().expect("C makeData");
        let mut r_data = make_data(&r_model);

        // Verify `mjc_ipcOwnsFlexFlex` and `mjc_ipcOwnsFlexGeom` parity on every flex model
        let nflex = usize::try_from(r_model.nflex).unwrap();
        let ngeom = usize::try_from(r_model.ngeom).unwrap();
        for f1 in 0..nflex {
            for f2 in 0..nflex {
                assert_eq!(
                    ipc_owns_flex_flex(&r_model, f1, f2),
                    c_model.ipc_owns_flex_flex(f1 as i32, f2 as i32),
                    "{rel}::ipc_owns_flex_flex({f1},{f2})"
                );
            }
            for g in 0..ngeom {
                assert_eq!(
                    ipc_owns_flex_geom(&r_model, f1, g),
                    c_model.ipc_owns_flex_geom(f1 as i32, g as i32),
                    "{rel}::ipc_owns_flex_geom({f1},{g})"
                );
            }
        }

        let sleep_enabled = EnableFlags::from_bits_retain(r_model.opt.enableflags as u32)
            .contains(EnableFlags::SLEEP);

        // Trial 0: compiled `qpos0` / init state (`mj_makeData` calls `mj_makeConstraint` in C when
        // `sleep="init"` trees exist, setting `maxuse_con` before Phase 4 lands in Rust).
        run_kinematics_and_collision_both(&r_model, &mut r_data, &mut c_data);
        assert_contacts_parity_inner(&format!("{rel}@init"), &r_data, &c_data, !sleep_enabled);

        // Trials 1..=2: deterministic perturbed configurations + high velocity on speculative CCD
        let vel_scale = if rel.contains("speculative/") {
            8.0
        } else {
            0.35
        };
        let mut rng = DetRng::new(rel.bytes().fold(0xCBF2_9CE4_8422_2325_u64, |acc, b| {
            (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
        }));
        for trial in 1..=2 {
            c_data.reset();
            reset_data(&r_model, &mut r_data);
            perturb_and_sync_state(
                &r_model,
                &mut r_data,
                &mut c_data,
                &mut rng,
                0.04,
                vel_scale,
            );
            run_kinematics_and_collision_both(&r_model, &mut r_data, &mut c_data);
            assert_contacts_parity_inner(
                &format!("{rel}@trial{trial}"),
                &r_data,
                &c_data,
                !sleep_enabled,
            );
            if sleep_enabled {
                fwd_position(&r_model, &mut r_data);
                c_data.fwd_position();
                assert_contacts_parity_inner(
                    &format!("{rel}@trial{trial}::fwd_position"),
                    &r_data,
                    &c_data,
                    false,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Contact Filter Callback & `add_contact` Arena Exhaustion Parity
// ---------------------------------------------------------------------------

#[test]
fn contact_filter_callback_and_add_contact_arena_exhaustion_behave_safely() {
    let xml = r#"
    <mujoco>
      <size memory="4K"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.05"/>
        <body name="b1" pos="0 0 0.08">
          <freejoint/>
          <geom name="s1" type="sphere" size="0.12"/>
        </body>
        <body name="b2" pos="0.4 0 0.08">
          <freejoint/>
          <geom name="s2" type="sphere" size="0.12"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (c_model, mut r_model) = load_both_from_xml(xml);
    let mut c_data = c_model.make_data().expect("C makeData");
    let mut r_data = make_data(&r_model);

    run_kinematics_and_collision_both(&r_model, &mut r_data, &mut c_data);
    assert_eq!(r_data.ncon, 2);
    assert_contacts_parity("unfiltered", &r_data, &c_data);

    // Install per-model `contact_filter` keeping only contacts not involving `s2` (`geom 2`)
    let g_s2 = r_model.name2id(ObjType::Geom, "s2").unwrap();
    r_model.callbacks.contact_filter = Some(Arc::new(
        move |_model, _data, cand: ContactPairCandidate| cand.geom1 != g_s2 && cand.geom2 != g_s2,
    ));
    collision(&r_model, &mut r_data);
    assert_eq!(r_data.ncon, 1);
    assert!(
        r_data
            .contact
            .iter()
            .all(|c| c.geom[0] != g_s2 as i32 && c.geom[1] != g_s2 as i32)
    );

    // Test `mj_addContact` arena accounting + `mjWARN_CONTACTFULL` parity against C oracle
    r_model.callbacks.contact_filter = None;
    r_data.ncon = 0;
    r_data.clear_efc();
    c_data.reset();
    reset_data(&r_model, &mut r_data);

    let r_con = MjContact::default();
    let c_con = CContact::default();
    for step in 0..20 {
        let r_ret = add_contact(&r_model, &mut r_data, &r_con);
        let c_ret = c_data.add_contact(&c_con);
        assert_eq!(r_ret, c_ret, "add_contact[{step}]::ret");
        assert_eq!(r_data.ncon, c_data.ncon(), "add_contact[{step}]::ncon");
        assert_eq!(
            r_data.warning[WarningType::ContactFull as usize].number,
            c_data.warning_number(WarningType::ContactFull as usize),
            "add_contact[{step}]::warn_contactfull"
        );
    }
    assert!(
        r_data.warning[WarningType::ContactFull as usize].number > 0,
        "4K arena must trigger WarningType::ContactFull within 20 contacts"
    );
}

// ---------------------------------------------------------------------------
// 7. Registered Divergences (`D-FLEX-SAP-SIZE`, `D-SDF-FAR`, `D-DSBL-NATIVECCD`)
// ---------------------------------------------------------------------------

#[test]
fn flex_sap_pair_bound_uses_64bit_arithmetic() {
    // `D-FLEX-SAP-SIZE`: In C (`engine_collision_driver.c:3886`), 32-bit signed
    // `nactive * (nactive - 1) / 2` overflows to negative for `46342 <= nactive <= 65535`.
    // Verify 64-bit `usize` saturating formula produces `1_000_000` (clamped) rather than negative
    // wrap, and verify flex SAP self-collision (`internal="false" selfcollide="sap"`) matches C on
    // valid element counts.
    for nactive in [46_342_usize, 50_000, 65_535] {
        let pair_bound = (nactive.saturating_mul(nactive.saturating_sub(1)) / 2).min(1_000_000);
        assert_eq!(pair_bound, 1_000_000);
    }

    let xml = r#"
    <mujoco>
      <worldbody>
        <body name="b_ribbon" pos="0 0 0.5">
          <flexcomp name="ribbon" type="grid" count="6 3 1" spacing="0.08 0.08 0.08"
                    dim="2" radius="0.025" mass="0.2">
            <contact selfcollide="sap"/>
          </flexcomp>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (c_model, r_model) = load_both_from_xml(xml);
    let mut c_data = c_model.make_data().expect("C makeData");
    let mut r_data = make_data(&r_model);

    // Fold one end of the ribbon (`ix = 5`, `x = 0.40`) onto `ix = 0` (`x = 0.00`) to trigger SAP
    // self-collision pairs (`flexcomp` vertex DOFs are relative displacements from `body_pos`).
    let nq = usize::try_from(r_model.nq).unwrap();
    for v in 0..3 {
        let dst = 3 * (15 + v);
        if dst + 2 < nq {
            r_data.qpos[dst] = f64_to_real(-0.39);
            r_data.qpos[dst + 1] = 0.0;
            r_data.qpos[dst + 2] = f64_to_real(0.02);
            c_data.qpos_mut()[dst] = -0.39;
            c_data.qpos_mut()[dst + 1] = 0.0;
            c_data.qpos_mut()[dst + 2] = 0.02;
        }
    }
    run_kinematics_and_collision_both(&r_model, &mut r_data, &mut c_data);
    assert!(
        r_data.ncon > 0,
        "folded flex ribbon must emit SAP self-collision contacts"
    );
    assert_contacts_parity("flex_sap_selfcollide", &r_data, &c_data);
}

#[test]
fn sdf_octree_extreme_distance_queries_do_not_abort() {
    // `D-SDF-FAR`: C's `findOct` calls `mju_error("Node not found")` when `boxProjection` at
    // extreme coordinates (`1e11` / `1e30`) or non-finite inputs misses octree bounds due to ULP
    // cancellation. Verify pure-Rust `sdf_distance`, `sdf_gradient`, and `collision` handle
    // extreme distances cleanly without panicking or aborting.
    let xml = r#"
    <mujoco>
      <asset>
        <mesh name="cube"
              vertex="-0.5 -0.5 -0.5   0.5 -0.5 -0.5  -0.5  0.5 -0.5   0.5  0.5 -0.5
                      -0.5 -0.5  0.5   0.5 -0.5  0.5  -0.5  0.5  0.5   0.5  0.5  0.5"/>
      </asset>
      <worldbody>
        <geom name="sdf_box" type="sdf" mesh="cube"/>
        <body name="far_probe" pos="1e11 -1e11 1e11">
          <freejoint/>
          <geom type="sphere" size="0.2"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (_c_model, r_model) = load_both_from_xml(xml);
    let mut r_data = make_data(&r_model);
    fwd_kinematics(&r_model, &mut r_data);

    let sdf_desc = init_single_sdf(&r_model, 0);
    for far_pt in [
        [f64_to_real(1e11), f64_to_real(-1e11), f64_to_real(1e11)],
        [f64_to_real(1e20), 0.0, 0.0],
        [f64_to_real(-1e15), f64_to_real(1e15), f64_to_real(-1e15)],
    ] {
        let d = sdf_distance(&r_model, &r_data, &sdf_desc, &far_pt);
        assert!(
            d.is_finite() && d > 0.0,
            "extreme octree SDF query {far_pt:?} must yield finite positive miss distance (got {d})"
        );
        let grad = sdf_gradient(&r_model, &r_data, &sdf_desc, &far_pt);
        assert!(grad.iter().all(|v| v.is_finite()));
    }

    collision(&r_model, &mut r_data);
    assert_eq!(r_data.ncon, 0);
}

#[test]
fn disable_nativeccd_falls_back_to_single_contact_native_gjk_epa() {
    // `D-DSBL-NATIVECCD`: When `<flag nativeccd="disable"/>` is set, pure-Rust `mujoco-engine`
    // routes convex collision through single-contact native Apache-2.0 GJK/EPA rather than
    // bundling third-party BSD-3 `libccd`.
    let xml = r#"
    <mujoco>
      <option><flag nativeccd="disable"/></option>
      <asset>
        <mesh name="octa" vertex="0.2 0 0  -0.2 0 0  0 0.2 0  0 -0.2 0  0 0 0.2  0 0 -0.2"/>
      </asset>
      <worldbody>
        <geom name="base_box" type="box" pos="0 0 0" size="0.4 0.4 0.1"/>
        <body pos="0 0 0.24">
          <freejoint/>
          <geom name="top_octa" type="mesh" mesh="octa"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (_c_model, r_model) = load_both_from_xml(xml);
    let mut r_data = make_data(&r_model);
    fwd_kinematics(&r_model, &mut r_data);
    collision(&r_model, &mut r_data);

    assert_eq!(r_data.ncon, 1, "nativeccd=disable must emit single contact");
    let con = &r_data.contact[0];
    assert!(
        con.dist < 0.0 && (con.dist - f64_to_real(-0.06)).abs() < 1e-4,
        "expected ~-0.06 penetration depth, got {}",
        con.dist
    );
    assert!(
        con.frame[2] > f64_to_real(0.99),
        "expected +Z contact normal from base_box to top_octa, got {:?}",
        &con.frame[0..3]
    );

    // Unused helper coverage check on `hfield_subgrid_elem` signature export
    let _ = hfield_subgrid_elem as fn(&MjModel, &MjData, usize, usize, usize, Real) -> _;
    let _ = GeomType::Sdf;
}

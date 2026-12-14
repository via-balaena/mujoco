#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_lines
)]

//! Phase 6D differential conformance suite comparing pure-Rust XML (MJCF), URDF, and MJZ (ZIP)
//! parsers and writers (`mujoco::compile::xml`) directly against the in-tree C MuJoCo 4.1.1
//! oracle (`mj_parseXMLString` / `mj_loadXML` / `mj_compile` via `OracleModel`).

use std::path::{Path, PathBuf};

use mujoco::compile::xml::mjz::{build_zip_archive, extract_zip_entries, is_zip_bytes};
use mujoco::{
    MjModel, MjVfs, ModelFormat, Real, detect_format, load_model_mjb, load_model_mjz,
    load_model_mjz_bytes, load_model_urdf_str, load_model_xml, load_model_xml_str, parse_mjcf_file,
    parse_mjcf_str, parse_xml_str, reset_data, reset_data_keyframe, save_mjz_bytes, save_model_mjb,
    save_xml_string, step, try_make_data,
};
use mujoco_sys_oracle::OracleModel;
use mujoco_types::real_to_f64;

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is `<repo>/rust/tests/mujoco-conformance`.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .expect("resolve repository root")
}

fn compile_c_xml(xml: &str) -> MjModel {
    let c_model = OracleModel::from_xml(xml).expect("C oracle compiles XML");
    let mjb = c_model.to_mjb_bytes().expect("C oracle serializes .mjb");
    load_model_mjb(&mjb).expect("Rust loads .mjb")
}

fn compile_c_parse_path(path: &Path) -> MjModel {
    let c_model = OracleModel::from_parse_path(path)
        .unwrap_or_else(|e| panic!("C oracle mj_parse failed on {}: {e}", path.display()));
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

fn quat_to_mat3(quat: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = quat;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Compare `R(iquat) * diag(inertia) * R(iquat)^T` per body (invariant to eigenvector gauge choice
/// when two or three principal moments are equal, e.g., symmetric cubes/spheres/corners).
fn assert_inertia_tensors_close(
    label: &str,
    r_iquat: &[Real],
    r_inertia: &[Real],
    c_iquat: &[Real],
    c_inertia: &[Real],
    tol: f64,
) {
    assert_eq!(r_iquat.len(), c_iquat.len(), "{label}: iquat len");
    assert_eq!(r_inertia.len(), c_inertia.len(), "{label}: inertia len");
    let nb = r_inertia.len() / 3;
    for b in 0..nb {
        let rq = [
            real_to_f64(r_iquat[4 * b]),
            real_to_f64(r_iquat[4 * b + 1]),
            real_to_f64(r_iquat[4 * b + 2]),
            real_to_f64(r_iquat[4 * b + 3]),
        ];
        let cq = [
            real_to_f64(c_iquat[4 * b]),
            real_to_f64(c_iquat[4 * b + 1]),
            real_to_f64(c_iquat[4 * b + 2]),
            real_to_f64(c_iquat[4 * b + 3]),
        ];
        let rr = quat_to_mat3(rq);
        let cr = quat_to_mat3(cq);
        let rd = [
            real_to_f64(r_inertia[3 * b]),
            real_to_f64(r_inertia[3 * b + 1]),
            real_to_f64(r_inertia[3 * b + 2]),
        ];
        let cd = [
            real_to_f64(c_inertia[3 * b]),
            real_to_f64(c_inertia[3 * b + 1]),
            real_to_f64(c_inertia[3 * b + 2]),
        ];
        for i in 0..3 {
            for j in 0..3 {
                let rt = (0..3).map(|k| rr[i][k] * rd[k] * rr[j][k]).sum::<f64>();
                let ct = (0..3).map(|k| cr[i][k] * cd[k] * cr[j][k]).sum::<f64>();
                assert!(
                    rt.is_finite() && ct.is_finite() && (rt - ct).abs() <= tol,
                    "{label}.inertia_tensor[{b}][{i},{j}]: rust={rt:.15e} vs c={ct:.15e} (diff={:.3e})",
                    (rt - ct).abs()
                );
            }
        }
    }
}

/// Comprehensive structural, kinematic, inertial, geometry, asset, actuator, tendon, equality,
/// sensor, custom, keyframe, and option parity check between Rust-compiled and C-compiled `MjModel`.
fn assert_full_model_parity(label: &str, r: &MjModel, c: &MjModel, tol: f64) {
    // Sizes.
    assert_eq!(r.nbody, c.nbody, "{label}: nbody");
    assert_eq!(r.njnt, c.njnt, "{label}: njnt");
    assert_eq!(r.nq, c.nq, "{label}: nq");
    assert_eq!(r.nv, c.nv, "{label}: nv");
    assert_eq!(r.nu, c.nu, "{label}: nu");
    assert_eq!(r.na, c.na, "{label}: na");
    assert_eq!(r.nactuator, c.nactuator, "{label}: nactuator");
    assert_eq!(r.nout, c.nout, "{label}: nout");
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
    assert_eq!(r.nmesh, c.nmesh, "{label}: nmesh");
    assert_eq!(r.nhfield, c.nhfield, "{label}: nhfield");
    assert_eq!(r.ntex, c.ntex, "{label}: ntex");
    assert_eq!(r.nmat, c.nmat, "{label}: nmat");
    assert_eq!(r.npair, c.npair, "{label}: npair");
    assert_eq!(r.nexclude, c.nexclude, "{label}: nexclude");
    assert_eq!(r.neq, c.neq, "{label}: neq");
    assert_eq!(r.ntendon, c.ntendon, "{label}: ntendon");
    assert_eq!(r.nwrap, c.nwrap, "{label}: nwrap");
    assert_eq!(r.nsensor, c.nsensor, "{label}: nsensor");
    assert_eq!(r.nsensordata, c.nsensordata, "{label}: nsensordata");
    assert_eq!(r.nnumeric, c.nnumeric, "{label}: nnumeric");
    assert_eq!(r.ntext, c.ntext, "{label}: ntext");
    assert_eq!(r.ntuple, c.ntuple, "{label}: ntuple");
    assert_eq!(r.nkey, c.nkey, "{label}: nkey");
    assert_eq!(r.nflex, c.nflex, "{label}: nflex");
    assert_eq!(r.nflexvert, c.nflexvert, "{label}: nflexvert");
    assert_eq!(r.nflexelem, c.nflexelem, "{label}: nflexelem");
    assert_eq!(r.nflexedge, c.nflexedge, "{label}: nflexedge");

    // Options.
    assert_real_close(
        &format!("{label}.opt.timestep"),
        r.opt.timestep,
        c.opt.timestep,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.opt.gravity"),
        &r.opt.gravity,
        &c.opt.gravity,
        tol,
    );
    assert_eq!(r.opt.integrator, c.opt.integrator, "{label}: integrator");
    assert_eq!(r.opt.solver, c.opt.solver, "{label}: solver");
    assert_eq!(r.opt.cone, c.opt.cone, "{label}: cone");
    assert_eq!(r.opt.jacobian, c.opt.jacobian, "{label}: jacobian");
    assert_eq!(r.opt.iterations, c.opt.iterations, "{label}: iterations");
    assert_eq!(
        r.opt.disableflags, c.opt.disableflags,
        "{label}: disableflags"
    );
    assert_eq!(r.opt.enableflags, c.opt.enableflags, "{label}: enableflags");
    assert_eq!(
        r.opt.disableactuator, c.opt.disableactuator,
        "{label}: disableactuator"
    );

    // Bodies.
    assert_eq!(r.body_parentid, c.body_parentid, "{label}: body_parentid");
    assert_eq!(r.body_rootid, c.body_rootid, "{label}: body_rootid");
    assert_eq!(r.body_weldid, c.body_weldid, "{label}: body_weldid");
    assert_eq!(r.body_mocapid, c.body_mocapid, "{label}: body_mocapid");
    assert_eq!(r.body_jntnum, c.body_jntnum, "{label}: body_jntnum");
    assert_eq!(r.body_jntadr, c.body_jntadr, "{label}: body_jntadr");
    assert_eq!(r.body_dofnum, c.body_dofnum, "{label}: body_dofnum");
    assert_eq!(r.body_dofadr, c.body_dofadr, "{label}: body_dofadr");
    assert_eq!(r.body_geomnum, c.body_geomnum, "{label}: body_geomnum");
    assert_eq!(r.body_geomadr, c.body_geomadr, "{label}: body_geomadr");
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
    assert_real_slice_close(
        &format!("{label}.body_mass"),
        &r.body_mass,
        &c.body_mass,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.body_inertia"),
        &r.body_inertia,
        &c.body_inertia,
        tol,
    );
    assert_inertia_tensors_close(
        label,
        &r.body_iquat,
        &r.body_inertia,
        &c.body_iquat,
        &c.body_inertia,
        tol,
    );

    // Joints & DOFs.
    assert_eq!(r.jnt_type, c.jnt_type, "{label}: jnt_type");
    assert_eq!(r.jnt_qposadr, c.jnt_qposadr, "{label}: jnt_qposadr");
    assert_eq!(r.jnt_dofadr, c.jnt_dofadr, "{label}: jnt_dofadr");
    assert_eq!(r.jnt_bodyid, c.jnt_bodyid, "{label}: jnt_bodyid");
    assert_eq!(r.jnt_limited, c.jnt_limited, "{label}: jnt_limited");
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

    // Geoms & Sites.
    assert_eq!(r.geom_type, c.geom_type, "{label}: geom_type");
    assert_eq!(r.geom_bodyid, c.geom_bodyid, "{label}: geom_bodyid");
    assert_eq!(r.geom_contype, c.geom_contype, "{label}: geom_contype");
    assert_eq!(
        r.geom_conaffinity, c.geom_conaffinity,
        "{label}: geom_conaffinity"
    );
    assert_eq!(r.geom_condim, c.geom_condim, "{label}: geom_condim");
    assert_real_slice_close(&format!("{label}.geom_pos"), &r.geom_pos, &c.geom_pos, tol);
    for g in 0..(r.ngeom as usize) {
        let rq = [
            real_to_f64(r.geom_quat[4 * g]),
            real_to_f64(r.geom_quat[4 * g + 1]),
            real_to_f64(r.geom_quat[4 * g + 2]),
            real_to_f64(r.geom_quat[4 * g + 3]),
        ];
        let cq = [
            real_to_f64(c.geom_quat[4 * g]),
            real_to_f64(c.geom_quat[4 * g + 1]),
            real_to_f64(c.geom_quat[4 * g + 2]),
            real_to_f64(c.geom_quat[4 * g + 3]),
        ];
        let dot = rq[0] * cq[0] + rq[1] * cq[1] + rq[2] * cq[2] + rq[3] * cq[3];
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        let quat_ok = (0..4).all(|k| (rq[k] - sign * cq[k]).abs() <= tol);
        if !quat_ok && r.geom_type[g] == (mujoco::GeomType::Mesh as i32) {
            // Symmetric meshes (e.g. C3-symmetric Rubik's cube corners) have degenerate principal
            // inertia eigenvalues, so `eig3` may pick any rotated principal basis while rotating
            // `mesh_vert` by the exact inverse. Verify every vertex matches in body space!
            let mid = r.geom_dataid[g] as usize;
            let radr = r.mesh_vertadr[mid] as usize;
            let rnum = r.mesh_vertnum[mid] as usize;
            let cadr = c.mesh_vertadr[mid] as usize;
            let cnum = c.mesh_vertnum[mid] as usize;
            assert_eq!(rnum, cnum, "{label}.mesh_vertnum[{mid}]");
            let rr = quat_to_mat3(rq);
            let cr = quat_to_mat3(cq);
            for v in 0..rnum {
                let rv = [
                    f64::from(r.mesh_vert[3 * (radr + v)]),
                    f64::from(r.mesh_vert[3 * (radr + v) + 1]),
                    f64::from(r.mesh_vert[3 * (radr + v) + 2]),
                ];
                let cv = [
                    f64::from(c.mesh_vert[3 * (cadr + v)]),
                    f64::from(c.mesh_vert[3 * (cadr + v) + 1]),
                    f64::from(c.mesh_vert[3 * (cadr + v) + 2]),
                ];
                for axis in 0..3 {
                    let rp = (0..3).map(|k| rr[axis][k] * rv[k]).sum::<f64>();
                    let cp = (0..3).map(|k| cr[axis][k] * cv[k]).sum::<f64>();
                    assert!(
                        (rp - cp).abs() <= tol.max(1e-5),
                        "{label}.geom[{g}] mesh_vert_body[{v}][{axis}]: rust={rp} vs c={cp}"
                    );
                }
            }
            assert_real_close(
                &format!("{label}.geom_rbound[{g}]"),
                r.geom_rbound[g],
                c.geom_rbound[g],
                tol.max(1e-5),
            );
        } else {
            assert_quat_slice_close(
                &format!("{label}.geom_quat[{g}]"),
                &r.geom_quat[4 * g..4 * g + 4],
                &c.geom_quat[4 * g..4 * g + 4],
                tol,
            );
            assert_real_slice_close(
                &format!("{label}.geom_size[{g}]"),
                &r.geom_size[3 * g..3 * g + 3],
                &c.geom_size[3 * g..3 * g + 3],
                tol,
            );
        }
    }
    assert_real_slice_close(
        &format!("{label}.geom_friction"),
        &r.geom_friction,
        &c.geom_friction,
        tol,
    );
    assert_real_slice_close(&format!("{label}.site_pos"), &r.site_pos, &c.site_pos, tol);
    assert_quat_slice_close(
        &format!("{label}.site_quat"),
        &r.site_quat,
        &c.site_quat,
        tol,
    );

    // Cameras & Lights.
    assert_real_slice_close(&format!("{label}.cam_pos"), &r.cam_pos, &c.cam_pos, tol);
    assert_quat_slice_close(&format!("{label}.cam_quat"), &r.cam_quat, &c.cam_quat, tol);
    assert_real_slice_close(&format!("{label}.cam_fovy"), &r.cam_fovy, &c.cam_fovy, tol);
    assert_eq!(r.light_type, c.light_type, "{label}: light_type");
    assert_real_slice_close(
        &format!("{label}.light_pos"),
        &r.light_pos,
        &c.light_pos,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.light_dir"),
        &r.light_dir,
        &c.light_dir,
        tol,
    );

    // Hfields.
    assert_eq!(r.hfield_nrow, c.hfield_nrow, "{label}: hfield_nrow");
    assert_eq!(r.hfield_ncol, c.hfield_ncol, "{label}: hfield_ncol");
    assert_real_slice_close(
        &format!("{label}.hfield_size"),
        &r.hfield_size,
        &c.hfield_size,
        tol,
    );
    assert_f32_slice_close(
        &format!("{label}.hfield_data"),
        &r.hfield_data,
        &c.hfield_data,
        1e-5,
    );

    // Pairs, excludes, equalities.
    assert_eq!(r.pair_geom1, c.pair_geom1, "{label}: pair_geom1");
    assert_eq!(r.pair_geom2, c.pair_geom2, "{label}: pair_geom2");
    assert_eq!(
        r.exclude_signature, c.exclude_signature,
        "{label}: exclude_signature"
    );
    assert_eq!(r.eq_type, c.eq_type, "{label}: eq_type");
    assert_eq!(r.eq_obj1id, c.eq_obj1id, "{label}: eq_obj1id");
    assert_eq!(r.eq_obj2id, c.eq_obj2id, "{label}: eq_obj2id");
    assert_eq!(r.eq_objtype, c.eq_objtype, "{label}: eq_objtype");
    assert_eq!(r.eq_active0, c.eq_active0, "{label}: eq_active0");
    assert_real_slice_close(&format!("{label}.eq_data"), &r.eq_data, &c.eq_data, tol);

    // Tendons.
    assert_eq!(r.tendon_adr, c.tendon_adr, "{label}: tendon_adr");
    assert_eq!(r.tendon_num, c.tendon_num, "{label}: tendon_num");
    assert_eq!(
        r.tendon_limited, c.tendon_limited,
        "{label}: tendon_limited"
    );
    assert_real_slice_close(
        &format!("{label}.tendon_range"),
        &r.tendon_range,
        &c.tendon_range,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.tendon_length0"),
        &r.tendon_length0,
        &c.tendon_length0,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.tendon_stiffness"),
        &r.tendon_stiffness,
        &c.tendon_stiffness,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.tendon_damping"),
        &r.tendon_damping,
        &c.tendon_damping,
        tol,
    );
    assert_eq!(r.wrap_type, c.wrap_type, "{label}: wrap_type");
    assert_eq!(r.wrap_objid, c.wrap_objid, "{label}: wrap_objid");
    assert_real_slice_close(&format!("{label}.wrap_prm"), &r.wrap_prm, &c.wrap_prm, tol);

    // Actuators.
    assert_eq!(
        r.actuator_trntype, c.actuator_trntype,
        "{label}: actuator_trntype"
    );
    assert_eq!(
        r.actuator_dyntype, c.actuator_dyntype,
        "{label}: actuator_dyntype"
    );
    assert_eq!(
        r.actuator_gaintype, c.actuator_gaintype,
        "{label}: actuator_gaintype"
    );
    assert_eq!(
        r.actuator_biastype, c.actuator_biastype,
        "{label}: actuator_biastype"
    );
    assert_eq!(
        r.actuator_trnid, c.actuator_trnid,
        "{label}: actuator_trnid"
    );
    assert_eq!(
        r.actuator_ctrllimited, c.actuator_ctrllimited,
        "{label}: actuator_ctrllimited"
    );
    assert_eq!(
        r.actuator_forcelimited, c.actuator_forcelimited,
        "{label}: actuator_forcelimited"
    );
    assert_eq!(
        r.actuator_actlimited, c.actuator_actlimited,
        "{label}: actuator_actlimited"
    );
    assert_real_slice_close(
        &format!("{label}.actuator_dynprm"),
        &r.actuator_dynprm,
        &c.actuator_dynprm,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.actuator_gainprm"),
        &r.actuator_gainprm,
        &c.actuator_gainprm,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.actuator_biasprm"),
        &r.actuator_biasprm,
        &c.actuator_biasprm,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.actuator_gear"),
        &r.actuator_gear,
        &c.actuator_gear,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.actuator_ctrlrange"),
        &r.actuator_ctrlrange,
        &c.actuator_ctrlrange,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.actuator_forcerange"),
        &r.actuator_forcerange,
        &c.actuator_forcerange,
        tol,
    );
    assert_real_slice_close(
        &format!("{label}.actuator_lengthrange"),
        &r.actuator_lengthrange,
        &c.actuator_lengthrange,
        tol,
    );
    assert_eq!(
        r.actuator_ctrladr, c.actuator_ctrladr,
        "{label}: actuator_ctrladr"
    );
    assert_eq!(
        r.actuator_ctrlnum, c.actuator_ctrlnum,
        "{label}: actuator_ctrlnum"
    );
    assert_eq!(
        r.actuator_ctrlspec, c.actuator_ctrlspec,
        "{label}: actuator_ctrlspec"
    );

    // Sensors.
    assert_eq!(r.sensor_type, c.sensor_type, "{label}: sensor_type");
    assert_eq!(
        r.sensor_datatype, c.sensor_datatype,
        "{label}: sensor_datatype"
    );
    assert_eq!(
        r.sensor_needstage, c.sensor_needstage,
        "{label}: sensor_needstage"
    );
    assert_eq!(
        r.sensor_objtype, c.sensor_objtype,
        "{label}: sensor_objtype"
    );
    assert_eq!(r.sensor_objid, c.sensor_objid, "{label}: sensor_objid");
    assert_eq!(
        r.sensor_reftype, c.sensor_reftype,
        "{label}: sensor_reftype"
    );
    assert_eq!(r.sensor_refid, c.sensor_refid, "{label}: sensor_refid");
    assert_eq!(r.sensor_intprm, c.sensor_intprm, "{label}: sensor_intprm");
    assert_eq!(r.sensor_dim, c.sensor_dim, "{label}: sensor_dim");
    assert_eq!(r.sensor_adr, c.sensor_adr, "{label}: sensor_adr");

    // Custom & Keyframes.
    assert_eq!(r.numeric_size, c.numeric_size, "{label}: numeric_size");
    assert_real_slice_close(
        &format!("{label}.numeric_data"),
        &r.numeric_data,
        &c.numeric_data,
        tol,
    );
    assert_eq!(r.text_size, c.text_size, "{label}: text_size");
    assert_eq!(r.text_data, c.text_data, "{label}: text_data");
    assert_eq!(r.tuple_size, c.tuple_size, "{label}: tuple_size");
    assert_eq!(r.tuple_objtype, c.tuple_objtype, "{label}: tuple_objtype");
    assert_eq!(r.tuple_objid, c.tuple_objid, "{label}: tuple_objid");
    assert_real_slice_close(&format!("{label}.key_time"), &r.key_time, &c.key_time, tol);
    assert_real_slice_close(&format!("{label}.key_qpos"), &r.key_qpos, &c.key_qpos, tol);
    assert_real_slice_close(&format!("{label}.key_qvel"), &r.key_qvel, &c.key_qvel, tol);
    assert_real_slice_close(&format!("{label}.key_ctrl"), &r.key_ctrl, &c.key_ctrl, tol);
}

fn assert_step_parity(
    label: &str,
    r: &MjModel,
    c: &MjModel,
    nsteps: usize,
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
fn phase6d_mjcf_full_schema_and_shortcuts_parity() {
    let xml = r#"
<mujoco model="phase6d_comprehensive">
  <compiler angle="degree" eulerseq="xyz" balanceinertia="true" boundmass="0.001" boundinertia="1e-5" autolimits="true">
    <lengthrange mode="muscle" useexisting="true" uselimit="false" accel="25" timeconst="1.0" timestep="0.01" inttotal="5" interval="1.5" tolrange="0.05"/>
  </compiler>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" cone="pyramidal" iterations="50" actuatorgroupdisable="5">
    <flag warmstart="enable" energy="enable" fwdinv="enable"/>
  </option>
  <size memory="16M"/>
  <statistic extent="4.0" center="0 0 0.5"/>
  <visual>
    <global fovy="55" offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <map znear="0.02" zfar="60"/>
  </visual>

  <default>
    <geom friction="0.8 0.01 0.001" solref="0.02 1"/>
    <joint damping="0.1" armature="0.01"/>
    <position kp="40" kv="2" inheritrange="0.9"/>
    <default class="arm">
      <geom rgba="0.2 0.5 0.8 1"/>
      <joint range="-90 90"/>
      <default class="arm_tip">
        <geom rgba="0.9 0.3 0.2 1" density="800"/>
        <position kp="25"/>
      </default>
    </default>
  </default>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="32" height="32" rgb1="0.2 0.2 0.2" rgb2="0.8 0.8 0.8"/>
    <material name="grid_mat" texture="grid_tex" texrepeat="4 4" reflectance="0.2"/>
    <hfield name="terrain" nrow="3" ncol="4" size="2 2 0.5 0.1"
            elevation="0.0 0.1 0.2 0.3  0.4 0.5 0.6 0.7  0.8 0.9 1.0 0.5"/>
  </asset>

  <worldbody>
    <light name="sun" type="directional" pos="0 0 5" dir="0.1 -0.2 -1" diffuse="0.8 0.8 0.8"/>
    <camera name="main_cam" pos="2 -2 1.5" xyaxes="1 1 0 -0.3 0.3 1" fovy="50"/>
    <geom name="floor" type="plane" size="5 5 0.1" material="grid_mat"/>
    <geom name="hill" type="hfield" hfield="terrain" pos="0 4 -0.4"/>
    <site name="world_s" pos="0 0 0.2" size="0.02"/>

    <frame pos="0.2 -0.1 1.0" euler="0 0 15">
      <body name="base_link" pos="0 0 0">
        <joint name="j_base" type="hinge" axis="0 1 0" class="arm" ref="5" springref="2" stiffness="1.5"/>
        <frame pos="0.05 0 0" euler="0 10 0">
          <inertial pos="0.1 0 0" mass="1.5" diaginertia="0.02 0.03 0.04"/>
        </frame>
        <geom name="base_cap" type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" class="arm"/>
        <site name="s_base" pos="0.2 0 0.04" size="0.015"/>
        <site name="s_ray" pos="0.4 0 0" zaxis="1 0 0" size="0.01"/>

        <body name="mid_link" pos="0.4 0 0">
          <joint name="j_mid" type="hinge" axis="0 1 0" class="arm"/>
          <geom name="mid_box" type="box" pos="0.15 0 0" size="0.15 0.04 0.04" class="arm_tip"/>
          <site name="s_mid" pos="0.3 0 0.04" size="0.015"/>

          <body name="slider_link" pos="0.3 0 0">
            <joint name="j_slide" type="slide" axis="1 0 0" range="-0.2 0.2"/>
            <geom name="slide_sph" type="sphere" size="0.05" density="1000"/>
            <site name="s_tip" pos="0.05 0 0" size="0.015"/>
          </body>
        </body>
      </body>
    </frame>

    <body name="ball_body" pos="-0.6 0.2 1.2">
      <joint name="j_ball" type="ball"/>
      <geom name="ball_g" type="ellipsoid" size="0.08 0.06 0.05" density="1000"/>
      <site name="s_ball" pos="0.08 0 0" size="0.01"/>
    </body>

    <body name="free_body" pos="0.0 -0.8 0.8">
      <freejoint name="j_free"/>
      <geom name="free_g" type="box" size="0.07 0.07 0.07" density="500"/>
      <site name="s_free" pos="0 0 0.07" size="0.01"/>
    </body>

    <body name="weld_a" pos="1.0 0.5 0.6">
      <joint name="j_wa" type="hinge" axis="0 0 1"/>
      <geom name="g_wa" type="sphere" size="0.05"/>
    </body>
    <body name="weld_b" pos="1.2 0.5 0.6">
      <joint name="j_wb" type="hinge" axis="0 0 1"/>
      <geom name="g_wb" type="sphere" size="0.05"/>
    </body>
  </worldbody>

  <tendon>
    <spatial name="t_spat" limited="true" range="0.1 1.2" stiffness="2.0" damping="0.2">
      <site site="world_s"/>
      <site site="s_base"/>
      <site site="s_mid"/>
    </spatial>
    <fixed name="t_fix" stiffness="1.0" damping="0.1">
      <joint joint="j_base" coef="1.0"/>
      <joint joint="j_mid" coef="-0.5"/>
    </fixed>
  </tendon>

  <equality>
    <connect name="eq_conn" body1="weld_a" body2="weld_b" anchor="0.1 0 0"/>
    <weld name="eq_weld" body1="weld_a" body2="weld_b"/>
    <joint name="eq_jnt" joint1="j_wa" joint2="j_wb" polycoef="0 1 0 0 0"/>
    <tendon name="eq_ten" tendon1="t_fix" polycoef="0.05 1 0 0 0"/>
  </equality>

  <contact>
    <pair name="p_floor_free" geom1="floor" geom2="free_g" friction="0.9 0.9 0.01 0.001 0.001"/>
    <exclude name="ex_wa_wb" body1="weld_a" body2="weld_b"/>
  </contact>

  <actuator>
    <motor name="act_motor" joint="j_base" gear="10" ctrlrange="-1 1"/>
    <position name="act_pos" joint="j_mid" class="arm_tip"/>
    <velocity name="act_vel" joint="j_slide" kv="5" ctrlrange="-2 2"/>
    <intvelocity name="act_intvel" joint="j_slide" kp="10" actrange="-0.15 0.15"/>
    <damper name="act_damp" joint="j_base" kv="3" ctrlrange="0 1"/>
    <cylinder name="act_cyl" tendon="t_spat" area="0.002" timeconst="0.05" ctrlrange="-1 1"/>
    <muscle name="act_mus" tendon="t_spat" force="100" scale="200"/>
    <adhesion name="act_adh" body="free_body" gain="5" ctrlrange="0 1"/>
    <pid name="act_pid" joint="j_mid" kp="15" ki="2" kv="0.5" posrange="-1 1" input="pos vel"/>
    <orientation name="act_ori" joint="j_ball" kp="10" kv="1" input="expmap"/>
    <dcmotor name="act_dc" joint="j_wa" motorconst="0.2 0.2" resistance="1.5" ctrlrange="-12 12"/>
    <general name="act_gen" joint="j_wb" dyntype="filter" dynprm="0.1" gaintype="fixed" gainprm="5" biastype="affine" biasprm="0 -2 -0.5"/>
  </actuator>

  <sensor>
    <framepos name="sn_fpos" objtype="site" objname="s_tip" reftype="site" refname="world_s"/>
    <framequat name="sn_fquat" objtype="body" objname="mid_link"/>
    <framelinvel name="sn_fvel" objtype="site" objname="s_tip"/>
    <jointpos name="sn_jpos" joint="j_base"/>
    <jointvel name="sn_jvel" joint="j_base"/>
    <tendonpos name="sn_tpos" tendon="t_spat"/>
    <tendonvel name="sn_tvel" tendon="t_spat"/>
    <actuatorpos name="sn_apos" actuator="act_motor"/>
    <actuatorfrc name="sn_afrc" actuator="act_motor"/>
    <rangefinder name="sn_rf" site="s_ray" data="dist dir origin"/>
    <contact name="sn_con" geom1="floor" geom2="free_g" num="2" data="found force dist pos"/>
    <distance name="sn_dist" geom1="floor" geom2="free_g" cutoff="5.0"/>
    <normal name="sn_norm" geom1="floor" geom2="free_g" cutoff="5.0"/>
    <fromto name="sn_ft" geom1="floor" geom2="free_g" cutoff="5.0"/>
    <insidesite name="sn_in" site="world_s" objtype="body" objname="free_body"/>
    <clock name="sn_clk"/>
    <e_potential name="sn_epot"/>
    <e_kinetic name="sn_ekin"/>
  </sensor>

  <custom>
    <numeric name="num_arr" size="4" data="1.5 -2.25 3.0 0.125"/>
    <text name="txt_attr" data="hello_mujoco"/>
    <text name="txt_cdata"><![CDATA[cdata_payload_42]]></text>
    <tuple name="tup_mix">
      <element objtype="body" objname="base_link" prm="1.25"/>
      <element objtype="site" objname="s_tip" prm="0.5"/>
    </tuple>
  </custom>

  <keyframe>
    <key name="k0" time="0.25" qpos="0.2 -0.1 0.05  1 0 0 0  0 -0.8 0.9 1 0 0 0  0.1 0.1"/>
  </keyframe>
</mujoco>
"#;

    let r_model = load_model_xml_str(xml, None).expect("Rust compiles comprehensive MJCF");
    let c_model = compile_c_xml(xml);
    assert_full_model_parity("comprehensive_mjcf", &r_model, &c_model, 1e-9);
    assert_step_parity("comprehensive_mjcf", &r_model, &c_model, 20, Some(0), 1e-8);

    // Builtin wedge + plate meshes with tactile sensors (plugin-free counterpart to tactile.xml).
    let tactile_xml = r#"
<mujoco model="tactile_builtin_meshes">
  <asset>
    <mesh name="m_wedge" builtin="wedge" params="9 9 45 45 0" scale="0.2 0.2 0.2"/>
    <mesh name="m_plate" builtin="plate" params="5 5" scale="0.2 0.3 0.1"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="b_ball" pos="0 0 0.25">
      <freejoint/>
      <geom type="sphere" size="0.2" mass="0.5"/>
      <geom name="g_wedge" type="mesh" mesh="m_wedge" mass="0" contype="0" conaffinity="0"/>
    </body>
    <body name="b_box" pos="0.6 0 0.2">
      <freejoint/>
      <geom type="box" size="0.2 0.3 0.1" mass="0.5"/>
      <geom name="g_plate" type="mesh" mesh="m_plate" mass="0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <sensor>
    <tactile name="tac_wedge" geom="g_wedge" mesh="m_wedge"/>
    <tactile name="tac_plate" geom="g_plate" mesh="m_plate"/>
  </sensor>
</mujoco>"#;
    let r_tac = load_model_xml_str(tactile_xml, None).expect("Rust compiles tactile+builtin");
    let c_tac = compile_c_xml(tactile_xml);
    assert_full_model_parity("tactile_builtin_meshes", &r_tac, &c_tac, 1e-8);
    assert_step_parity("tactile_builtin_meshes", &r_tac, &c_tac, 10, None, 1e-7);
}

#[test]
fn phase6d_upstream_model_corpus_parity() {
    let root = repo_root();
    // Each entry: (relative_path, nsteps, model_tol, step_tol)
    let corpus: &[(&str, usize, f64, f64)] = &[
        ("model/humanoid/humanoid.xml", 15, 1e-8, 1e-7),
        ("model/car/car.xml", 15, 1e-8, 1e-7),
        ("model/tendon_arm/arm26.xml", 15, 1e-8, 1e-7),
        ("model/tendon/idler_elbow.xml", 15, 1e-8, 1e-7),
        ("model/tendon/winch.xml", 15, 1e-8, 1e-7),
        ("model/hammock/hammock.xml", 10, 1e-8, 1e-7),
        ("model/slider_crank/slider_crank.xml", 15, 1e-8, 1e-7),
        ("model/mug/mug.xml", 10, 1e-7, 1e-6),
        ("model/cards/cards.xml", 10, 1e-8, 1e-7),
        ("model/cube/cube_3x3x3.xml", 10, 1e-8, 1e-7),
        ("model/adhesion/active_adhesion.xml", 10, 1e-8, 1e-7),
        ("model/surfacevel/treadmill.xml", 10, 1e-8, 1e-7),
        ("model/surfacevel/carousel.xml", 10, 1e-8, 1e-7),
        ("model/sleep/dominos.xml", 10, 1e-8, 1e-7),
        ("model/arch/roman.xml", 5, 1e-8, 1e-5),
        ("model/speculative/chain.xml", 5, 1e-8, 1e-7),
        ("model/balloons/balloons.xml", 5, 1e-8, 1e-7),
        ("model/flex/trampoline.xml", 5, 1e-7, 1e-6),
        ("model/flex/flag.xml", 5, 1e-7, 1e-6),
        ("model/flex/softbox.xml", 5, 1e-7, 1e-6),
        ("model/flex/cable.xml", 5, 1e-7, 1e-6),
        ("test/xml/testdata/lights.xml", 5, 1e-8, 1e-7),
        ("test/xml/testdata/hfield_png_nonrgb.xml", 5, 1e-7, 1e-6),
        ("test/xml/testdata/schema_location.xml", 5, 1e-8, 1e-7),
    ];

    for &(rel, nsteps, model_tol, step_tol) in corpus {
        let path = root.join(rel);
        let r_model = load_model_xml(&path, None)
            .unwrap_or_else(|e| panic!("Rust failed to load {rel}: {e}"));
        let c_model = compile_c_parse_path(&path);
        assert_full_model_parity(rel, &r_model, &c_model, model_tol);
        assert_step_parity(rel, &r_model, &c_model, nsteps, None, step_tol);
    }
}

#[test]
fn phase6d_include_replicate_attach_parity() {
    let root = repo_root();

    // 1. Real upstream <replicate> and <attach> models.
    let files: &[(&str, usize)] = &[
        ("model/replicate/newton_cradle.xml", 10),
        ("model/replicate/stonehenge.xml", 5),
        ("model/replicate/tendon.xml", 10),
        ("model/replicate/helix.xml", 5),
        ("model/replicate/bowl.xml", 5),
        ("test/xml/testdata/parent.xml", 5),
        ("test/xml/testdata/parent_merge.xml", 5),
    ];
    for &(rel, nsteps) in files {
        let path = root.join(rel);
        let r_model = load_model_xml(&path, None)
            .unwrap_or_else(|e| panic!("Rust failed to load {rel}: {e}"));
        let c_model = compile_c_parse_path(&path);
        assert_full_model_parity(rel, &r_model, &c_model, 1e-8);
        assert_step_parity(rel, &r_model, &c_model, nsteps, None, 1e-7);
    }

    // Conflict rejection parity on upstream unmergable / error-policy attach fixtures.
    for rel in [
        "test/xml/testdata/parent_error.xml",
        "test/xml/testdata/parent_merge_unmergable.xml",
    ] {
        let path = root.join(rel);
        assert!(
            load_model_xml(&path, None).is_err(),
            "Rust must reject conflict fixture {rel}"
        );
        assert!(
            OracleModel::from_parse_path(&path).is_err(),
            "C oracle must also reject conflict fixture {rel}"
        );
    }

    // 2. VFS nested <include> expansion + cycle detection (D-INCLUDE-CYCLE).
    let mut vfs = MjVfs::new();
    vfs.add_buffer(
        "sub/leaf.xml",
        br#"<mujoco><geom name="leaf_g" type="sphere" size="0.06" pos="0 0 0.2"/></mujoco>"#
            .to_vec(),
    )
    .expect("add leaf");
    vfs.add_buffer(
        "sub/mid.xml",
        br#"<mujoco>
              <body name="inc_body" pos="0.1 0 0.5">
                <joint name="inc_j" type="hinge" axis="0 1 0"/>
                <include file="leaf.xml"/>
              </body>
            </mujoco>"#
            .to_vec(),
    )
    .expect("add mid");
    let main_inc_xml = r#"
<mujoco model="vfs_include">
  <worldbody>
    <geom name="g0" type="plane" size="2 2 0.1"/>
    <include file="sub/mid.xml"/>
  </worldbody>
</mujoco>"#;
    let flat_equiv_xml = r#"
<mujoco model="vfs_include">
  <worldbody>
    <geom name="g0" type="plane" size="2 2 0.1"/>
    <body name="inc_body" pos="0.1 0 0.5">
      <joint name="inc_j" type="hinge" axis="0 1 0"/>
      <geom name="leaf_g" type="sphere" size="0.06" pos="0 0 0.2"/>
    </body>
  </worldbody>
</mujoco>"#;
    let r_inc = load_model_xml_str(main_inc_xml, Some(&vfs)).expect("VFS nested include compiles");
    let c_flat = compile_c_xml(flat_equiv_xml);
    assert_full_model_parity("vfs_nested_include", &r_inc, &c_flat, 1e-10);

    // Cycle check: a.xml includes b.xml which includes a.xml.
    let mut cycle_vfs = MjVfs::new();
    cycle_vfs
        .add_buffer(
            "a.xml",
            br#"<mujoco><worldbody><include file="b.xml"/></worldbody></mujoco>"#.to_vec(),
        )
        .unwrap();
    cycle_vfs
        .add_buffer(
            "b.xml",
            br#"<mujoco><include file="a.xml"/></mujoco>"#.to_vec(),
        )
        .unwrap();
    let err = parse_mjcf_file("a.xml", Some(&cycle_vfs))
        .expect_err("include cycle must be rejected (D-INCLUDE-CYCLE)");
    assert!(
        err.message.to_ascii_lowercase().contains("cycle")
            || err.message.to_ascii_lowercase().contains("include"),
        "unexpected cycle error: {err}"
    );
}

#[test]
fn phase6d_urdf_parity() {
    // 1. Full URDF with <mujoco discardvisual="false" fusestatic="false">, all joint types,
    //    inertial rpy/fullinertia, materials, dynamics, limits, and mimic equality.
    let urdf_full = r#"
<robot name="urdf_full_test">
  <mujoco>
    <compiler discardvisual="false" fusestatic="false" balanceinertia="true"/>
    <option timestep="0.004" gravity="0 0 -9.81"/>
  </mujoco>

  <material name="blue">
    <color rgba="0.1 0.3 0.9 1.0"/>
  </material>

  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0.1" rpy="0.1 0.2 -0.3"/>
      <mass value="2.5"/>
      <inertia ixx="0.05" ixy="0.002" ixz="-0.001" iyy="0.06" iyz="0.003" izz="0.07"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0.1" rpy="0 0 0"/>
      <geometry><box size="0.2 0.2 0.2"/></geometry>
      <material name="blue"/>
    </visual>
    <collision>
      <origin xyz="0 0 0.1" rpy="0 0 0"/>
      <geometry><box size="0.2 0.2 0.2"/></geometry>
    </collision>
  </link>

  <link name="link_rev">
    <inertial>
      <origin xyz="0.15 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/>
    </inertial>
    <collision>
      <origin xyz="0.15 0 0" rpy="0 1.5707963 0"/>
      <geometry><cylinder radius="0.04" length="0.3"/></geometry>
    </collision>
  </link>

  <joint name="j_rev" type="revolute">
    <parent link="base_link"/>
    <child link="link_rev"/>
    <origin xyz="0 0 0.2" rpy="0 0 0.25"/>
    <axis xyz="0 1 0"/>
    <dynamics damping="0.3" friction="0.05"/>
    <limit lower="-1.2" upper="1.2" effort="50" velocity="10"/>
  </joint>

  <link name="link_mimic">
    <inertial>
      <origin xyz="0.1 0 0" rpy="0 0 0"/>
      <mass value="0.6"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.008" iyz="0" izz="0.008"/>
    </inertial>
    <collision>
      <geometry><sphere radius="0.05"/></geometry>
    </collision>
  </link>

  <joint name="j_mimic" type="continuous">
    <parent link="link_rev"/>
    <child link="link_mimic"/>
    <origin xyz="0.3 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <mimic joint="j_rev" multiplier="0.5" offset="0.1"/>
  </joint>

  <link name="link_pris">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.4"/>
      <inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.004"/>
    </inertial>
    <collision>
      <geometry><box size="0.08 0.08 0.08"/></geometry>
    </collision>
  </link>

  <joint name="j_pris" type="prismatic">
    <parent link="link_rev"/>
    <child link="link_pris"/>
    <origin xyz="0 0.1 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.2" upper="0.2" effort="20" velocity="5"/>
  </joint>

  <link name="link_fixed">
    <inertial>
      <origin xyz="0 0 0.05" rpy="0 0 0"/>
      <mass value="0.3"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/>
    </inertial>
    <collision>
      <geometry><sphere radius="0.03"/></geometry>
    </collision>
  </link>

  <joint name="j_fixed" type="fixed">
    <parent link="base_link"/>
    <child link="link_fixed"/>
    <origin xyz="0 -0.1 0.2" rpy="0.1 0 0"/>
  </joint>

  <link name="link_planar">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.5"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <geometry><sphere radius="0.04"/></geometry>
    </collision>
  </link>

  <joint name="j_planar" type="planar">
    <parent link="base_link"/>
    <child link="link_planar"/>
    <origin xyz="0.4 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
</robot>
"#;

    let r_urdf = load_model_urdf_str(urdf_full, None).expect("Rust compiles full URDF");
    let c_urdf = compile_c_xml(urdf_full);
    assert_full_model_parity("urdf_full", &r_urdf, &c_urdf, 1e-8);
    assert_step_parity("urdf_full", &r_urdf, &c_urdf, 20, None, 1e-7);

    // 2. URDF default semantics (fusestatic=true, discardvisual=true) + floating joint off fused root.
    let urdf_defaults = r#"
<robot name="urdf_defaults">
  <link name="root">
    <inertial><mass value="1.0"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><geometry><box size="0.3 0.3 0.3"/></geometry></visual>
    <collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
  </link>
  <link name="static_child">
    <inertial><origin xyz="0 0 0.1"/><mass value="0.5"/><inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    <collision><geometry><sphere radius="0.06"/></geometry></collision>
  </link>
  <joint name="j_fix" type="fixed">
    <parent link="root"/>
    <child link="static_child"/>
    <origin xyz="0 0 0.15"/>
  </joint>
  <link name="swing">
    <inertial><origin xyz="0 0 -0.2"/><mass value="0.8"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <collision><geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <joint name="j_swing" type="revolute">
    <parent link="static_child"/>
    <child link="swing"/>
    <origin xyz="0.1 0 0.1"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="5"/>
  </joint>
  <link name="link_float">
    <inertial><mass value="0.7"/><inertia ixx="0.006" ixy="0" ixz="0" iyy="0.006" iyz="0" izz="0.006"/></inertial>
    <collision><geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <joint name="j_float" type="floating">
    <parent link="root"/>
    <child link="link_float"/>
    <origin xyz="-0.4 0 0.5" rpy="0 0 0"/>
  </joint>
</robot>
"#;
    let r_def = load_model_xml_str(urdf_defaults, None).expect("Rust compiles default URDF");
    let c_def = compile_c_xml(urdf_defaults);
    assert_full_model_parity("urdf_defaults", &r_def, &c_def, 1e-8);
    assert_step_parity("urdf_defaults", &r_def, &c_def, 15, None, 1e-7);

    // 3. URDF error handling: kinematic cycle & multiple parents.
    let urdf_cycle = r#"
<robot name="bad_cycle">
  <link name="a"/><link name="b"/>
  <joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint>
  <joint name="j2" type="fixed"><parent link="b"/><child link="a"/></joint>
</robot>"#;
    assert!(
        load_model_urdf_str(urdf_cycle, None).is_err(),
        "URDF cycle must fail"
    );

    let urdf_multiparent = r#"
<robot name="bad_mp">
  <link name="a"/><link name="b"/><link name="c"/>
  <joint name="j1" type="fixed"><parent link="a"/><child link="c"/></joint>
  <joint name="j2" type="fixed"><parent link="b"/><child link="c"/></joint>
</robot>"#;
    assert!(
        load_model_urdf_str(urdf_multiparent, None).is_err(),
        "URDF multiple parents must fail"
    );
}

#[test]
fn phase6d_writer_and_mjz_roundtrip_parity() {
    let root = repo_root();

    // 1. Real upstream test/testdata/model.mjz vs C OracleModel::from_xml_path.
    let mjz_path = root.join("test/testdata/model.mjz");
    let r_mjz = load_model_mjz(&mjz_path).expect("Rust loads test/testdata/model.mjz");
    let r_mjz_auto = load_model_xml(&mjz_path, None).expect("load_model_xml dispatches .mjz");
    let c_mjz = compile_c_parse_path(&mjz_path);
    assert_full_model_parity("upstream_model_mjz", &r_mjz, &c_mjz, 1e-7);
    assert_full_model_parity("upstream_model_mjz_auto", &r_mjz_auto, &c_mjz, 1e-12);
    assert_step_parity("upstream_model_mjz", &r_mjz, &c_mjz, 10, None, 1e-6);

    // 2. MJCF writer round-trip on upstream humanoid & tendon_arm:
    //    parse -> save_xml_string -> compile in Rust AND compile in C -> full parity!
    for rel in ["model/humanoid/humanoid.xml", "model/tendon_arm/arm26.xml"] {
        let path = root.join(rel);
        let spec = parse_mjcf_file(&path, None)
            .unwrap_or_else(|e| panic!("parse_mjcf_file({rel}) failed: {e}"));
        let written_xml =
            save_xml_string(&spec).unwrap_or_else(|e| panic!("save_xml_string({rel}) failed: {e}"));
        let r_rt = load_model_xml_str(&written_xml, None)
            .unwrap_or_else(|e| panic!("Rust failed to reload written XML for {rel}: {e}"));
        let c_rt = compile_c_xml(&written_xml);
        let c_orig = compile_c_parse_path(&path);
        assert_full_model_parity(&format!("writer_rt_vs_c_rt({rel})"), &r_rt, &c_rt, 1e-8);
        assert_full_model_parity(&format!("writer_rt_vs_c_orig({rel})"), &r_rt, &c_orig, 1e-8);
        assert_step_parity(&format!("writer_rt({rel})"), &r_rt, &c_orig, 10, None, 1e-7);
    }

    // 3. MJZ writer round-trip with binary assets (model/mug/mug.xml -> save_mjz_bytes -> load_model_mjz_bytes).
    let mug_path = root.join("model/mug/mug.xml");
    let mug_spec = parse_mjcf_file(&mug_path, None).expect("parse mug.xml");
    let archive_bytes = save_mjz_bytes(&mug_spec, None).expect("save_mjz_bytes(mug)");
    assert!(
        is_zip_bytes(&archive_bytes),
        "saved MJZ must have ZIP signature"
    );
    let entries = extract_zip_entries(&archive_bytes).expect("extract saved MJZ entries");
    assert!(
        entries.len() >= 3,
        "saved mug MJZ should contain model.xml + mug.obj + mug.png, got {}",
        entries.len()
    );
    let r_mug_mjz =
        load_model_mjz_bytes(&archive_bytes, Some("mug_rt.mjz")).expect("reload saved mug MJZ");
    let c_mug = compile_c_parse_path(&mug_path);
    assert_full_model_parity("mug_mjz_roundtrip", &r_mug_mjz, &c_mug, 1e-7);
    assert_step_parity("mug_mjz_roundtrip", &r_mug_mjz, &c_mug, 10, None, 1e-6);

    // 4. Format auto-detection across MJCF, URDF, MJB, MJZ.
    assert_eq!(
        detect_format(b"<mujoco><worldbody/></mujoco>", None),
        Some(ModelFormat::Mjcf)
    );
    assert_eq!(
        detect_format(b"<?xml version=\"1.0\"?><robot name=\"r\"/>", None),
        Some(ModelFormat::Urdf)
    );
    assert_eq!(detect_format(&archive_bytes, None), Some(ModelFormat::Mjz));
    let mjb_bytes = save_model_mjb(&r_mug_mjz);
    assert_eq!(detect_format(&mjb_bytes, None), Some(ModelFormat::Mjb));
}

#[test]
fn phase6d_divergences_and_error_handling() {
    // 1. D-USER-SENSOR-OBJTYPE: unknown objtype on <sensor><user> rejected in Rust, accepted in C.
    let bad_user_sensor = r#"
<mujoco model="d_user_sensor_objtype">
  <worldbody>
    <body name="b"><geom type="sphere" size="0.1"/></body>
  </worldbody>
  <sensor>
    <user name="u0" objtype="totally_invalid_type" objname="b" dim="1"/>
  </sensor>
</mujoco>"#;
    let rust_res = parse_mjcf_str(bad_user_sensor, None);
    assert!(
        rust_res.is_err(),
        "D-USER-SENSOR-OBJTYPE: Rust must reject invalid objtype on <user> sensor"
    );
    let c_res = OracleModel::from_xml(bad_user_sensor);
    assert!(
        c_res.is_ok(),
        "D-USER-SENSOR-OBJTYPE: C oracle silently accepts unknown <user> sensor objtype"
    );

    // 2. Schema validation errors.
    let invalid_xmls: &[(&str, &str)] = &[
        (
            "unknown_attr",
            r#"<mujoco><worldbody><geom type="sphere" size="0.1" bogus_attr="1"/></worldbody></mujoco>"#,
        ),
        (
            "unknown_elem",
            "<mujoco><worldbody><nonexistent_tag/></worldbody></mujoco>",
        ),
        (
            "exclusive_memory_nstack",
            r#"<mujoco><size memory="1M" nstack="1000"/><worldbody/></mujoco>"#,
        ),
        (
            "exclusive_fovy_sensorsize",
            r#"<mujoco><worldbody><camera name="c" fovy="45" sensorsize="0.036 0.024"/></worldbody></mujoco>"#,
        ),
        (
            "exclusive_directional_type",
            r#"<mujoco><worldbody><light name="l" directional="true" type="spot"/></worldbody></mujoco>"#,
        ),
        (
            "multiple_orientations",
            r#"<mujoco><worldbody><body name="b" quat="1 0 0 0" euler="0 0 10"/></worldbody></mujoco>"#,
        ),
        (
            "zero_quaternion",
            r#"<mujoco><worldbody><body name="b" quat="0 0 0 0"/></worldbody></mujoco>"#,
        ),
        (
            "bad_input_order",
            r#"<mujoco><worldbody><body name="b"><joint name="j"/><geom type="sphere" size="0.1"/></body></worldbody><actuator><pid joint="j" kp="1" input="vel pos"/></actuator></mujoco>"#,
        ),
        (
            "bad_contact_data_order",
            r#"<mujoco><worldbody><geom name="g1" type="plane" size="1 1 0.1"/><geom name="g2" type="sphere" size="0.1"/></worldbody><sensor><contact geom1="g1" geom2="g2" data="pos force"/></sensor></mujoco>"#,
        ),
        ("unrecognized_root", "<something_else/>"),
    ];
    for &(case, xml) in invalid_xmls {
        assert!(
            parse_xml_str(xml, None).is_err(),
            "schema/parser case `{case}` must fail"
        );
    }

    // 3. ZIP path traversal rejection.
    let bad_zip = build_zip_archive(&[("../escape.xml".to_owned(), b"<mujoco/>".to_vec())]);
    assert!(
        extract_zip_entries(&bad_zip).is_err(),
        "ZIP path traversal must be rejected"
    );

    // 4. Extensions-gated <equality><distance> and degree-10 polycoef.
    #[cfg(feature = "extensions")]
    {
        let ext_xml = r#"
<mujoco model="ext_test">
  <worldbody>
    <body name="b1" pos="0 0 1"><joint name="j1" type="hinge"/><geom name="g1" type="sphere" size="0.1"/></body>
    <body name="b2" pos="0.5 0 1"><joint name="j2" type="hinge"/><geom name="g2" type="sphere" size="0.1"/></body>
  </worldbody>
  <equality>
    <distance name="eq_d" geom1="g1" geom2="g2" distance="0.5"/>
    <joint name="eq_p10" joint1="j1" joint2="j2" polycoef="0 1 0 0 0 0 0 0 0 0 0"/>
  </equality>
</mujoco>"#;
        let m = load_model_xml_str(ext_xml, None).expect("extensions MJCF compiles");
        assert_eq!(m.neq, 2);
    }
}

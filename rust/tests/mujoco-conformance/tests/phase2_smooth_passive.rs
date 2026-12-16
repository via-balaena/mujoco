#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

//! Phase 2 differential conformance suite comparing pure-Rust smooth dynamics, tendon wrapping,
//! passive forces (springs, dampers, gravity compensation, inertia-box & ellipsoid fluid models,
//! 1D/2D/3D/trilinear/quadratic/cage flex elasticity, plasticity), actuation (fixed, affine,
//! Hill-type muscle, PID, DC motor, `SO(3)`, control delays), Jacobians, spatial velocities and
//! accelerations, sleep/wake cycles, `set_const` / `set_const_groups`, and intentional safety/math
//! divergences (`D-WORLD-CFRC-INT`, `D-FLEX-WAKE`, `D-HISTORY-NEGATIVE-NSAMPLE`) against the
//! in-tree C MuJoCo 4.1.1 oracle (`build/lib/libmujoco`).

use std::path::{Path, PathBuf};

use mujoco::{
    MjContact, MjData, MjModel, ObjType, Real, SCGROUP_ALL, SCGROUP_FIXED, SCGROUP_INERT0,
    SCGROUP_KIN0, SCGROUP_SPRING, SameFrame, check_acc, check_pos, check_vel,
    core_util::{
        actuator_armature, actuator_damping, angmom_mat, jac, jac_body, jac_body_com, jac_dif_pair,
        jac_dot, jac_dot_sparse, jac_geom, jac_point_axis, jac_site, jac_subtree_com, jac_sum,
        local_2_global, merge_chain, object_acceleration, object_velocity, tendon_cable,
    },
    energy_pos, energy_vel, factor_m, forward, fwd_acceleration, fwd_actuation, fwd_kinematics,
    fwd_velocity, load_model_mjb, make_data, make_m, next_activation, rne, rne_post_constraint,
    save_model_mjb, set_const, set_const_groups,
    sleep::{sleep_cycle, sleep_state, update_sleep, wake_collision, wake_island},
    solve_m2,
    spatial::transform_spatial,
    subtree_vel,
    support::{history_init, history_insert, history_read, integrate_pos},
    tendon_bias, tendon_dot, transmission,
};
use mujoco_sys_oracle::{OracleData, OracleModel, c_ops};
use mujoco_types::{ParityMode, WarningType, compare_real, compare_real_slice, f64_to_real};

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

/// Deterministic zero-dependency PRNG in `[-1.0, 1.0]`.
struct DetRng(u64);

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_f64(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64);
        2.0 * bits - 1.0
    }

    fn vec(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| scale * self.next_f64()).collect()
    }
}

fn to_reals(xs: &[f64]) -> Vec<Real> {
    xs.iter().copied().map(f64_to_real).collect()
}

fn assert_slice_parity(label: &str, field: &str, rust: &[Real], oracle: &[f64]) {
    let oracle_r = to_reals(oracle);
    let tag = format!("{label}::{field}");
    compare_real_slice(&tag, rust, &oracle_r, ParityMode::default())
        .unwrap_or_else(|e| panic!("{tag} mismatch: {e}"));
}

fn assert_scalar_parity(label: &str, field: &str, rust: Real, oracle: f64) {
    let tag = format!("{label}::{field}");
    compare_real(&tag, 0, rust, f64_to_real(oracle), ParityMode::default())
        .unwrap_or_else(|e| panic!("{tag} mismatch: {e}"));
}

fn load_pair_from_xml(xml: &str) -> (OracleModel, MjModel) {
    let c_model = OracleModel::from_xml(xml).expect("C from_xml");
    let mjb = c_model.to_mjb_bytes().expect("C to_mjb_bytes");
    let r_model = load_model_mjb(&mjb).expect("Rust load_model_mjb");
    (c_model, r_model)
}

fn load_pair_from_path(rel_path: &str) -> (OracleModel, MjModel) {
    let path = repo_root().join(rel_path);
    let c_model = OracleModel::from_xml_path(&path)
        .unwrap_or_else(|e| panic!("C from_xml_path({rel_path}) failed: {e}"));
    let mjb = c_model.to_mjb_bytes().expect("C to_mjb_bytes");
    let r_model = load_model_mjb(&mjb).expect("Rust load_model_mjb");
    (c_model, r_model)
}

/// Perturb `(c_data, r_data)` identically with non-trivial `qpos` (manifold-integrated so all
/// free/ball quaternions remain unit-normalized), `qvel`, `ctrl`, `act`, `qfrc_applied`,
/// `xfrc_applied`, and `mocap_pos`/`mocap_quat`.
fn perturb_data_pair(
    rng: &mut DetRng,
    c_model: &OracleModel,
    r_model: &MjModel,
    c_data: &mut OracleData<'_>,
    r_data: &mut MjData,
    pos_step: f64,
    vel_scale: f64,
) {
    let nv = usize::try_from(r_model.nv).expect("nv");
    let nu = usize::try_from(r_model.nu).expect("nu");
    let na = usize::try_from(r_model.na).expect("na");
    let nbody = usize::try_from(r_model.nbody).expect("nbody");
    let nmocap = usize::try_from(r_model.nmocap).expect("nmocap");

    if nv > 0 {
        let dq = rng.vec(nv, 1.0);
        let dq_r = to_reals(&dq);
        c_model.integrate_pos(c_data.qpos_mut(), &dq, pos_step);
        integrate_pos(r_model, &mut r_data.qpos, &dq_r, f64_to_real(pos_step));

        let qv = rng.vec(nv, vel_scale);
        c_data.qvel_mut().copy_from_slice(&qv);
        r_data.qvel.copy_from_slice(&to_reals(&qv));

        let qf = rng.vec(nv, 0.35);
        c_data.qfrc_applied_mut().copy_from_slice(&qf);
        r_data.qfrc_applied.copy_from_slice(&to_reals(&qf));
    }
    if nu > 0 {
        let ctrl = rng.vec(nu, 0.8);
        c_data.ctrl_mut().copy_from_slice(&ctrl);
        r_data.ctrl.copy_from_slice(&to_reals(&ctrl));
    }
    if na > 0 {
        let act: Vec<f64> = (0..na).map(|_| 0.5 + 0.3 * rng.next_f64()).collect();
        c_data.act_mut().copy_from_slice(&act);
        r_data.act.copy_from_slice(&to_reals(&act));
    }
    if nbody > 1 {
        let mut xf = vec![0.0_f64; 6 * nbody];
        for v in &mut xf[6..] {
            *v = 0.25 * rng.next_f64();
        }
        c_data.xfrc_applied_mut().copy_from_slice(&xf);
        r_data.xfrc_applied.copy_from_slice(&to_reals(&xf));
    }
    if nmocap > 0 {
        let mp = rng.vec(3 * nmocap, 0.2);
        for (k, &delta) in mp.iter().enumerate() {
            c_data.mocap_pos_mut()[k] += delta;
            r_data.mocap_pos[k] += f64_to_real(delta);
        }
        for m in 0..nmocap {
            let mut q = [
                1.0 + 0.1 * rng.next_f64(),
                0.2 * rng.next_f64(),
                0.2 * rng.next_f64(),
                0.2 * rng.next_f64(),
            ];
            let nrm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            for c in &mut q {
                *c /= nrm;
            }
            c_data.mocap_quat_mut()[4 * m..4 * m + 4].copy_from_slice(&q);
            r_data.mocap_quat[4 * m..4 * m + 4].copy_from_slice(&to_reals(&q));
        }
    }
}

/// Run the full Phase 2 smooth pipeline (`fwd_kinematics`, `make_m`, `factor_m`, `transmission`,
/// `fwd_velocity`, `fwd_actuation`, `fwd_acceleration`, `qacc = qacc_smooth`, `energy_pos`,
/// `energy_vel`, `subtree_vel`, `rne_post_constraint`) in both C and Rust and compare all 44
/// Phase 2 `MjData` outputs bitwise (`0` ULP on `macos-aarch64`).
fn run_and_assert_smooth_pipeline_parity(
    label: &str,
    r_model: &MjModel,
    c_data: &mut OracleData<'_>,
    r_data: &mut MjData,
) {
    // Position-stage smooth pipeline
    c_data.fwd_kinematics();
    c_data.make_m();
    c_data.factor_m();
    c_data.transmission();

    fwd_kinematics(r_model, r_data);
    make_m(r_model, r_data);
    factor_m(r_model, r_data);
    transmission(r_model, r_data);

    // Velocity, actuation, acceleration, energy, subtree momentum, post-constraint RNE
    c_data.fwd_velocity();
    c_data.fwd_actuation();
    c_data.fwd_acceleration();
    let qacc_c = c_data.qacc_smooth().to_vec();
    c_data.qacc_mut().copy_from_slice(&qacc_c);
    c_data.energy_pos();
    c_data.energy_vel();
    c_data.subtree_vel();
    c_data.rne_post_constraint();

    fwd_velocity(r_model, r_data);
    fwd_actuation(r_model, r_data);
    fwd_acceleration(r_model, r_data);
    r_data.qacc.copy_from_slice(&r_data.qacc_smooth);
    energy_pos(r_model, r_data);
    energy_vel(r_model, r_data);
    subtree_vel(r_model, r_data);
    rne_post_constraint(r_model, r_data);

    // 1. Sleep index arrays
    assert_eq!(
        (
            r_data.ntree_awake,
            r_data.nbody_awake,
            r_data.nparent_awake,
            r_data.nv_awake
        ),
        c_data.awake_counts(),
        "{label}::awake_counts"
    );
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
    let nb_awake = r_data.nbody_awake as usize;
    let np_awake = r_data.nparent_awake as usize;
    let nv_awake = r_data.nv_awake as usize;
    assert_eq!(
        &r_data.body_awake_ind[..nb_awake],
        &c_data.body_awake_ind()[..nb_awake],
        "{label}::body_awake_ind"
    );
    assert_eq!(
        &r_data.parent_awake_ind[..np_awake],
        &c_data.parent_awake_ind()[..np_awake],
        "{label}::parent_awake_ind"
    );
    assert_eq!(
        &r_data.dof_awake_ind[..nv_awake],
        &c_data.dof_awake_ind()[..nv_awake],
        "{label}::dof_awake_ind"
    );

    // 2. Kinematics, CoM, cameras, lights
    assert_slice_parity(label, "xpos", &r_data.xpos, c_data.xpos());
    assert_slice_parity(label, "xquat", &r_data.xquat, c_data.xquat());
    assert_slice_parity(label, "xmat", &r_data.xmat, c_data.xmat());
    assert_slice_parity(label, "xipos", &r_data.xipos, c_data.xipos());
    assert_slice_parity(label, "xiquat", &r_data.xiquat, c_data.xiquat());
    assert_slice_parity(label, "ximat", &r_data.ximat, c_data.ximat());
    assert_slice_parity(label, "xanchor", &r_data.xanchor, c_data.xanchor());
    assert_slice_parity(label, "xaxis", &r_data.xaxis, c_data.xaxis());
    assert_slice_parity(label, "geom_xpos", &r_data.geom_xpos, c_data.geom_xpos());
    assert_slice_parity(label, "geom_xquat", &r_data.geom_xquat, c_data.geom_xquat());
    assert_slice_parity(label, "geom_xmat", &r_data.geom_xmat, c_data.geom_xmat());
    assert_slice_parity(label, "site_xpos", &r_data.site_xpos, c_data.site_xpos());
    assert_slice_parity(label, "site_xquat", &r_data.site_xquat, c_data.site_xquat());
    assert_slice_parity(label, "site_xmat", &r_data.site_xmat, c_data.site_xmat());
    assert_slice_parity(label, "cam_xpos", &r_data.cam_xpos, c_data.cam_xpos());
    assert_slice_parity(label, "cam_xmat", &r_data.cam_xmat, c_data.cam_xmat());
    assert_slice_parity(label, "light_xpos", &r_data.light_xpos, c_data.light_xpos());
    assert_slice_parity(label, "light_xdir", &r_data.light_xdir, c_data.light_xdir());
    assert_slice_parity(
        label,
        "subtree_com",
        &r_data.subtree_com,
        c_data.subtree_com(),
    );
    assert_slice_parity(label, "cdof", &r_data.cdof, c_data.cdof());
    assert_slice_parity(label, "cinert", &r_data.cinert, c_data.cinert());

    // 3. Flex geometry, dynamic BVH, and edge Jacobians
    assert_slice_parity(
        label,
        "flexvert_xpos",
        &r_data.flexvert_xpos,
        c_data.flexvert_xpos(),
    );
    assert_slice_parity(
        label,
        "flexelem_aabb",
        &r_data.flexelem_aabb,
        c_data.flexelem_aabb(),
    );
    assert_slice_parity(
        label,
        "flexedge_length",
        &r_data.flexedge_length,
        c_data.flexedge_length(),
    );
    assert_slice_parity(label, "flexedge_J", &r_data.flexedge_J, c_data.flexedge_j());
    assert_slice_parity(
        label,
        "bvh_aabb_dyn",
        &r_data.bvh_aabb_dyn,
        c_data.bvh_aabb_dyn(),
    );

    // 4. Fixed & spatial tendons + obstacle wrapping
    assert_eq!(
        r_data.ten_wrapadr,
        c_data.ten_wrapadr(),
        "{label}::ten_wrapadr"
    );
    assert_eq!(
        r_data.ten_wrapnum,
        c_data.ten_wrapnum(),
        "{label}::ten_wrapnum"
    );
    assert_slice_parity(label, "ten_length", &r_data.ten_length, c_data.ten_length());
    assert_slice_parity(label, "ten_J", &r_data.ten_J, c_data.ten_j());
    for t in 0..usize::try_from(r_model.ntendon).expect("ntendon") {
        let wadr = r_data.ten_wrapadr[t] as usize;
        let wnum = r_data.ten_wrapnum[t] as usize;
        if wnum > 0 {
            assert_eq!(
                &r_data.wrap_obj[wadr..wadr + wnum],
                &c_data.wrap_obj()[wadr..wadr + wnum],
                "{label}::wrap_obj[tendon={t}]"
            );
            assert_slice_parity(
                label,
                &format!("wrap_xpos[tendon={t}]"),
                &r_data.wrap_xpos[3 * wadr..3 * (wadr + wnum)],
                &c_data.wrap_xpos()[3 * wadr..3 * (wadr + wnum)],
            );
        }
    }

    // 5. Actuator transmissions (sparse rows)
    assert_slice_parity(
        label,
        "actuator_length",
        &r_data.actuator_length,
        c_data.actuator_length(),
    );
    assert_eq!(
        r_data.moment_rownnz,
        c_data.moment_rownnz(),
        "{label}::moment_rownnz"
    );
    assert_eq!(
        r_data.moment_rowadr,
        c_data.moment_rowadr(),
        "{label}::moment_rowadr"
    );
    for out in 0..usize::try_from(r_model.nout).expect("nout") {
        let radr = r_data.moment_rowadr[out] as usize;
        let rnnz = r_data.moment_rownnz[out] as usize;
        if rnnz > 0 {
            assert_eq!(
                &r_data.moment_colind[radr..radr + rnnz],
                &c_data.moment_colind()[radr..radr + rnnz],
                "{label}::moment_colind[out={out}]"
            );
            assert_slice_parity(
                label,
                &format!("actuator_moment[out={out}]"),
                &r_data.actuator_moment[radr..radr + rnnz],
                &c_data.actuator_moment()[radr..radr + rnnz],
            );
        }
    }

    // 6. CRB, sparse inertia M, and L^T * D * L factorization
    assert_slice_parity(label, "crb", &r_data.crb, c_data.crb_slice());
    assert_slice_parity(label, "M", &r_data.M, c_data.m_csr());
    assert_slice_parity(label, "qLD", &r_data.qLD, c_data.q_ld());
    assert_slice_parity(label, "qLDiagInv", &r_data.qLDiagInv, c_data.q_ldiag_inv());

    // 7. Velocities, passive forces, and RNE bias
    assert_slice_parity(
        label,
        "flexedge_velocity",
        &r_data.flexedge_velocity,
        c_data.flexedge_velocity(),
    );
    assert_slice_parity(
        label,
        "ten_velocity",
        &r_data.ten_velocity,
        c_data.ten_velocity(),
    );
    assert_slice_parity(
        label,
        "actuator_velocity",
        &r_data.actuator_velocity,
        c_data.actuator_velocity(),
    );
    assert_slice_parity(label, "cvel", &r_data.cvel, c_data.cvel());
    assert_slice_parity(label, "cdof_dot", &r_data.cdof_dot, c_data.cdof_dot());
    assert_slice_parity(
        label,
        "qfrc_spring",
        &r_data.qfrc_spring,
        c_data.qfrc_spring(),
    );
    assert_slice_parity(
        label,
        "qfrc_damper",
        &r_data.qfrc_damper,
        c_data.qfrc_damper(),
    );
    assert_slice_parity(
        label,
        "qfrc_gravcomp",
        &r_data.qfrc_gravcomp,
        c_data.qfrc_gravcomp(),
    );
    assert_slice_parity(label, "qfrc_fluid", &r_data.qfrc_fluid, c_data.qfrc_fluid());
    assert_slice_parity(
        label,
        "qfrc_passive",
        &r_data.qfrc_passive,
        c_data.qfrc_passive(),
    );
    assert_slice_parity(label, "qfrc_bias", &r_data.qfrc_bias, c_data.qfrc_bias());

    // 8. Actuation & smooth unconstrained acceleration
    assert_slice_parity(label, "act_dot", &r_data.act_dot, c_data.act_dot());
    assert_slice_parity(
        label,
        "actuator_force",
        &r_data.actuator_force,
        c_data.actuator_force(),
    );
    assert_slice_parity(
        label,
        "qfrc_actuator",
        &r_data.qfrc_actuator,
        c_data.qfrc_actuator(),
    );
    assert_slice_parity(
        label,
        "qfrc_smooth",
        &r_data.qfrc_smooth,
        c_data.qfrc_smooth(),
    );
    assert_slice_parity(
        label,
        "qacc_smooth",
        &r_data.qacc_smooth,
        c_data.qacc_smooth(),
    );

    // 9. Energy, subtree linear velocity & angular momentum, post-constraint RNE
    assert_slice_parity(label, "energy", &r_data.energy, &c_data.energy());
    assert_slice_parity(
        label,
        "subtree_linvel",
        &r_data.subtree_linvel,
        c_data.subtree_linvel(),
    );
    assert_slice_parity(
        label,
        "subtree_angmom",
        &r_data.subtree_angmom,
        c_data.subtree_angmom(),
    );
    assert_slice_parity(label, "cacc", &r_data.cacc, c_data.cacc());
    assert_slice_parity(label, "cfrc_ext", &r_data.cfrc_ext, c_data.cfrc_ext());
    if r_data.cfrc_int.len() > 6 {
        // Non-world body interaction wrenches match C bitwise; `cfrc_int[0..6]` implements the
        // `D-WORLD-CFRC-INT` reference-point shift verified in `world_cfrc_int_shifts_root_wrenches_to_world_com`.
        assert_slice_parity(
            label,
            "cfrc_int[1..]",
            &r_data.cfrc_int[6..],
            &c_data.cfrc_int()[6..],
        );
    }
}

#[test]
fn upstream_models_smooth_pipeline_matches_c_oracle_bitwise() {
    const UPSTREAM_MODELS: &[&str] = &[
        "model/humanoid/humanoid.xml",
        "model/tendon_arm/arm26.xml",
        "model/tendon/idler_elbow.xml",
        "model/tendon/winch.xml",
        "model/slider_crank/slider_crank.xml",
        "model/car/car.xml",
        "model/balloons/balloons.xml",
        "model/sleep/dominos.xml",
        "model/sleep/humanoid.xml",
        "model/flex/cable.xml",
        "model/flex/curved_rods.xml",
        "model/flex/flag.xml",
        "model/flex/jelly.xml",
        "model/flex/trilinear.xml",
        "model/flex/quadratic.xml",
        "model/flex/bunny_shell.xml",
        "model/plastic/torsion.xml",
        "model/plastic/paper.xml",
        "model/plastic/clay.xml",
    ];

    let mut rng = DetRng::new(0xFA5E_0002);
    for &rel_path in UPSTREAM_MODELS {
        let (c_model, r_model) = load_pair_from_path(rel_path);

        // Pass 0: default initial state
        let mut c_data = c_model.make_data().expect("C make_data");
        let mut r_data = make_data(&r_model);
        run_and_assert_smooth_pipeline_parity(
            &format!("{rel_path}@init"),
            &r_model,
            &mut c_data,
            &mut r_data,
        );

        // Pass 1 & 2: two independent perturbed configurations & velocities
        for trial in 0..2 {
            let mut c_data = c_model.make_data().expect("C make_data");
            let mut r_data = make_data(&r_model);
            perturb_data_pair(
                &mut rng,
                &c_model,
                &r_model,
                &mut c_data,
                &mut r_data,
                0.08,
                0.6,
            );
            run_and_assert_smooth_pipeline_parity(
                &format!("{rel_path}@trial{trial}"),
                &r_model,
                &mut c_data,
                &mut r_data,
            );
        }
    }
}

const PHASE2_ACTUATION_FLUID_XML: &str = r#"
<mujoco model="phase2_actuation_fluid_synthetic">
  <option timestep="0.005" gravity="0.2 -0.3 -9.81" wind="1.4 -0.9 0.5"
          density="1.225" viscosity="0.00018">
    <flag constraint="disable" energy="enable"/>
  </option>

  <worldbody>
    <light name="spot_track" mode="trackcom" target="arm_tip" pos="0 0 3" dir="0 0 -1"/>
    <camera name="cam_target" mode="targetbodycom" target="floater" pos="2 -2 1.5"/>
    <site name="anchor0" pos="0 0 1.8"/>
    <site name="pulley_anchor" pos="0.4 0.2 1.6"/>

    <body name="mocap_beacon" mocap="true" pos="-0.5 0.4 1.3" quat="0.9238795 0 0.3826834 0">
      <site name="beacon_site" pos="0.05 0 0"/>
    </body>

    <body name="floater" pos="-0.4 0.1 1.1" gravcomp="0.65">
      <freejoint name="floater_free"/>
      <geom name="ellip_wing" type="ellipsoid" size="0.22 0.11 0.05" mass="1.4"
            fluidshape="ellipsoid" fluidcoef="0.6 0.2 1.3 1.1 0.9"/>
      <site name="floater_site" pos="0.1 0.05 0"/>
    </body>

    <body name="arm_base" pos="0.3 -0.2 1.0" gravcomp="1.0">
      <joint name="base_yaw" type="hinge" axis="0 0 1" stiffness="6.0" damping="0.35"
             springref="0.15" actuatorgravcomp="true"
             actuatorfrcrange="-15 15" actuatorfrclimited="true"/>
      <geom name="base_box" type="box" size="0.12 0.08 0.06" mass="1.8"/>
      <geom name="wrap_cyl" type="cylinder" pos="0.2 0 0" size="0.06 0.15" mass="0.4"/>
      <site name="wrap_side" pos="0.2 0.12 0"/>
      <site name="base_site" pos="0.05 0 0"/>

      <body name="arm_mid" pos="0.35 0 0">
        <joint name="mid_ball" type="ball" stiffness="3.5" damping="0.25"/>
        <geom name="wrap_sph" type="sphere" pos="0.15 0 0" size="0.055" mass="0.6"/>
        <site name="mid_site" pos="0.25 0 0.03"/>

        <body name="arm_tip" pos="0.35 0 0">
          <joint name="tip_hinge" type="hinge" axis="0 1 0" stiffness="4.0" damping="0.2"
                 armature="0.03"/>
          <joint name="tip_slide" type="slide" axis="1 0 0" stiffness="10.0" damping="0.5"
                 armature="0.02"/>
          <geom name="tip_cap" type="capsule" fromto="0 0 0 0.25 0 0" size="0.035" mass="0.7"/>
          <site name="tip_site" pos="0.25 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>

  <tendon>
    <spatial name="cable_tether" springlength="0 0.95" stiffness="35.0" damping="1.2" armature="0.05">
      <site site="anchor0"/>
      <site site="floater_site"/>
    </spatial>
    <spatial name="wrapped_path" stiffness="12.0" damping="0.4"
             actuatorfrcrange="-25 25" actuatorfrclimited="true">
      <site site="base_site"/>
      <geom geom="wrap_cyl" sidesite="wrap_side"/>
      <site site="mid_site"/>
      <pulley divisor="2.0"/>
      <site site="pulley_anchor"/>
      <geom geom="wrap_sph"/>
      <site site="tip_site"/>
    </spatial>
    <fixed name="coupled_fixed" stiffness="8.0" damping="0.3" armature="0.04">
      <joint joint="base_yaw" coef="0.7"/>
      <joint joint="tip_hinge" coef="-1.1"/>
    </fixed>
  </tendon>

  <actuator>
    <dcmotor name="yaw_dc" joint="base_yaw" motorconst="0.12" resistance="1.8"
             inductance="0.004" damping="0.01 0.002 0.0005" armature="0.008"
             input="pos" controller="25 4.0 1.2 24 0.8 12"
             thermal="6.5 18 0.0039 22 20" lugre="120 0.9 0.15 0.22 0.08"
             cogging="0.05 6 0.3"/>
    <pid name="slide_pid" joint="tip_slide" kp="45" ki="6" kv="3.5" imax="2.0" slewmax="5.0"
         forcerange="-30 30" forcelimited="true"/>
    <muscle name="wrap_muscle" tendon="wrapped_path" force="180" range="0.75 1.35"
            lengthrange="0.4 1.6"/>
    <orientation name="ball_so3_quat" joint="mid_ball" kp="18" kv="2.2" input="quat"
                 forcerange="0 12" forcelimited="true"/>
    <orientation name="site_so3_exp" site="tip_site" refsite="base_site" kp="10" kv="1.0"
                 input="expmap"/>
    <general name="delayed_filt" joint="tip_hinge" dyntype="filterexact" dynprm="0.04"
             gainprm="9.5" biastype="affine" biasprm="0 -2.0 -0.4" actearly="true"
             delay="0.015" nsample="6" interp="cubic" ctrlrange="-2 2" ctrllimited="true"/>
    <motor name="fixed_ten_motor" tendon="coupled_fixed" gear="1.7"
           delay="0.01" nsample="4" interp="linear"/>
  </actuator>
</mujoco>
"#;

#[test]
fn actuators_dcmotor_pid_so3_muscle_delays_and_fluid_match_c_oracle_bitwise() {
    let (c_model, mut r_model) = load_pair_from_xml(PHASE2_ACTUATION_FLUID_XML);

    // Verify model predicates & reflected actuator damping/armature queries
    assert_eq!(
        mujoco::core_util::is_pyramidal(&r_model),
        c_model.is_pyramidal()
    );
    assert_eq!(mujoco::core_util::is_sparse(&r_model), c_model.is_sparse());
    assert_eq!(r_model.is_dual(), c_model.is_dual());

    for j in 0..usize::try_from(r_model.njnt).expect("njnt") {
        let mut r_poly = [0.0 as Real; 2];
        let r_lin = actuator_damping(&r_model, ObjType::Joint, j, &mut r_poly);
        let (c_lin, c_poly) = c_model.actuator_damping(ObjType::Joint as i32, j as i32);
        assert_scalar_parity("act_damp_jnt", "lin", r_lin, c_lin);
        assert_slice_parity("act_damp_jnt", "poly", &r_poly, &c_poly);

        let r_arm = actuator_armature(&r_model, ObjType::Joint, j);
        let c_arm = c_model.actuator_armature(ObjType::Joint as i32, j as i32);
        assert_scalar_parity("act_arm_jnt", "arm", r_arm, c_arm);
    }

    // Also inject higher-order joint polynomial springs/dampers (`jnt_stiffnesspoly`, `dof_dampingpoly`)
    // and serialize back into C so both sides evaluate non-zero polynomial spring-dampers!
    r_model.jnt_stiffnesspoly[2] = f64_to_real(1.5);
    r_model.jnt_stiffnesspoly[3] = f64_to_real(0.75);
    r_model.dof_dampingpoly[12] = f64_to_real(0.4);
    r_model.dof_dampingpoly[13] = f64_to_real(0.15);
    let poly_mjb = save_model_mjb(&r_model);
    let c_model = OracleModel::from_mjb_bytes(&poly_mjb).expect("reload poly mjb in C");

    let mut rng = DetRng::new(0xDC00_2026);
    let mut c_data = c_model.make_data().expect("C make_data");
    let mut r_data = make_data(&r_model);

    // Populate delayed control circular history buffers identically and advance `time`
    // so cubic & linear history interpolation execute!
    let times6 = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030];
    let vals6 = [-0.4, -0.1, 0.25, 0.6, 0.9, 1.1];
    let times4 = [0.010, 0.015, 0.020, 0.025];
    let vals4 = [0.3, -0.2, 0.5, 0.8];
    let adr5 = r_model.actuator_historyadr[5] as usize;
    history_init(
        &mut r_data.history[adr5..adr5 + 2 + 12],
        6,
        1,
        Some(&to_reals(&times6)),
        Some(&to_reals(&vals6)),
        0.0,
    )
    .expect("init cubic ctrl history");
    let adr6 = r_model.actuator_historyadr[6] as usize;
    history_init(
        &mut r_data.history[adr6..adr6 + 2 + 8],
        4,
        1,
        Some(&to_reals(&times4)),
        Some(&to_reals(&vals4)),
        0.0,
    )
    .expect("init linear ctrl history");
    c_data
        .history_mut()
        .copy_from_slice(&r_data.history.iter().map(|&v| v as f64).collect::<Vec<_>>());
    c_data.set_time(0.028);
    r_data.time = f64_to_real(0.028);

    perturb_data_pair(
        &mut rng,
        &c_model,
        &r_model,
        &mut c_data,
        &mut r_data,
        0.22,
        1.1,
    );

    // Top-level `forward()` end-to-end parity (constraints disabled, energy enabled)
    c_data.forward();
    forward(&r_model, &mut r_data);
    assert_slice_parity(
        "top_forward",
        "qfrc_passive",
        &r_data.qfrc_passive,
        c_data.qfrc_passive(),
    );
    assert_slice_parity(
        "top_forward",
        "qfrc_fluid",
        &r_data.qfrc_fluid,
        c_data.qfrc_fluid(),
    );
    assert_slice_parity(
        "top_forward",
        "qfrc_gravcomp",
        &r_data.qfrc_gravcomp,
        c_data.qfrc_gravcomp(),
    );
    assert_slice_parity(
        "top_forward",
        "qfrc_bias",
        &r_data.qfrc_bias,
        c_data.qfrc_bias(),
    );
    assert_slice_parity("top_forward", "act_dot", &r_data.act_dot, c_data.act_dot());
    assert_slice_parity(
        "top_forward",
        "actuator_force",
        &r_data.actuator_force,
        c_data.actuator_force(),
    );
    assert_slice_parity(
        "top_forward",
        "qfrc_actuator",
        &r_data.qfrc_actuator,
        c_data.qfrc_actuator(),
    );
    assert_slice_parity(
        "top_forward",
        "qacc_smooth",
        &r_data.qacc_smooth,
        c_data.qacc_smooth(),
    );
    assert_slice_parity("top_forward", "qacc", &r_data.qacc, c_data.qacc());
    assert_slice_parity("top_forward", "energy", &r_data.energy, &c_data.energy());

    // `tendon_cable` pull-only tension + derivatives parity
    for t in 0..usize::try_from(r_model.ntendon).expect("ntendon") {
        let mut frc = 0.0 as Real;
        let mut fs = 0.0 as Real;
        let mut fd = 0.0 as Real;
        let mut dtdx = 0.0 as Real;
        let mut dtdv = 0.0 as Real;
        let r_is_cable = tendon_cable(
            &r_model,
            &r_data,
            t,
            Some(&mut frc),
            Some(&mut fs),
            Some(&mut fd),
            Some(&mut dtdx),
            Some(&mut dtdv),
        );
        let (c_is_cable, c_frc, c_fs, c_fd, c_dtdx, c_dtdv) = c_data.tendon_cable(t as i32);
        assert_eq!(r_is_cable, c_is_cable);
        assert_scalar_parity("cable", "frc", frc, c_frc);
        assert_scalar_parity("cable", "frc_spring", fs, c_fs);
        assert_scalar_parity("cable", "frc_damper", fd, c_fd);
        assert_scalar_parity("cable", "dtdx", dtdx, c_dtdx);
        assert_scalar_parity("cable", "dtdv", dtdv, c_dtdv);
    }

    // `rne(true)` (full `M*qacc + c`), `rne(false)` (`c`), `tendon_dot`, `tendon_bias`, `solve_m2`
    let nv = usize::try_from(r_model.nv).expect("nv");
    for flg_acc in [false, true] {
        let mut c_rne = vec![0.0_f64; nv];
        let mut r_rne = vec![0.0 as Real; nv];
        c_data.rne(flg_acc, &mut c_rne);
        rne(&r_model, &mut r_data, flg_acc, &mut r_rne);
        assert_slice_parity(
            "rne",
            if flg_acc { "with_acc" } else { "no_acc" },
            &r_rne,
            &c_rne,
        );
    }

    let probe_vec = rng.vec(nv, 1.0);
    let probe_vec_r = to_reals(&probe_vec);
    for t in 0..usize::try_from(r_model.ntendon).expect("ntendon") {
        if r_model.tendon_armature[t] <= 0.0 {
            continue;
        }
        let c_tdot = c_data.tendon_dot(t as i32, &probe_vec);
        let r_tdot = tendon_dot(&r_model, &r_data, t, &probe_vec_r);
        assert_scalar_parity("tendon_dot", &format!("t{t}"), r_tdot, c_tdot);
    }

    let mut c_tbias = probe_vec.clone();
    let mut r_tbias = probe_vec_r.clone();
    c_data.tendon_bias(&mut c_tbias);
    tendon_bias(&r_model, &r_data, &mut r_tbias);
    assert_slice_parity("tendon_bias", "qfrc", &r_tbias, &c_tbias);

    let sqrt_inv_d: Vec<f64> = c_data.q_ldiag_inv().iter().map(|&v| v.sqrt()).collect();
    let sqrt_inv_d_r = to_reals(&sqrt_inv_d);
    let rhs2 = rng.vec(2 * nv, 1.0);
    let c_sm2 = c_data.solve_m2(&rhs2, &sqrt_inv_d, nv, 2);
    let mut r_sm2 = vec![0.0 as Real; 2 * nv];
    solve_m2(
        &r_model,
        &r_data,
        &mut r_sm2,
        &to_reals(&rhs2),
        &sqrt_inv_d_r,
        2,
    );
    assert_slice_parity("solve_m2", "2rhs", &r_sm2, &c_sm2);

    // Verify `next_activation` produces finite bounded activations across all stateful slots
    for act_id in 0..usize::try_from(r_model.nactuator).expect("nactuator") {
        let act_adr = r_model.actuator_actadr[act_id];
        let act_num = r_model.actuator_actnum[act_id];
        if act_adr >= 0 && act_num > 0 {
            for slot in 0..act_num as usize {
                let adr = act_adr as usize + slot;
                let next = next_activation(&r_model, &r_data, act_id, adr, r_data.act_dot[adr]);
                assert!(next.is_finite(), "non-finite next_activation at slot {adr}");
            }
        }
    }

    // Verify `check_pos`, `check_vel`, `check_acc` warning + auto-reset parity on NaN injection
    c_data.qpos_mut()[2] = f64::NAN;
    r_data.qpos[2] = Real::NAN;
    c_data.check_pos();
    assert!(check_pos(&r_model, &mut r_data));
    assert_eq!(r_data.warning[WarningType::BadQpos as usize].number, 1);
    assert_slice_parity("autoreset_pos", "qpos", &r_data.qpos, c_data.qpos());

    c_data.qvel_mut()[1] = f64::INFINITY;
    r_data.qvel[1] = Real::INFINITY;
    c_data.check_vel();
    assert!(check_vel(&r_model, &mut r_data));
    assert_eq!(r_data.warning[WarningType::BadQvel as usize].number, 1);
    assert_slice_parity("autoreset_vel", "qvel", &r_data.qvel, c_data.qvel());

    c_data.qacc_mut()[0] = -1e15;
    r_data.qacc[0] = f64_to_real(-1e15);
    c_data.check_acc();
    assert!(check_acc(&r_model, &mut r_data));
    assert_eq!(r_data.warning[WarningType::BadQacc as usize].number, 1);
    assert_slice_parity("autoreset_acc", "qacc", &r_data.qacc, c_data.qacc());
}

#[test]
fn jacobians_and_spatial_velocities_match_c_oracle_bitwise() {
    for rel_path in ["model/humanoid/humanoid.xml", "model/tendon_arm/arm26.xml"] {
        let (c_model, mut r_model) = load_pair_from_path(rel_path);
        let mut rng = DetRng::new(0x4AC0_B1A4);
        let mut c_data = c_model.make_data().expect("C make_data");
        let mut r_data = make_data(&r_model);
        perturb_data_pair(
            &mut rng,
            &c_model,
            &r_model,
            &mut c_data,
            &mut r_data,
            0.15,
            0.9,
        );
        run_and_assert_smooth_pipeline_parity(rel_path, &r_model, &mut c_data, &mut r_data);

        let nv = usize::try_from(r_model.nv).expect("nv");
        let nbody = usize::try_from(r_model.nbody).expect("nbody");
        let pt = [0.23_f64, -0.41, 0.87];
        let pt_r = [f64_to_real(pt[0]), f64_to_real(pt[1]), f64_to_real(pt[2])];
        let axis = [0.6_f64, -0.8, 0.0];
        let axis_r = [
            f64_to_real(axis[0]),
            f64_to_real(axis[1]),
            f64_to_real(axis[2]),
        ];

        for b in 0..nbody {
            let mut c_jp = vec![0.0_f64; 3 * nv];
            let mut c_jr = vec![0.0_f64; 3 * nv];
            let mut r_jp = vec![0.0 as Real; 3 * nv];
            let mut r_jr = vec![0.0 as Real; 3 * nv];

            c_data.jac(Some(&mut c_jp), Some(&mut c_jr), &pt, b as i32);
            jac(
                &r_model,
                &r_data,
                Some(&mut r_jp),
                Some(&mut r_jr),
                &pt_r,
                b,
            );
            assert_slice_parity(rel_path, &format!("jac_p[b={b}]"), &r_jp, &c_jp);
            assert_slice_parity(rel_path, &format!("jac_r[b={b}]"), &r_jr, &c_jr);

            c_data.jac_body(Some(&mut c_jp), Some(&mut c_jr), b as i32);
            jac_body(&r_model, &r_data, Some(&mut r_jp), Some(&mut r_jr), b);
            assert_slice_parity(rel_path, &format!("jac_body_p[b={b}]"), &r_jp, &c_jp);
            assert_slice_parity(rel_path, &format!("jac_body_r[b={b}]"), &r_jr, &c_jr);

            c_data.jac_body_com(Some(&mut c_jp), Some(&mut c_jr), b as i32);
            jac_body_com(&r_model, &r_data, Some(&mut r_jp), Some(&mut r_jr), b);
            assert_slice_parity(rel_path, &format!("jac_com_p[b={b}]"), &r_jp, &c_jp);
            assert_slice_parity(rel_path, &format!("jac_com_r[b={b}]"), &r_jr, &c_jr);

            c_data.jac_subtree_com(&mut c_jp, b as i32);
            jac_subtree_com(&r_model, &r_data, &mut r_jp, b);
            assert_slice_parity(rel_path, &format!("jac_subcom[b={b}]"), &r_jp, &c_jp);

            c_data.jac_point_axis(Some(&mut c_jp), Some(&mut c_jr), &pt, &axis, b as i32);
            jac_point_axis(
                &r_model,
                &r_data,
                Some(&mut r_jp),
                Some(&mut r_jr),
                &pt_r,
                &axis_r,
                b,
            );
            assert_slice_parity(rel_path, &format!("jac_ptaxis_p[b={b}]"), &r_jp, &c_jp);
            assert_slice_parity(rel_path, &format!("jac_ptaxis_a[b={b}]"), &r_jr, &c_jr);

            c_data.jac_dot(Some(&mut c_jp), Some(&mut c_jr), &pt, b as i32);
            jac_dot(
                &r_model,
                &r_data,
                Some(&mut r_jp),
                Some(&mut r_jr),
                &pt_r,
                b,
            );
            assert_slice_parity(rel_path, &format!("jac_dot_p[b={b}]"), &r_jp, &c_jp);
            assert_slice_parity(rel_path, &format!("jac_dot_r[b={b}]"), &r_jr, &c_jr);

            c_data.angmom_mat(&mut c_jp, b as i32);
            angmom_mat(&r_model, &r_data, &mut r_jp, b);
            assert_slice_parity(rel_path, &format!("angmom_mat[b={b}]"), &r_jp, &c_jp);

            for flg_local in [false, true] {
                for obj_type in [ObjType::Body, ObjType::XBody] {
                    let c_vel = c_data.object_velocity(obj_type as i32, b as i32, flg_local);
                    let r_vel = object_velocity(&r_model, &r_data, obj_type, b, flg_local)
                        .expect("valid spatial obj");
                    assert_slice_parity(rel_path, "obj_vel", &r_vel, &c_vel);

                    let c_acc = c_data.object_acceleration(obj_type as i32, b as i32, flg_local);
                    let r_acc = object_acceleration(&r_model, &r_data, obj_type, b, flg_local)
                        .expect("valid spatial obj");
                    assert_slice_parity(rel_path, "obj_acc", &r_acc, &c_acc);
                }
            }

            let lpos = [0.11_f64, -0.22, 0.33];
            let s2 = core::f64::consts::FRAC_1_SQRT_2;
            let lquat = [s2, 0.0, s2, 0.0];
            let lpos_r = [
                f64_to_real(lpos[0]),
                f64_to_real(lpos[1]),
                f64_to_real(lpos[2]),
            ];
            let lquat_r = [
                f64_to_real(lquat[0]),
                f64_to_real(lquat[1]),
                f64_to_real(lquat[2]),
                f64_to_real(lquat[3]),
            ];
            for sf in [
                SameFrame::None,
                SameFrame::Body,
                SameFrame::Inertia,
                SameFrame::BodyRot,
                SameFrame::InertiaRot,
            ] {
                let (c_xp, c_xm) = c_data.local_2_global(&lpos, &lquat, b as i32, sf as u8);
                let mut r_xp = [0.0 as Real; 3];
                let mut r_xm = [0.0 as Real; 9];
                local_2_global(
                    &r_data,
                    Some(&mut r_xp),
                    Some(&mut r_xm),
                    Some(&lpos_r),
                    Some(&lquat_r),
                    b,
                    sf,
                );
                assert_slice_parity(rel_path, "local2global_p", &r_xp, &c_xp);
                assert_slice_parity(rel_path, "local2global_m", &r_xm, &c_xm);
            }
        }

        // Geom & site Jacobians
        for g in 0..usize::try_from(r_model.ngeom).expect("ngeom") {
            let mut c_jp = vec![0.0_f64; 3 * nv];
            let mut c_jr = vec![0.0_f64; 3 * nv];
            let mut r_jp = vec![0.0 as Real; 3 * nv];
            let mut r_jr = vec![0.0 as Real; 3 * nv];
            c_data.jac_geom(Some(&mut c_jp), Some(&mut c_jr), g as i32);
            jac_geom(&r_model, &r_data, Some(&mut r_jp), Some(&mut r_jr), g);
            assert_slice_parity(rel_path, "jac_geom_p", &r_jp, &c_jp);
            assert_slice_parity(rel_path, "jac_geom_r", &r_jr, &c_jr);
        }
        for s in 0..usize::try_from(r_model.nsite).expect("nsite") {
            let mut c_jp = vec![0.0_f64; 3 * nv];
            let mut c_jr = vec![0.0_f64; 3 * nv];
            let mut r_jp = vec![0.0 as Real; 3 * nv];
            let mut r_jr = vec![0.0 as Real; 3 * nv];
            c_data.jac_site(Some(&mut c_jp), Some(&mut c_jr), s as i32);
            jac_site(&r_model, &r_data, Some(&mut r_jp), Some(&mut r_jr), s);
            assert_slice_parity(rel_path, "jac_site_p", &r_jp, &c_jp);
            assert_slice_parity(rel_path, "jac_site_r", &r_jr, &c_jr);
        }

        // `jac_dif_pair` (dense & sparse, skipcommon false & true) + `jac_dot_sparse`
        let b1 = (nbody / 3).max(1);
        let b2 = (nbody - 1).max(1);
        let p2 = [-0.17_f64, 0.52, 0.31];
        let p2_r = [f64_to_real(p2[0]), f64_to_real(p2[1]), f64_to_real(p2[2])];
        for is_sparse in [false, true] {
            for skipcommon in [false, true] {
                let mut c_chain = vec![0_i32; nv];
                let mut r_chain = vec![0_i32; nv];
                let mut c_j1p = vec![0.0_f64; 3 * nv];
                let mut c_j2p = vec![0.0_f64; 3 * nv];
                let mut c_jdp = vec![0.0_f64; 3 * nv];
                let mut c_j1r = vec![0.0_f64; 3 * nv];
                let mut c_j2r = vec![0.0_f64; 3 * nv];
                let mut c_jdr = vec![0.0_f64; 3 * nv];
                let mut r_j1p = vec![0.0 as Real; 3 * nv];
                let mut r_j2p = vec![0.0 as Real; 3 * nv];
                let mut r_jdp = vec![0.0 as Real; 3 * nv];
                let mut r_j1r = vec![0.0 as Real; 3 * nv];
                let mut r_j2r = vec![0.0 as Real; 3 * nv];
                let mut r_jdr = vec![0.0 as Real; 3 * nv];

                let c_nv = c_data.jac_dif_pair(
                    if is_sparse { Some(&mut c_chain) } else { None },
                    b1 as i32,
                    b2 as i32,
                    &pt,
                    &p2,
                    Some(&mut c_j1p),
                    Some(&mut c_j2p),
                    Some(&mut c_jdp),
                    Some(&mut c_j1r),
                    Some(&mut c_j2r),
                    Some(&mut c_jdr),
                    is_sparse,
                    skipcommon,
                ) as usize;
                let r_nv = jac_dif_pair(
                    &r_model,
                    &r_data,
                    if is_sparse { Some(&mut r_chain) } else { None },
                    b1,
                    b2,
                    &pt_r,
                    &p2_r,
                    Some(&mut r_j1p),
                    Some(&mut r_j2p),
                    Some(&mut r_jdp),
                    Some(&mut r_j1r),
                    Some(&mut r_j2r),
                    Some(&mut r_jdr),
                    is_sparse,
                    skipcommon,
                );
                assert_eq!(r_nv, c_nv);
                if is_sparse {
                    assert_eq!(&r_chain[..r_nv], &c_chain[..c_nv]);
                    let mut c_jdotp = vec![0.0_f64; 3 * r_nv];
                    let mut c_jdotr = vec![0.0_f64; 3 * r_nv];
                    let mut r_jdotp = vec![0.0 as Real; 3 * r_nv];
                    let mut r_jdotr = vec![0.0 as Real; 3 * r_nv];
                    c_data.jac_dot_sparse(
                        Some(&mut c_jdotp),
                        Some(&mut c_jdotr),
                        &p2,
                        b2 as i32,
                        &c_chain[..c_nv],
                        skipcommon,
                    );
                    jac_dot_sparse(
                        &r_model,
                        &r_data,
                        Some(&mut r_jdotp),
                        Some(&mut r_jdotr),
                        &p2_r,
                        b2,
                        r_nv,
                        &r_chain[..r_nv],
                        skipcommon,
                    );
                    assert_slice_parity(rel_path, "jac_dot_sparse_p", &r_jdotp, &c_jdotp);
                    assert_slice_parity(rel_path, "jac_dot_sparse_r", &r_jdotr, &c_jdotr);
                }
                assert_slice_parity(rel_path, "jacdifp", &r_jdp[..3 * r_nv], &c_jdp[..3 * c_nv]);
                assert_slice_parity(rel_path, "jacdifr", &r_jdr[..3 * r_nv], &c_jdr[..3 * c_nv]);
            }
        }

        // `jac_sum` in both dense (`jacobian = 0`) and sparse (`jacobian = 1`) modes
        let bodies = [0_i32, b1 as i32, b2 as i32];
        let weights = [0.2_f64, 0.35, 0.45];
        let weights_r = to_reals(&weights);
        for jac_mode in [0_i32, 1_i32] {
            r_model.opt.jacobian = jac_mode;
            let mjb = save_model_mjb(&r_model);
            let cm = OracleModel::from_mjb_bytes(&mjb).expect("reload jac_mode mjb");
            let mut cd = cm.make_data().expect("make_data");
            cd.qpos_mut()
                .copy_from_slice(&r_data.qpos.iter().map(|&v| v as f64).collect::<Vec<_>>());
            cd.fwd_kinematics();

            let mut c_chain = vec![0_i32; nv];
            let mut r_chain = vec![0_i32; nv];
            let mut c_jp = vec![0.0_f64; 3 * nv];
            let mut c_jr = vec![0.0_f64; 3 * nv];
            let mut r_jp = vec![0.0 as Real; 3 * nv];
            let mut r_jr = vec![0.0 as Real; 3 * nv];
            let c_cols = cd.jac_sum(
                if jac_mode == 1 {
                    Some(&mut c_chain)
                } else {
                    None
                },
                &bodies,
                &weights,
                &pt,
                Some(&mut c_jp),
                Some(&mut c_jr),
                true,
            ) as usize;
            let r_cols = jac_sum(
                &r_model,
                &r_data,
                &mut r_chain,
                &bodies,
                &weights_r,
                &pt_r,
                &mut r_jp,
                Some(&mut r_jr),
                true,
            );
            assert_eq!(r_cols, c_cols);
            if jac_mode == 1 {
                assert_eq!(&r_chain[..r_cols], &c_chain[..c_cols]);
            }
            assert_slice_parity(
                rel_path,
                "jac_sum_p",
                &r_jp[..3 * r_cols],
                &c_jp[..3 * c_cols],
            );
            assert_slice_parity(
                rel_path,
                "jac_sum_r",
                &r_jr[..3 * r_cols],
                &c_jr[..3 * c_cols],
            );
        }

        let mut chain_test = vec![0_i32; nv];
        let mc = merge_chain(&r_model, Some(&mut chain_test), b1, b2, false);
        assert!(mc > 0);
    }
}

fn assert_setconst_models_match(label: &str, r_model: &MjModel, c_model: &OracleModel) {
    let c_bytes = c_model.to_mjb_bytes().expect("C after setConst mjb");
    let c_as_r = load_model_mjb(&c_bytes).expect("decode C after setConst mjb");

    assert_eq!(
        r_model.npolygonmax, c_as_r.npolygonmax,
        "{label}::npolygonmax"
    );
    assert_eq!(
        r_model.nmeshdegmax, c_as_r.nmeshdegmax,
        "{label}::nmeshdegmax"
    );
    assert_eq!(r_model.ngravcomp, c_as_r.ngravcomp, "{label}::ngravcomp");
    assert_eq!(
        r_model.body_sameframe, c_as_r.body_sameframe,
        "{label}::body_sameframe"
    );
    assert_eq!(
        r_model.geom_sameframe, c_as_r.geom_sameframe,
        "{label}::geom_sameframe"
    );
    assert_eq!(
        r_model.site_sameframe, c_as_r.site_sameframe,
        "{label}::site_sameframe"
    );
    assert_eq!(
        r_model.body_treeid, c_as_r.body_treeid,
        "{label}::body_treeid"
    );
    assert_eq!(
        r_model.tree_bodyadr, c_as_r.tree_bodyadr,
        "{label}::tree_bodyadr"
    );
    assert_eq!(
        r_model.tree_bodynum, c_as_r.tree_bodynum,
        "{label}::tree_bodynum"
    );
    assert_eq!(
        r_model.tree_dofadr, c_as_r.tree_dofadr,
        "{label}::tree_dofadr"
    );
    assert_eq!(
        r_model.tree_dofnum, c_as_r.tree_dofnum,
        "{label}::tree_dofnum"
    );
    assert_eq!(
        r_model.tendon_treeid, c_as_r.tendon_treeid,
        "{label}::tendon_treeid"
    );
    assert_eq!(
        r_model.tendon_treenum, c_as_r.tendon_treenum,
        "{label}::tendon_treenum"
    );
    assert_eq!(
        r_model.tree_sleep_policy, c_as_r.tree_sleep_policy,
        "{label}::tree_sleep_policy"
    );
    assert_eq!(
        r_model.jnt_actuatorid, c_as_r.jnt_actuatorid,
        "{label}::jnt_actuatorid"
    );
    assert_eq!(
        r_model.tendon_actuatorid, c_as_r.tendon_actuatorid,
        "{label}::tendon_actuatorid"
    );
    assert_eq!(
        r_model.ten_J_rownnz, c_as_r.ten_J_rownnz,
        "{label}::ten_J_rownnz"
    );
    assert_eq!(
        r_model.ten_J_rowadr, c_as_r.ten_J_rowadr,
        "{label}::ten_J_rowadr"
    );
    assert_eq!(
        r_model.ten_J_colind, c_as_r.ten_J_colind,
        "{label}::ten_J_colind"
    );
    assert_eq!(
        r_model.flexedge_J_rownnz, c_as_r.flexedge_J_rownnz,
        "{label}::flexedge_J_rownnz"
    );
    assert_eq!(
        r_model.flexedge_J_rowadr, c_as_r.flexedge_J_rowadr,
        "{label}::flexedge_J_rowadr"
    );
    assert_eq!(
        r_model.flexedge_J_colind, c_as_r.flexedge_J_colind,
        "{label}::flexedge_J_colind"
    );

    let cmp = |field: &str, a: &[Real], b: &[Real]| {
        let tag = format!("{label}::{field}");
        compare_real_slice(&tag, a, b, ParityMode::default())
            .unwrap_or_else(|e| panic!("{tag} mismatch: {e}"));
    };
    cmp("geom_rbound", &r_model.geom_rbound, &c_as_r.geom_rbound);
    cmp("geom_aabb", &r_model.geom_aabb, &c_as_r.geom_aabb);
    cmp("bvh_aabb", &r_model.bvh_aabb, &c_as_r.bvh_aabb);
    cmp("geom_fluid", &r_model.geom_fluid, &c_as_r.geom_fluid);
    cmp(
        "body_subtreemass",
        &r_model.body_subtreemass,
        &c_as_r.body_subtreemass,
    );
    cmp(
        "body_invweight0",
        &r_model.body_invweight0,
        &c_as_r.body_invweight0,
    );
    cmp("dof_M0", &r_model.dof_M0, &c_as_r.dof_M0);
    cmp(
        "dof_invweight0",
        &r_model.dof_invweight0,
        &c_as_r.dof_invweight0,
    );
    cmp("dof_length", &r_model.dof_length, &c_as_r.dof_length);
    cmp(
        "flexedge_length0",
        &r_model.flexedge_length0,
        &c_as_r.flexedge_length0,
    );
    cmp(
        "flexedge_invweight0",
        &r_model.flexedge_invweight0,
        &c_as_r.flexedge_invweight0,
    );
    cmp(
        "flexvert_weight0",
        &r_model.flexvert_weight0,
        &c_as_r.flexvert_weight0,
    );
    cmp(
        "flexelem_weight0",
        &r_model.flexelem_weight0,
        &c_as_r.flexelem_weight0,
    );
    cmp(
        "tendon_length0",
        &r_model.tendon_length0,
        &c_as_r.tendon_length0,
    );
    cmp(
        "tendon_invweight0",
        &r_model.tendon_invweight0,
        &c_as_r.tendon_invweight0,
    );
    cmp(
        "actuator_length0",
        &r_model.actuator_length0,
        &c_as_r.actuator_length0,
    );
    cmp(
        "actuator_acc0",
        &r_model.actuator_acc0,
        &c_as_r.actuator_acc0,
    );
    cmp("cam_pos0", &r_model.cam_pos0, &c_as_r.cam_pos0);
    cmp("cam_poscom0", &r_model.cam_poscom0, &c_as_r.cam_poscom0);
    cmp("cam_mat0", &r_model.cam_mat0, &c_as_r.cam_mat0);
    cmp("light_pos0", &r_model.light_pos0, &c_as_r.light_pos0);
    cmp(
        "light_poscom0",
        &r_model.light_poscom0,
        &c_as_r.light_poscom0,
    );
    cmp("light_dir0", &r_model.light_dir0, &c_as_r.light_dir0);
    cmp("eq_data", &r_model.eq_data, &c_as_r.eq_data);
    cmp("body_bvh_pos", &r_model.bvh_aabb, &c_as_r.bvh_aabb);
}

#[test]
fn set_const_and_set_const_groups_match_c_oracle_byte_for_byte() {
    let mut rng = DetRng::new(0x5E7C_0457);

    // 1. Upstream models + ellipsoid fluid synthetic model
    let mut cases: Vec<(String, MjModel)> = vec![(
        "actuation_fluid_synth".to_owned(),
        load_pair_from_xml(PHASE2_ACTUATION_FLUID_XML).1,
    )];
    for rel_path in [
        "model/humanoid/humanoid.xml",
        "model/tendon_arm/arm26.xml",
        "model/tendon/winch.xml",
        "model/balloons/balloons.xml",
        "model/flex/trilinear.xml",
        "model/flex/curved_rods.xml",
    ] {
        cases.push((rel_path.to_owned(), load_pair_from_path(rel_path).1));
    }

    for (name, mut base_model) in cases {
        // Perturb `qpos0`, `qpos_spring`, `body_mass`, `body_inertia`, `geom_size` and wipe derived
        // arrays to sentinel values so every `set_const` output is genuinely recomputed!
        let nv = usize::try_from(base_model.nv).expect("nv");
        if nv > 0 {
            let dq0 = to_reals(&rng.vec(nv, 1.0));
            let dqs = to_reals(&rng.vec(nv, 1.0));
            let mut q0 = base_model.qpos0.clone();
            let mut qs = base_model.qpos_spring.clone();
            integrate_pos(&base_model, &mut q0, &dq0, f64_to_real(0.06));
            integrate_pos(&base_model, &mut qs, &dqs, f64_to_real(0.05));
            base_model.qpos0 = q0;
            base_model.qpos_spring = qs;
        }
        for b in 1..usize::try_from(base_model.nbody).expect("nbody") {
            if base_model.body_mass[b] > 0.0 {
                base_model.body_mass[b] *= f64_to_real(1.0 + 0.15 * rng.next_f64());
                for k in 0..3 {
                    base_model.body_inertia[3 * b + k] *= f64_to_real(1.0 + 0.15 * rng.next_f64());
                }
            }
        }
        for g in 0..usize::try_from(base_model.ngeom).expect("ngeom") {
            for k in 0..3 {
                if base_model.geom_size[3 * g + k] > 0.0 {
                    base_model.geom_size[3 * g + k] *= f64_to_real(1.0 + 0.1 * rng.next_f64());
                }
            }
        }

        // Wipe derived output buffers to `-777.0`
        let sentinel = f64_to_real(-777.0);
        base_model.body_subtreemass.fill(sentinel);
        base_model.body_invweight0.fill(sentinel);
        base_model.dof_M0.fill(sentinel);
        base_model.dof_invweight0.fill(sentinel);
        base_model.dof_length.fill(sentinel);
        base_model.tendon_length0.fill(sentinel);
        base_model.tendon_invweight0.fill(sentinel);
        base_model.actuator_length0.fill(sentinel);
        base_model.actuator_acc0.fill(sentinel);
        base_model.cam_pos0.fill(sentinel);
        base_model.cam_poscom0.fill(sentinel);
        base_model.cam_mat0.fill(sentinel);
        base_model.light_pos0.fill(sentinel);
        base_model.light_poscom0.fill(sentinel);
        base_model.light_dir0.fill(sentinel);
        base_model.geom_rbound.fill(sentinel);
        base_model.geom_aabb.fill(sentinel);

        // Full `set_const`
        let wiped_mjb = save_model_mjb(&base_model);
        let mut c_full = OracleModel::from_mjb_bytes(&wiped_mjb).expect("load wiped mjb in C");
        c_full.set_const().expect("C set_const");

        let mut r_full = base_model.clone();
        let mut r_data = make_data(&r_full);
        set_const(&mut r_full, &mut r_data);
        assert_setconst_models_match(&format!("{name}::set_const"), &r_full, &c_full);

        // Individual & combined `set_const_groups`
        for groups in [
            SCGROUP_FIXED,
            SCGROUP_FIXED | SCGROUP_KIN0,
            SCGROUP_FIXED | SCGROUP_KIN0 | SCGROUP_INERT0,
            SCGROUP_ALL,
            SCGROUP_SPRING,
        ] {
            let mut c_grp = OracleModel::from_mjb_bytes(&wiped_mjb).expect("load wiped mjb in C");
            c_grp
                .set_const_groups(groups as i32)
                .expect("C set_const_groups");

            let mut r_grp = base_model.clone();
            let mut r_grp_data = make_data(&r_grp);
            set_const_groups(&mut r_grp, &mut r_grp_data, groups);
            assert_setconst_models_match(&format!("{name}::groups({groups:#x})"), &r_grp, &c_grp);
        }
    }
}

#[test]
fn sleep_cycles_island_waking_and_sleep_filtered_dynamics_match_c_oracle() {
    // 1. Cycle traversal & island wake parity against `mj_sleepCycle` / `mj_wakeIsland`
    let cycle_arr = [-5_i32, 3, -1, 4, 1, 5];
    for start in 0..cycle_arr.len() {
        let c_cyc = c_ops::sleep_cycle(&cycle_arr, start as i32);
        let r_cyc = sleep_cycle(&cycle_arr, cycle_arr.len(), start);
        assert_eq!(r_cyc.map(|u| u as i32), (c_cyc >= 0).then_some(c_cyc));
    }

    let mut c_wake = cycle_arr;
    let mut r_wake = cycle_arr;
    let c_nwoke = c_ops::wake_island(&mut c_wake, 3, -10, 0.5);
    let r_nwoke = wake_island(&mut r_wake, cycle_arr.len(), 3, -10).expect("valid sleep cycle");
    assert_eq!(r_nwoke, c_nwoke as usize);
    assert_eq!(r_wake, c_wake);

    // 2. Sleep-filtered smooth dynamics + `mj_sleepState` parity on `model/sleep/dominos.xml`
    let (c_model, r_model) = load_pair_from_path("model/sleep/dominos.xml");
    let mut rng = DetRng::new(0x51EE_9001);
    let mut c_data = c_model.make_data().expect("C make_data");
    let mut r_data = make_data(&r_model);
    let ntree = usize::try_from(r_model.ntree).expect("ntree");
    assert!(ntree >= 4, "dominos.xml must have >= 4 trees");

    // Put trees 1 & 2 into a 2-tree sleeping island cycle (`1 -> 2 -> 1`), tree 3 self-asleep (`3 -> 3`),
    // and perturb only the awake trees (`0` and `4..ntree`)!
    perturb_data_pair(
        &mut rng,
        &c_model,
        &r_model,
        &mut c_data,
        &mut r_data,
        0.05,
        0.4,
    );
    for asleep_tree in [1_usize, 2, 3] {
        let dadr = r_model.tree_dofadr[asleep_tree] as usize;
        let dnum = r_model.tree_dofnum[asleep_tree] as usize;
        let badr = r_model.tree_bodyadr[asleep_tree] as usize;
        let bnum = r_model.tree_bodynum[asleep_tree] as usize;
        c_data.qvel_mut()[dadr..dadr + dnum].fill(0.0);
        r_data.qvel[dadr..dadr + dnum].fill(0.0);
        c_data.qfrc_applied_mut()[dadr..dadr + dnum].fill(0.0);
        r_data.qfrc_applied[dadr..dadr + dnum].fill(0.0);
        c_data.xfrc_applied_mut()[6 * badr..6 * (badr + bnum)].fill(0.0);
        r_data.xfrc_applied[6 * badr..6 * (badr + bnum)].fill(0.0);
    }
    c_data.tree_asleep_mut()[0] = -10;
    c_data.tree_asleep_mut()[1] = 2;
    c_data.tree_asleep_mut()[2] = 1;
    c_data.tree_asleep_mut()[3] = 3;
    r_data.tree_asleep[0] = -10;
    r_data.tree_asleep[1] = 2;
    r_data.tree_asleep[2] = 1;
    r_data.tree_asleep[3] = 3;
    c_data.update_sleep();
    update_sleep(&r_model, &mut r_data);

    for b in 0..usize::try_from(r_model.nbody).expect("nbody") {
        let r_s = sleep_state(&r_model, &r_data, ObjType::Body, b).expect("body sleep state");
        let c_s = c_data.sleep_state(ObjType::Body as i32, b as i32);
        assert_eq!(r_s as i32, c_s, "body {b} sleep_state mismatch");
    }

    run_and_assert_smooth_pipeline_parity("dominos_sleeping", &r_model, &mut c_data, &mut r_data);
}

#[test]
fn world_cfrc_int_shifts_root_wrenches_to_world_com() {
    // Divergence `D-WORLD-CFRC-INT`: two free root bodies at asymmetric offsets with external forces.
    let xml = r#"
    <mujoco model="d_world_cfrc_int">
      <option gravity="0 0 -9.81"><flag constraint="disable"/></option>
      <worldbody>
        <body name="root_a" pos="-3.0 0.5 1.0">
          <joint type="hinge" axis="1 0 0"/>
          <geom type="sphere" size="0.2" mass="2.5"/>
        </body>
        <body name="root_b" pos="4.0 -1.5 2.0">
          <joint type="slide" axis="0 1 0"/>
          <geom type="box" size="0.15 0.2 0.25" mass="3.5"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (c_model, r_model) = load_pair_from_xml(xml);
    let mut c_data = c_model.make_data().expect("C make_data");
    let mut r_data = make_data(&r_model);

    // Apply asymmetric wrenches and non-zero accelerations on both root subtrees
    let xf = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // world
        1.2, -0.7, 0.4, 5.0, -3.0, 8.0, // root_a
        -0.5, 1.1, -0.9, -4.0, 7.0, 6.0, // root_b
    ];
    c_data.xfrc_applied_mut().copy_from_slice(&xf);
    r_data.xfrc_applied.copy_from_slice(&to_reals(&xf));

    c_data.forward();
    c_data.rne_post_constraint();
    forward(&r_model, &mut r_data);
    rne_post_constraint(&r_model, &mut r_data);

    // Non-world `cfrc_int[1..]` matches C bitwise
    assert_slice_parity(
        "d_world_cfrc_int",
        "roots",
        &r_data.cfrc_int[6..],
        &c_data.cfrc_int()[6..],
    );

    // Analytical world `cfrc_int[0..6]`: sum of root wrenches shifted from `subtree_com[j]` to `subtree_com[0]`
    let com0 = [
        r_data.subtree_com[0],
        r_data.subtree_com[1],
        r_data.subtree_com[2],
    ];
    let mut expected_world = [0.0 as Real; 6];
    for j in [1_usize, 2] {
        let com_j = [
            r_data.subtree_com[3 * j],
            r_data.subtree_com[3 * j + 1],
            r_data.subtree_com[3 * j + 2],
        ];
        let w_j = [
            r_data.cfrc_int[6 * j],
            r_data.cfrc_int[6 * j + 1],
            r_data.cfrc_int[6 * j + 2],
            r_data.cfrc_int[6 * j + 3],
            r_data.cfrc_int[6 * j + 4],
            r_data.cfrc_int[6 * j + 5],
        ];
        let shifted = transform_spatial(&w_j, true, &com0, &com_j, None);
        for k in 0..6 {
            expected_world[k] += shifted[k];
        }
    }
    compare_real_slice(
        "d_world_cfrc_int::world_analytical",
        &r_data.cfrc_int[0..6],
        &expected_world,
        ParityMode::default(),
    )
    .expect("world cfrc_int[0..6] must match analytical shifted wrench");

    // Confirm C's unshifted torque differs noticeably when moment arms `(com_j - com0) x f_j != 0`
    let torque_diff: f64 = (0..3)
        .map(|k| ((r_data.cfrc_int[k] as f64) - c_data.cfrc_int()[k]).abs())
        .sum();
    assert!(
        torque_diff > 1.0,
        "expected unshifted C world torque error > 1 N*m, got {torque_diff}"
    );
}

#[test]
fn flex_wake_collision_wakes_all_contacted_trees() {
    // Divergence `D-FLEX-WAKE`: flex 0 has vertex 0 on tree 0 (sleeping) and vertex 1 on tree 1
    // (sleeping); awake rigid collider on tree 2 contacts flex vertex 1 (`vert = [1, -1]`).
    // C `mj_wakeCollision` inspects only `flex_vertbodyid[flex_vertadr[0] + 0]` (tree 0) and fails
    // to wake tree 1; Rust wakes tree 1 cleanly via `contact_body_weight`.
    let xml = r#"
    <mujoco model="d_flex_wake">
      <option><flag sleep="enable"/></option>
      <worldbody>
        <body name="pin0" pos="0 0 1">
          <joint type="slide" axis="0 0 1"/>
          <geom type="sphere" size="0.05" mass="1.0"/>
        </body>
        <body name="pin1" pos="1 0 1">
          <joint type="slide" axis="0 0 1"/>
          <geom type="sphere" size="0.05" mass="1.0"/>
        </body>
        <body name="striker" pos="1 0 1.2">
          <joint type="slide" axis="0 0 1"/>
          <geom name="striker_geom" type="sphere" size="0.05" mass="1.0"/>
        </body>
      </worldbody>
      <deformable>
        <flex name="rope" dim="1" body="pin0 pin1" vertex="0 0 0  0 0 0" element="0 1"
              radius="0.02"/>
      </deformable>
      <equality>
        <flex flex="rope"/>
      </equality>
    </mujoco>
    "#;
    let (_c_model, r_model) = load_pair_from_xml(xml);
    let mut r_data = make_data(&r_model);
    let striker_geom = r_model
        .name2id(ObjType::Geom, "striker_geom")
        .expect("striker_geom") as i32;

    // Trees 0 and 1 asleep (self-loops), tree 2 (`striker`) awake (`-10`)
    r_data.tree_asleep[0] = 0;
    r_data.tree_asleep[1] = 1;
    r_data.tree_asleep[2] = -10;
    update_sleep(&r_model, &mut r_data);
    assert_eq!(r_data.tree_awake, vec![0, 0, 1]);

    // Inject a contact between flex 0 vertex 1 (attached to `pin1`, tree 1) and `striker_geom` (tree 2)
    let con = MjContact {
        geom: [-1, striker_geom],
        flex: [0, -1],
        elem: [-1, -1],
        vert: [1, -1],
        ..MjContact::default()
    };
    r_data.contact.push(con);
    r_data.ncon = 1;

    let nwoke = wake_collision(&r_model, &mut r_data).expect("wake_collision");
    update_sleep(&r_model, &mut r_data);
    assert_eq!(
        nwoke, 1,
        "contact on flex vertex 1 must wake sleeping tree 1"
    );
    assert_eq!(
        r_data.tree_awake[1], 1,
        "tree 1 attached to contacted flex vertex 1 must be awake"
    );
}

#[test]
fn history_zero_samples_handled_without_div_by_zero() {
    // Divergence `D-HISTORY-NEGATIVE-NSAMPLE`: `n == 0` or `dim == 0` must not panic or divide by 0.
    let mut empty_buf = [0.0 as Real; 4];
    let mut out = [0.0 as Real; 2];
    let slot_n0 = history_insert(&mut empty_buf, 0, 2, f64_to_real(0.1));
    assert_eq!(slot_n0, [] as [Real; 0]);
    let slot_d0 = history_insert(&mut empty_buf, 2, 0, f64_to_real(0.1));
    assert_eq!(slot_d0, [] as [Real; 0]);

    let read_n0 = history_read(&empty_buf, 0, 2, &mut out, f64_to_real(0.05), 1);
    assert_eq!(read_n0, [] as [Real; 0]);
    let read_d0 = history_read(&empty_buf, 2, 0, &mut out, f64_to_real(0.05), 1);
    assert_eq!(read_d0, [] as [Real; 0]);
}

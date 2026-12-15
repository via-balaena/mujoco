#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unnecessary_cast,
    clippy::useless_conversion
)]

//! Phase 4 differential conformance suite comparing pure-Rust constraint assembly, constraint
//! islands, primal/dual cone solvers (`Newton`, `CG`, `PGS`, `NoSlip`), all five integrators
//! (`Euler`, `RK4`, `Implicit`, `ImplicitFast`, `Discrete` 4.1 effective metric `Mtilde = M + K`),
//! deformable `IPC` (`engine_ipc`), plastic spring return mapping, inverse dynamics,
//! `set_length_range`, analytical velocity derivatives (`engine_derivative`), runtime sensors
//! (`engine_sensor`), `ActuatorPlugin` & `SensorCallback` traits, and all eight registered Phase 4
//! safety / wrong-value divergences against the in-tree C MuJoCo 4.1.1 oracle
//! (`build/lib/libmujoco`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mujoco::{
    ActuatorPlugin, ActuatorView, Integrator, LengthRangeError, LrMode, MjContact, MjData, MjLROpt,
    MjModel, Real, Stage,
    collision::{FlexPair, FlexPairType},
    compare_fwd_inv,
    constraint::{contact_jacobian, jdotv},
    derivative::{quat_integrate_deriv, rne_vel_dense, smooth_vel, sub_quat_deriv},
    forward, forward_skip, fwd_position, fwd_velocity, inverse, inverse_skip,
    ipc::ipc_count_distinct,
    island::{dsu_assign, dsu_merge, dsu_root, flood_fill},
    load_model_mjb, make_data,
    metric::{eff_mul_add, eff_prec, eff_solve},
    reset_data, set_length_range, step, step_skip, step1, step2,
};
use mujoco_sys_oracle::{CContact, CFlexPair, CLROpt, OracleData, OracleModel, c_ops};
use mujoco_types::{
    EnableFlags, ParityMode, SensorType, SolverType, compare_real, compare_real_slice, f64_to_real,
};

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

fn assert_step_state_parity(
    ctx: &str,
    model: &MjModel,
    r_data: &MjData,
    c_data: &OracleData<'_>,
    check_efc: bool,
) {
    let nq = usize::try_from(model.nq).unwrap_or(0);
    let nv = usize::try_from(model.nv).unwrap_or(0);
    let na = usize::try_from(model.na).unwrap_or(0);
    let nsensordata = usize::try_from(model.nsensordata).unwrap_or(0);

    assert_val_parity(ctx, "time", r_data.time, c_data.time());
    assert_slice_parity(ctx, "qpos", &r_data.qpos[..nq], c_data.qpos());
    assert_slice_parity(ctx, "qvel", &r_data.qvel[..nv], c_data.qvel());
    if na > 0 {
        assert_slice_parity(ctx, "act", &r_data.act[..na], c_data.act());
    }
    assert_slice_parity(ctx, "qacc", &r_data.qacc[..nv], c_data.qacc());
    assert_slice_parity(
        ctx,
        "qfrc_constraint",
        &r_data.qfrc_constraint[..nv],
        c_data.qfrc_constraint(),
    );
    if nsensordata > 0 {
        assert_slice_parity(
            ctx,
            "sensordata",
            &r_data.sensordata[..nsensordata],
            c_data.sensordata(),
        );
    }

    if check_efc {
        let nefc = usize::try_from(r_data.nefc.max(0)).unwrap_or(0);
        assert_eq!(r_data.nefc, c_data.nefc(), "{ctx}::nefc");
        assert_eq!(r_data.nisland, c_data.nisland(), "{ctx}::nisland");
        assert_eq!(r_data.nidof, c_data.nidof(), "{ctx}::nidof");
        if nefc > 0 {
            assert_eq!(
                &r_data.efc_type[..nefc],
                c_data.efc_type(),
                "{ctx}::efc_type"
            );
            assert_eq!(&r_data.efc_id[..nefc], c_data.efc_id(), "{ctx}::efc_id");
            assert_slice_parity(ctx, "efc_pos", &r_data.efc_pos[..nefc], c_data.efc_pos());
            assert_slice_parity(ctx, "efc_D", &r_data.efc_D[..nefc], c_data.efc_d());
            assert_slice_parity(ctx, "efc_R", &r_data.efc_R[..nefc], c_data.efc_r());
            assert_slice_parity(ctx, "efc_aref", &r_data.efc_aref[..nefc], c_data.efc_aref());
            assert_slice_parity(
                ctx,
                "efc_force",
                &r_data.efc_force[..nefc],
                c_data.efc_force(),
            );
            let is_pgs = model.opt.solver == SolverType::Pgs as i32;
            let dual_noslip = model.opt.noslip_iterations > 0
                && (is_pgs
                    || (model.opt.enableflags & EnableFlags::PRIMALNOSLIP.bits() as i32) == 0);
            if r_data.nisland > 0 {
                if !is_pgs {
                    assert_eq!(
                        &r_data.iefc_state[..nefc],
                        c_data.iefc_state(),
                        "{ctx}::iefc_state"
                    );
                }
                if is_pgs || dual_noslip {
                    assert_eq!(
                        &r_data.efc_state[..nefc],
                        c_data.efc_state(),
                        "{ctx}::efc_state"
                    );
                }
            } else {
                assert_eq!(
                    &r_data.efc_state[..nefc],
                    c_data.efc_state(),
                    "{ctx}::efc_state"
                );
            }
        }
    }
}

#[test]
fn dsu_and_flood_fill_kernel_parity() {
    let mut r_parent = vec![0, 1, 2, 3, 4, 5, 6];
    let mut c_parent = r_parent.clone();
    for &(a, b) in &[(0, 2), (2, 5), (1, 3), (4, 6)] {
        dsu_merge(&mut r_parent, a, b);
        c_ops::dsu_merge(&mut c_parent, a, b);
    }
    for t in 0..r_parent.len() {
        assert_eq!(
            dsu_root(&mut r_parent, t),
            c_ops::dsu_root(&mut c_parent, t)
        );
    }
    assert_eq!(r_parent, c_parent);

    let tree_dofnum = [6, 1, 3, 2, 0, 1, 1];
    let mut r_island = vec![-1; 7];
    let mut c_island = vec![-1; 7];
    let mut r_nidof = 0_usize;
    let mut c_nidof = 0_usize;
    let r_nisland = dsu_assign(&mut r_island, &mut r_parent, &tree_dofnum, 7, &mut r_nidof);
    let c_nisland = c_ops::dsu_assign(&mut c_island, &mut c_parent, &tree_dofnum, 7, &mut c_nidof);
    assert_eq!(r_nisland, c_nisland);
    assert_eq!(r_nidof, c_nidof);
    assert_eq!(r_island, c_island);

    // Sparse symmetric adjacency graph with 3 connected components + 1 isolated row (rownnz == 0).
    let rownnz = [2, 2, 0, 2, 2, 1];
    let rowadr = [0, 2, 4, 4, 6, 8];
    let colind = [0, 1, 0, 1, 3, 4, 3, 4, 5];
    let mut r_ff_island = vec![-1; 6];
    let mut c_ff_island = vec![-1; 6];
    let mut r_stack = vec![0; 6];
    let mut c_stack = vec![0; 6];
    let r_comp = flood_fill(&mut r_ff_island, 6, &rownnz, &rowadr, &colind, &mut r_stack);
    let c_comp = c_ops::flood_fill(&mut c_ff_island, 6, &rownnz, &rowadr, &colind, &mut c_stack);
    assert_eq!(r_comp, c_comp);
    assert_eq!(r_ff_island, c_ff_island);
}

#[test]
fn constraint_assembly_islands_and_contact_jacobian_parity() {
    for (cone, diagexact) in [
        ("pyramidal", "disable"),
        ("elliptic", "disable"),
        ("elliptic", "enable"),
    ] {
        let xml = format!(
            r#"
            <mujoco>
              <option cone="{cone}">
                <flag diagexact="{diagexact}"/>
              </option>
              <worldbody>
                <geom name="floor" type="plane" size="5 5 0.1" condim="4" friction="0.8 0.05 0.01"/>

                <!-- Island 1: equality + limits + frictionloss + contact -->
                <body name="a1" pos="0 0 0.08">
                  <freejoint/>
                  <geom name="ga1" type="sphere" size="0.1" mass="1.5" condim="6" friction="0.7 0.04 0.02"/>
                  <site name="sa1" pos="0.05 0 0"/>
                  <body name="a2" pos="0.25 0 0">
                    <joint name="ja2" type="hinge" axis="0 1 0" limited="true" range="-0.2 0.2" frictionloss="0.4"/>
                    <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.04" mass="0.8"/>
                    <site name="sa2" pos="0.2 0 0"/>
                  </body>
                </body>
                <body name="anchor" pos="-0.2 0 0.1">
                  <joint name="janchor" type="slide" axis="1 0 0"/>
                  <geom type="sphere" size="0.05" mass="0.5" contype="0" conaffinity="0"/>
                </body>

                <!-- Island 2: independent contacting stack -->
                <body name="b1" pos="1.5 0 0.07">
                  <freejoint/>
                  <geom name="gb1" type="box" size="0.08 0.08 0.08" mass="1.2" condim="3"/>
                </body>
                <body name="b2" pos="1.5 0 0.21">
                  <freejoint/>
                  <geom name="gb2" type="sphere" size="0.08" mass="0.9" condim="1"/>
                </body>

                <!-- Unconstrained tail body -->
                <body name="free_tail" pos="-2.0 0 1.5">
                  <joint name="jtail" type="hinge" axis="0 0 1"/>
                  <geom type="sphere" size="0.05" mass="0.4" contype="0" conaffinity="0"/>
                </body>
              </worldbody>
              <tendon>
                <spatial name="ten1" limited="true" range="0.1 0.18" frictionloss="0.25">
                  <site site="sa1"/>
                  <site site="sa2"/>
                </spatial>
              </tendon>
              <equality>
                <connect body1="a1" body2="anchor" anchor="-0.1 0 0"/>
                <joint joint1="ja2" joint2="janchor" polycoef="0 1.2 -0.3 0 0"/>
              </equality>
            </mujoco>
            "#
        );

        let (c_model, r_model) = load_both_from_xml(&xml);
        let mut c_data = c_model.make_data().expect("c make_data");
        let mut r_data = make_data(&r_model);

        let ja2_qpos = usize::try_from(r_model.jnt_qposadr[1]).unwrap();
        c_data.qpos_mut()[ja2_qpos] = 0.28;
        r_data.qpos[ja2_qpos] = f64_to_real(0.28);
        for v in 0..usize::try_from(r_model.nv).unwrap() {
            let val = 0.15 * ((v as f64) - 2.0);
            c_data.qvel_mut()[v] = val;
            r_data.qvel[v] = f64_to_real(val);
        }

        c_data.forward();
        forward(&r_model, &mut r_data);

        let ctx = format!("assembly({cone},diagexact={diagexact})");
        assert_eq!(
            (
                r_data.ne,
                r_data.nf,
                r_data.nl,
                r_data.nefc,
                r_data.nJ,
                r_data.nY,
                r_data.nA
            ),
            c_data.constraint_counts(),
            "{ctx}::counts"
        );
        assert!(r_data.nisland >= 2, "{ctx}: expected >= 2 islands");
        assert_eq!(
            r_data.island_nefc[..usize::try_from(r_data.nisland).unwrap()],
            *c_data.island_nefc()
        );
        assert_eq!(
            r_data.island_nv[..usize::try_from(r_data.nisland).unwrap()],
            *c_data.island_nv()
        );
        assert_step_state_parity(&ctx, &r_model, &r_data, &c_data, true);

        let nefc = usize::try_from(r_data.nefc).unwrap();
        assert_slice_parity(
            &ctx,
            "efc_margin",
            &r_data.efc_margin[..nefc],
            c_data.efc_margin(),
        );
        assert_slice_parity(
            &ctx,
            "efc_diagA",
            &r_data.efc_diagA[..nefc],
            c_data.efc_diag_a(),
        );
        assert_slice_parity(&ctx, "efc_vel", &r_data.efc_vel[..nefc], c_data.efc_vel());

        // `mj_Jdotv` parity.
        let mut c_jdotv = vec![1.0_f64; nefc];
        let mut r_jdotv = vec![f64_to_real(1.0); nefc];
        c_data.jdotv(&mut c_jdotv);
        jdotv(&r_model, &mut r_data, &mut r_jdotv);
        assert_slice_parity(&ctx, "jdotv", &r_jdotv, &c_jdotv);

        // `mj_contactJacobian` parity across every active contact.
        let nv = usize::try_from(r_model.nv).unwrap();
        let ncon = usize::try_from(r_data.ncon).unwrap();
        let r_contacts: Vec<MjContact> = r_data.contact[..ncon].to_vec();
        let c_contacts: Vec<CContact> = c_data.contacts().to_vec();
        for (ci, (rc, cc)) in r_contacts.iter().zip(c_contacts.iter()).enumerate() {
            let mut r_jp = vec![f64_to_real(0.0); 3 * nv];
            let mut r_jr = vec![f64_to_real(0.0); 3 * nv];
            let mut r_j1p = vec![f64_to_real(0.0); 3 * nv];
            let mut r_j2p = vec![f64_to_real(0.0); 3 * nv];
            let mut r_j1r = vec![f64_to_real(0.0); 3 * nv];
            let mut r_j2r = vec![f64_to_real(0.0); 3 * nv];
            let mut r_chain = vec![0_i32; nv];

            let mut c_jp = vec![0.0_f64; 3 * nv];
            let mut c_jr = vec![0.0_f64; 3 * nv];
            let mut c_j1p = vec![0.0_f64; 3 * nv];
            let mut c_j2p = vec![0.0_f64; 3 * nv];
            let mut c_j1r = vec![0.0_f64; 3 * nv];
            let mut c_j2r = vec![0.0_f64; 3 * nv];
            let mut c_chain = vec![0_i32; nv];

            let rc_clone: MjContact = *rc;
            let cc_clone: CContact = *cc;
            let dim_u = usize::try_from(rc_clone.dim).unwrap();
            let r_cnt = contact_jacobian(
                &r_model,
                &mut r_data,
                &rc_clone,
                dim_u,
                &mut r_jp,
                Some(&mut r_jr),
                Some(&mut r_j1p),
                Some(&mut r_j2p),
                Some(&mut r_j1r),
                Some(&mut r_j2r),
                Some(&mut r_chain),
            );
            let c_cnt = c_data.contact_jacobian(
                &cc_clone,
                cc_clone.dim,
                &mut c_jp,
                Some(&mut c_jr),
                Some(&mut c_j1p),
                Some(&mut c_j2p),
                Some(&mut c_j1r),
                Some(&mut c_j2r),
                Some(&mut c_chain),
            );
            assert_eq!(r_cnt, c_cnt, "{ctx}::contact_jac[{ci}]::count");
            let jlen = 3 * r_cnt;
            assert_slice_parity(&ctx, &format!("cjac_p[{ci}]"), &r_jp[..jlen], &c_jp[..jlen]);
            if dim_u > 3 {
                assert_slice_parity(&ctx, &format!("cjac_r[{ci}]"), &r_jr[..jlen], &c_jr[..jlen]);
            }
        }
    }
}

#[test]
fn all_solvers_monolithic_and_island_parity() {
    for solver in ["Newton", "CG", "PGS"] {
        for cone in ["pyramidal", "elliptic"] {
            for island_flag in ["enable", "disable"] {
                for (noslip_iter, primal_noslip) in [(0, "disable"), (4, "disable"), (4, "enable")]
                {
                    let xml = format!(
                        r#"
                        <mujoco>
                          <option solver="{solver}" cone="{cone}" iterations="40"
                                  noslip_iterations="{noslip_iter}">
                            <flag island="{island_flag}" primalnoslip="{primal_noslip}"/>
                          </option>
                          <worldbody>
                            <geom type="plane" size="4 4 0.1" condim="4" friction="0.9 0.05 0.01"/>
                            <body name="b1" pos="0 0 0.08">
                              <freejoint/>
                              <geom type="box" size="0.1 0.1 0.1" mass="1.4" condim="4"/>
                              <body name="b1_arm" pos="0.15 0 0">
                                <joint name="jarm" type="hinge" axis="0 1 0" limited="true" range="-0.1 0.1" frictionloss="0.3"/>
                                <geom type="sphere" size="0.06" mass="0.5"/>
                              </body>
                            </body>
                            <body name="b2" pos="0.8 0 0.07">
                              <freejoint/>
                              <geom type="sphere" size="0.09" mass="1.1" condim="6" friction="0.6 0.03 0.02"/>
                            </body>
                          </worldbody>
                          <actuator>
                            <motor joint="jarm" gear="5"/>
                          </actuator>
                        </mujoco>
                        "#
                    );

                    let (c_model, r_model) = load_both_from_xml(&xml);
                    let mut c_data = c_model.make_data().expect("c make_data");
                    let mut r_data = make_data(&r_model);

                    c_data.qpos_mut()[7] = 0.18;
                    r_data.qpos[7] = f64_to_real(0.18);
                    c_data.qvel_mut()[0] = 0.7;
                    r_data.qvel[0] = f64_to_real(0.7);
                    c_data.qvel_mut()[8] = -0.5;
                    r_data.qvel[8] = f64_to_real(-0.5);
                    c_data.ctrl_mut()[0] = 0.8;
                    r_data.ctrl[0] = f64_to_real(0.8);

                    let ctx = format!(
                        "solver({solver},{cone},island={island_flag},noslip={noslip_iter},primal={primal_noslip})"
                    );
                    for s in 0..4 {
                        c_data.step();
                        step(&r_model, &mut r_data);
                        assert_step_state_parity(
                            &format!("{ctx}@step{s}"),
                            &r_model,
                            &r_data,
                            &c_data,
                            true,
                        );
                        assert_eq!(
                            r_data.solver_niter,
                            c_data.solver_niter(),
                            "{ctx}@step{s}::solver_niter"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn all_five_integrators_and_step1_step2_trajectory_parity() {
    for (integrator, eulerdamp, solver) in [
        ("Euler", "enable", "Newton"),
        ("Euler", "disable", "Newton"),
        ("RK4", "enable", "Newton"),
        ("implicit", "enable", "Newton"),
        ("implicitfast", "enable", "Newton"),
        ("discrete", "enable", "Newton"),
        ("discrete", "enable", "CG"),
        ("discrete", "enable", "PGS"),
    ] {
        let xml = format!(
            r#"
            <mujoco>
              <option timestep="0.004" integrator="{integrator}" solver="{solver}">
                <flag eulerdamp="{eulerdamp}" energy="enable"/>
              </option>
              <worldbody>
                <geom type="plane" size="5 5 0.1"/>
                <!-- Standalone free body exercising RKMK & free_mhat local gyroscopic solve -->
                <body name="spinner" pos="-0.8 0 0.6">
                  <freejoint/>
                  <geom type="box" size="0.12 0.07 0.04" mass="1.3"/>
                </body>
                <!-- Articulated chain with ball + hinge + spring/damper + delayed actuator/sensor -->
                <body name="base" pos="0 0 0.35">
                  <joint name="jball" type="ball" stiffness="12" damping="0.8"/>
                  <geom type="capsule" fromto="0 0 0 0 0 -0.22" size="0.05" mass="1.0"/>
                  <site name="s_base" pos="0.06 0 -0.1"/>
                  <body name="link" pos="0 0 -0.22">
                    <joint name="jhinge" type="hinge" axis="0 1 0" stiffness="18" damping="1.2"
                           limited="true" range="-0.6 0.6"/>
                    <geom type="sphere" size="0.07" mass="0.8"/>
                    <site name="s_tip" pos="0 0 -0.07"/>
                  </body>
                </body>
              </worldbody>
              <tendon>
                <spatial name="ten_elast" stiffness="25" damping="1.5">
                  <site site="s_base"/>
                  <site site="s_tip"/>
                </spatial>
              </tendon>
              <actuator>
                <general name="act_hinge" joint="jhinge" dyntype="filterexact" dynprm="0.03"
                         gainprm="15" biastype="affine" biasprm="0 -10 -1.5"
                         delay="0.008" nsample="6"/>
                <muscle name="act_ten" tendon="ten_elast"/>
              </actuator>
              <sensor>
                <jointpos joint="jhinge" delay="0.008" nsample="6"/>
                <accelerometer site="s_tip"/>
              </sensor>
            </mujoco>
            "#
        );

        let (c_model, r_model) = load_both_from_xml(&xml);
        let mut c_data = c_model.make_data().expect("c make_data");
        let mut r_data = make_data(&r_model);

        // Give standalone free body asymmetric angular velocity + articulated velocity.
        let init_vel = [0.2, -0.1, -0.4, 3.5, -2.1, 1.4, 0.5, -0.7, 0.3, 1.1];
        for (i, &v) in init_vel.iter().enumerate() {
            c_data.qvel_mut()[i] = v;
            r_data.qvel[i] = f64_to_real(v);
        }

        let ctx = format!("integrator({integrator},eulerdamp={eulerdamp},solver={solver})");
        for k in 0..12 {
            let u0 = 0.4 * (f64::from(k) * 0.5).sin();
            let u1 = 0.5 + 0.3 * (f64::from(k) * 0.3).cos();
            c_data.ctrl_mut()[0] = u0;
            c_data.ctrl_mut()[1] = u1;
            r_data.ctrl[0] = f64_to_real(u0);
            r_data.ctrl[1] = f64_to_real(u1);

            if integrator == "discrete" && k == 2 {
                c_data.forward();
                forward(&r_model, &mut r_data);
                assert_eq!(r_data.efm_active != 0, c_data.efm_counts().0 != 0);

                let nv = usize::try_from(r_model.nv).unwrap();
                let rhs_f64: Vec<f64> = (0..nv).map(|i| 0.25 * ((i + 1) as f64)).collect();
                let rhs_real = to_reals(&rhs_f64);
                let mut c_x = vec![0.0_f64; nv];
                let mut r_x = vec![f64_to_real(0.0); nv];
                c_data.eff_solve(&mut c_x, &rhs_f64);
                eff_solve(&r_model, &mut r_data, &mut r_x, &rhs_real);
                assert_slice_parity(&ctx, "eff_solve", &r_x, &c_x);

                c_data.eff_prec(&mut c_x, &rhs_f64);
                eff_prec(&r_model, &mut r_data, &mut r_x, &rhs_real);
                assert_slice_parity(&ctx, "eff_prec", &r_x, &c_x);

                let mut c_mul = vec![1.0_f64; nv];
                let mut r_mul = vec![f64_to_real(1.0); nv];
                c_data.eff_mul_add(&mut c_mul, &rhs_f64, true);
                eff_mul_add(&r_model, &mut r_data, &mut r_mul, &rhs_real, true);
                assert_slice_parity(&ctx, "eff_mul_add", &r_mul, &c_mul);
            }

            if k == 5 && integrator != "RK4" {
                // Exercise two-phase `step1` + wrench override + `step2`.
                c_data.step1();
                step1(&r_model, &mut r_data);
                c_data.qfrc_applied_mut()[9] = 1.25;
                r_data.qfrc_applied[9] = f64_to_real(1.25);
                c_data.step2();
                step2(&r_model, &mut r_data);
            } else if k == 8 {
                c_data.step_skip(Stage::None as i32, false);
                step_skip(&r_model, &mut r_data, Stage::None, false);
            } else {
                c_data.step();
                step(&r_model, &mut r_data);
            }

            assert_step_state_parity(&format!("{ctx}@step{k}"), &r_model, &r_data, &c_data, false);
            assert_slice_parity(
                &format!("{ctx}@step{k}"),
                "energy",
                &r_data.energy,
                &c_data.energy(),
            );
        }
    }
}

#[test]
fn deformable_ipc_and_plasticity_trajectory_parity() {
    // 1. `mj_ipcCountDistinct` exact pair deduplication parity across all 6 `FlexPairType` roles.
    let xml_min = r#"<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size="0.1"/></body></worldbody></mujoco>"#;
    let (c_min, r_min) = load_both_from_xml(xml_min);
    let mut c_min_data = c_min.make_data().expect("c min data");
    let mut r_min_data = make_data(&r_min);

    let r_cand = [
        FlexPair {
            pair_type: FlexPairType::FlexVertTri,
            idx: [3, 7, 8, 9],
            g: -1,
        },
        FlexPair {
            pair_type: FlexPairType::FlexVertTri,
            idx: [3, 9, 7, 8],
            g: -1,
        },
        FlexPair {
            pair_type: FlexPairType::FlexEdgeEdge,
            idx: [9, 10, 2, 5],
            g: -1,
        },
        FlexPair {
            pair_type: FlexPairType::FlexEdgeEdge,
            idx: [5, 2, 10, 9],
            g: -1,
        },
        FlexPair {
            pair_type: FlexPairType::FlexVertGeom,
            idx: [4, -1, -1, -1],
            g: 1,
        },
    ];
    let c_cand: Vec<CFlexPair> = r_cand
        .iter()
        .map(|p| CFlexPair {
            pair_type: p.pair_type as i32,
            idx: p.idx,
            g: p.g,
        })
        .collect();
    let r_distinct = ipc_count_distinct(&mut r_min_data, &r_cand, None);
    let c_distinct = c_min_data.ipc_count_distinct(&c_cand, None);
    assert_eq!(r_distinct, 3);
    assert_eq!(r_distinct, c_distinct);

    // 2. Full deformable IPC step trajectory parity on upstream `test/testdata/flex_ipc.xml`.
    let (c_ipc_model, r_ipc_model) = load_both_from_path("test/testdata/flex_ipc.xml");
    let mut c_ipc_data = c_ipc_model.make_data().expect("c ipc data");
    let mut r_ipc_data = make_data(&r_ipc_model);

    for k in 0..8 {
        c_ipc_data.step();
        step(&r_ipc_model, &mut r_ipc_data);
        assert_step_state_parity(
            &format!("flex_ipc@step{k}"),
            &r_ipc_model,
            &r_ipc_data,
            &c_ipc_data,
            false,
        );
    }

    // 3. Plasticity return mapping trajectory parity on upstream `model/plastic/torsion.xml`.
    let (c_pl_model, r_pl_model) = load_both_from_path("model/plastic/torsion.xml");
    let mut c_pl_data = c_pl_model.make_data().expect("c plastic data");
    let mut r_pl_data = make_data(&r_pl_model);
    for k in 0..6 {
        c_pl_data.step();
        step(&r_pl_model, &mut r_pl_data);
        assert_step_state_parity(
            &format!("plastic_torsion@step{k}"),
            &r_pl_model,
            &r_pl_data,
            &c_pl_data,
            false,
        );
    }
}

#[test]
fn inverse_dynamics_fwdinv_and_set_length_range_parity() {
    for integrator in ["Euler", "implicit", "implicitfast", "discrete"] {
        let xml = format!(
            r#"
            <mujoco>
              <option timestep="0.005" integrator="{integrator}" solver="Newton" iterations="60" tolerance="1e-12">
                <flag invdiscrete="enable" fwdinv="enable" diagexact="enable"/>
              </option>
              <worldbody>
                <geom type="plane" size="3 3 0.1"/>
                <body name="b1" pos="0 0 0.08">
                  <freejoint/>
                  <geom type="sphere" size="0.1" mass="1.5"/>
                  <body name="b2" pos="0.2 0 0">
                    <joint name="jh" type="hinge" axis="0 1 0" stiffness="15" damping="1.1"/>
                    <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.04" mass="0.7"/>
                  </body>
                </body>
              </worldbody>
              <actuator>
                <motor joint="jh" gear="3"/>
              </actuator>
            </mujoco>
            "#
        );

        let (c_model, r_model) = load_both_from_xml(&xml);
        let mut c_data = c_model.make_data().expect("c make_data");
        let mut r_data = make_data(&r_model);

        c_data.qvel_mut()[0] = 0.3;
        c_data.qvel_mut()[6] = -0.8;
        c_data.ctrl_mut()[0] = 0.6;
        r_data.qvel[0] = f64_to_real(0.3);
        r_data.qvel[6] = f64_to_real(-0.8);
        r_data.ctrl[0] = f64_to_real(0.6);

        c_data.step();
        step(&r_model, &mut r_data);

        let ctx = format!("inverse({integrator})");
        assert_slice_parity(
            &ctx,
            "solver_fwdinv_step",
            &r_data.solver_fwdinv,
            &c_data.solver_fwdinv(),
        );

        c_data.inverse();
        inverse(&r_model, &mut r_data);
        let nv = usize::try_from(r_model.nv).unwrap();
        assert_slice_parity(
            &ctx,
            "qfrc_inverse",
            &r_data.qfrc_inverse[..nv],
            c_data.qfrc_inverse(),
        );

        c_data.inverse_skip(Stage::Pos as i32, false);
        inverse_skip(&r_model, &mut r_data, Stage::Pos, false);
        assert_slice_parity(
            &ctx,
            "qfrc_inverse_skip_pos",
            &r_data.qfrc_inverse[..nv],
            c_data.qfrc_inverse(),
        );

        c_data.compare_fwd_inv();
        compare_fwd_inv(&r_model, &mut r_data);
        assert_slice_parity(
            &ctx,
            "solver_fwdinv_explicit",
            &r_data.solver_fwdinv,
            &c_data.solver_fwdinv(),
        );
    }

    // `mj_setLengthRange` parity on joint + tendon muscle actuators (both limited & simulated).
    let lr_xml = r#"
    <mujoco>
      <worldbody>
        <body name="upper" pos="0 0 0.6">
          <joint name="shoulder" type="hinge" axis="0 1 0" limited="true" range="-0.8 0.9"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.04" mass="1.2"/>
          <site name="s1" pos="0.05 0 -0.05"/>
          <body name="lower" pos="0 0 -0.25">
            <joint name="elbow" type="hinge" axis="0 1 0" stiffness="8" damping="1.0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.22" size="0.035" mass="0.9"/>
            <site name="s2" pos="0.04 0 -0.15"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="biceps">
          <site site="s1"/>
          <site site="s2"/>
        </spatial>
      </tendon>
      <actuator>
        <muscle name="m_shoulder" joint="shoulder"/>
        <muscle name="m_biceps" tendon="biceps"/>
      </actuator>
    </mujoco>
    "#;

    for uselimit in [true, false] {
        let (mut c_lr_model, mut r_lr_model) = load_both_from_xml(lr_xml);
        let mut r_lr_data = make_data(&r_lr_model);

        let r_opt = MjLROpt {
            mode: LrMode::Muscle as i32,
            useexisting: 0,
            uselimit: i32::from(uselimit),
            accel: f64_to_real(15.0),
            maxforce: f64_to_real(0.0),
            timeconst: f64_to_real(0.5),
            timestep: f64_to_real(0.01),
            inttotal: f64_to_real(1.0),
            interval: f64_to_real(0.5),
            tolrange: f64_to_real(0.05),
        };
        let c_opt = CLROpt {
            mode: LrMode::Muscle as i32,
            useexisting: 0,
            uselimit: i32::from(uselimit),
            accel: 15.0,
            maxforce: 0.0,
            timeconst: 0.5,
            timestep: 0.01,
            inttotal: 1.0,
            interval: 0.5,
            tolrange: 0.05,
        };

        for act_idx in 0..2_usize {
            c_lr_model
                .set_length_range(i32::try_from(act_idx).unwrap(), &c_opt)
                .expect("C set_length_range");
            set_length_range(&mut r_lr_model, &mut r_lr_data, act_idx, &r_opt)
                .expect("Rust set_length_range");
        }

        let c_mjb = c_lr_model.to_mjb_bytes().expect("mjb after LR");
        let c_reloaded = load_model_mjb(&c_mjb).expect("reload mjb");
        let ctx = format!("set_length_range(uselimit={uselimit})");
        assert_eq!(
            compare_real_slice(
                &format!("{ctx}::actuator_lengthrange"),
                &r_lr_model.actuator_lengthrange,
                &c_reloaded.actuator_lengthrange,
                ParityMode::default()
            ),
            Ok(())
        );
        assert_eq!(
            compare_real_slice(
                &format!("{ctx}::actuator_acc0"),
                &r_lr_model.actuator_acc0,
                &c_reloaded.actuator_acc0,
                ParityMode::default()
            ),
            Ok(())
        );
    }
}

#[derive(Debug)]
struct LinearSpringActuatorPlugin;

impl ActuatorPlugin for LinearSpringActuatorPlugin {
    fn act_dim(&self) -> usize {
        1
    }

    fn act_dot(&self, view: ActuatorView<'_>, act_dot_out: &mut [Real]) {
        act_dot_out[0] = (view.ctrl - view.act[0]) * f64_to_real(10.0);
    }

    fn compute_force(&self, view: ActuatorView<'_>) -> Real {
        f64_to_real(20.0) * view.act[0]
            - f64_to_real(4.0) * view.length
            - f64_to_real(0.5) * view.velocity
    }
}

#[test]
fn analytical_derivatives_and_runtime_sensors_parity() {
    // 1. Quaternion derivative kernels `mjd_subQuat` and `mjd_quatIntegrate`.
    let qa_f64 = [
        0.923_879_532_511_286_7,
        0.220_942_382_690_394_57,
        -0.18,
        0.256,
    ];
    let qb_f64 = [0.85, -0.31, 0.29, -0.311_448_230_047_948_75];
    let qa_r = qa_f64.map(f64_to_real);
    let qb_r = qb_f64.map(f64_to_real);
    let mut c_da = [0.0_f64; 9];
    let mut c_db = [0.0_f64; 9];
    let mut r_da = [f64_to_real(0.0); 9];
    let mut r_db = [f64_to_real(0.0); 9];
    c_ops::sub_quat_deriv(&qa_f64, &qb_f64, Some(&mut c_da), Some(&mut c_db));
    sub_quat_deriv(&qa_r, &qb_r, Some(&mut r_da), Some(&mut r_db));
    assert_slice_parity("quat_deriv", "sub_quat_da", &r_da, &c_da);
    assert_slice_parity("quat_deriv", "sub_quat_db", &r_db, &c_db);

    let vel_f64 = [0.7, -1.2, 0.45];
    let vel_r = vel_f64.map(f64_to_real);
    let mut c_dq = [0.0_f64; 9];
    let mut c_dv = [0.0_f64; 9];
    let mut c_ds = [0.0_f64; 3];
    let mut r_dq = [f64_to_real(0.0); 9];
    let mut r_dv = [f64_to_real(0.0); 9];
    let mut r_ds = [f64_to_real(0.0); 3];
    c_ops::quat_integrate_deriv(&vel_f64, 0.02, &mut c_dq, &mut c_dv, &mut c_ds);
    quat_integrate_deriv(&vel_r, f64_to_real(0.02), &mut r_dq, &mut r_dv, &mut r_ds);
    assert_slice_parity("quat_deriv", "quat_int_dquat", &r_dq, &c_dq);
    assert_slice_parity("quat_deriv", "quat_int_dvel", &r_dv, &c_dv);
    assert_slice_parity("quat_deriv", "quat_int_dscale", &r_ds, &c_ds);

    // 2. Comprehensive Pos / Vel / Acc sensors + `mjd_smooth_vel` + `mjd_rne_vel_dense` parity.
    let sensor_xml = r#"
    <mujoco>
      <option density="1.2" viscosity="0.0002" wind="0.5 -0.2 0.1">
        <flag energy="enable"/>
      </option>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 0.1"/>
        <site name="origin_site" pos="0 0 0.5"/>
        <camera name="cam0" pos="0 -1.5 0.6" xyaxes="1 0 0 0 0.2 0.98" fovy="45" resolution="64 48"/>
        <body name="torso" pos="0 0 0.14">
          <freejoint/>
          <geom name="gtorso" type="box" size="0.12 0.1 0.15" mass="2.0"/>
          <site name="imu" pos="0 0 0.08" size="0.16"/>
          <site name="rf_site" pos="0 0 -0.1" euler="180 0 0"/>
          <body name="arm" pos="0.15 0 0.05">
            <joint name="jball" type="ball" damping="0.6"/>
            <geom name="garm" type="capsule" fromto="0 0 0 0.25 0 0" size="0.04" mass="0.8"/>
            <site name="s_arm" pos="0.25 0 0"/>
            <body name="hand" pos="0.25 0 0">
              <joint name="jwrist" type="hinge" axis="0 1 0" damping="0.4"/>
              <geom name="ghand" type="sphere" size="0.05" mass="0.4"/>
              <site name="s_hand" pos="0.05 0 0"/>
            </body>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="ten_arm" damping="0.7">
          <site site="imu"/>
          <site site="s_hand"/>
        </spatial>
      </tendon>
      <actuator>
        <general name="act_wrist" joint="jwrist" gainprm="12" biastype="affine" biasprm="0 -6 -1.2"/>
        <muscle name="act_ten" tendon="ten_arm" lengthrange="0.3 0.55"/>
      </actuator>
      <sensor>
        <clock/>
        <jointpos joint="jwrist"/>
        <jointvel joint="jwrist"/>
        <tendonpos tendon="ten_arm"/>
        <tendonvel tendon="ten_arm"/>
        <actuatorpos actuator="act_wrist"/>
        <actuatorvel actuator="act_wrist"/>
        <actuatorfrc actuator="act_wrist"/>
        <ballquat joint="jball"/>
        <ballangvel joint="jball"/>
        <framepos objtype="site" objname="s_hand" reftype="site" refname="origin_site"/>
        <framequat objtype="body" objname="arm"/>
        <framexaxis objtype="site" objname="s_hand"/>
        <framelinvel objtype="site" objname="s_hand"/>
        <frameangvel objtype="body" objname="arm"/>
        <framelinacc objtype="site" objname="s_hand"/>
        <frameangacc objtype="body" objname="arm"/>
        <subtreecom body="torso"/>
        <subtreelinvel body="torso"/>
        <subtreeangmom body="torso"/>
        <accelerometer site="imu"/>
        <velocimeter site="imu"/>
        <gyro site="imu"/>
        <force site="s_arm"/>
        <torque site="s_arm"/>
        <touch site="imu"/>
        <rangefinder site="rf_site"/>
        <camprojection site="s_hand" camera="cam0"/>
        <distance geom1="floor" geom2="ghand"/>
        <normal geom1="floor" geom2="ghand"/>
        <fromto geom1="floor" geom2="ghand"/>
        <insidesite site="imu" objtype="body" objname="torso"/>
        <contact geom1="floor" num="2" data="found force dist pos normal tangent" reduce="maxforce"/>
        <e_potential/>
        <e_kinetic/>
      </sensor>
    </mujoco>
    "#;

    let (c_model, r_model) = load_both_from_xml(sensor_xml);
    let mut c_data = c_model.make_data().expect("c sensor data");
    let mut r_data = make_data(&r_model);

    for v in 0..usize::try_from(r_model.nv).unwrap() {
        let val = 0.35 * ((v as f64) * 0.7 - 1.2);
        c_data.qvel_mut()[v] = val;
        r_data.qvel[v] = f64_to_real(val);
    }
    c_data.ctrl_mut()[0] = 0.5;
    c_data.ctrl_mut()[1] = 0.7;
    r_data.ctrl[0] = f64_to_real(0.5);
    r_data.ctrl[1] = f64_to_real(0.7);

    c_data.step();
    step(&r_model, &mut r_data);
    assert_step_state_parity("sensors_step", &r_model, &r_data, &c_data, true);

    let nd = usize::try_from(r_model.nD).unwrap();
    for flg_bias in [false, true] {
        c_data.smooth_vel(flg_bias);
        smooth_vel(&r_model, &mut r_data, flg_bias);
        assert_slice_parity(
            &format!("smooth_vel(flg_bias={flg_bias})"),
            "qDeriv",
            &r_data.qDeriv[..nd],
            c_data.q_deriv(),
        );
    }

    // Dense `mjd_rne_vel_dense` test on a dense-jacobian setting (`jacobian="dense"`).
    let dense_xml = sensor_xml.replace("<option ", r#"<option jacobian="dense" "#);
    let (c_dmodel, r_dmodel) = load_both_from_xml(&dense_xml);
    let mut c_ddata = c_dmodel.make_data().expect("c dense data");
    let mut r_ddata = make_data(&r_dmodel);
    for v in 0..usize::try_from(r_dmodel.nv).unwrap() {
        let val = 0.4 * ((v as f64) - 2.0);
        c_ddata.qvel_mut()[v] = val;
        r_ddata.qvel[v] = f64_to_real(val);
    }
    c_ddata.forward();
    forward(&r_dmodel, &mut r_ddata);
    c_ddata.rne_vel_dense();
    rne_vel_dense(&r_dmodel, &mut r_ddata);
    let d_nd = usize::try_from(r_dmodel.nD).unwrap();
    assert_slice_parity(
        "rne_vel_dense",
        "qDeriv",
        &r_ddata.qDeriv[..d_nd],
        c_ddata.q_deriv(),
    );

    // 3. Pure-Rust `ActuatorPlugin` & `ModelCallbacks::sensor` (`SensorType::User`) verification.
    let mut plugin_model = r_model.clone();
    plugin_model.actuator_plugin[0] = 0;
    plugin_model.actuator_actadr[0] = 0;
    plugin_model.actuator_actnum[0] = 1;
    plugin_model.actuator_actadr[1] = 1;
    plugin_model.na = 2;
    plugin_model.set_actuator_plugin(0, Arc::new(LinearSpringActuatorPlugin));

    let user_sensor_idx = plugin_model.sensor_type.len();
    let user_adr = i32::try_from(plugin_model.nsensordata).unwrap();
    plugin_model.nsensor += 1;
    plugin_model.nsensordata += 1;
    plugin_model.sensor_type.push(SensorType::User as i32);
    plugin_model
        .sensor_datatype
        .push(mujoco_types::DataType::Real as i32);
    plugin_model.sensor_needstage.push(Stage::Acc as i32);
    plugin_model.sensor_objtype.push(0);
    plugin_model.sensor_objid.push(0);
    plugin_model.sensor_reftype.push(0);
    plugin_model.sensor_refid.push(-1);
    plugin_model.sensor_intprm.extend_from_slice(&[0, 0, 0]);
    plugin_model.sensor_dim.push(1);
    plugin_model.sensor_adr.push(user_adr);
    plugin_model.sensor_cutoff.push(f64_to_real(5.0));
    plugin_model.sensor_noise.push(f64_to_real(0.0));
    plugin_model.sensor_history.extend_from_slice(&[0, 0]);
    plugin_model.sensor_historyadr.push(-1);
    plugin_model.sensor_delay.push(f64_to_real(0.0));
    plugin_model
        .sensor_interval
        .extend_from_slice(&[f64_to_real(0.0), f64_to_real(0.0)]);
    let ua_usize = usize::try_from(user_adr).unwrap();
    plugin_model.callbacks.sensor = Some(Arc::new(move |_model, data, stage, sensordata| {
        if stage == Stage::Acc {
            sensordata[ua_usize] = data.qpos[0] + data.qvel[0] + data.qacc[0] + f64_to_real(100.0);
        }
    }));

    let mut plugin_data = make_data(&plugin_model);
    plugin_data.ctrl[0] = f64_to_real(0.9);
    step(&plugin_model, &mut plugin_data);
    assert!(plugin_data.act[0] > f64_to_real(0.0));
    step(&plugin_model, &mut plugin_data);
    assert!(plugin_data.actuator_force[0].abs() > f64_to_real(0.0));
    // Cutoff of 5.0 clamps the +100.0 user sensor output to exactly 5.0.
    assert_eq!(plugin_data.sensordata[ua_usize], f64_to_real(5.0));
    assert_eq!(
        user_sensor_idx + 1,
        usize::try_from(plugin_model.nsensor).unwrap()
    );
}

#[test]
fn upstream_corpus_multistep_trajectory_parity() {
    let models: &[(&str, usize)] = &[
        ("model/humanoid/humanoid.xml", 8),
        ("model/tendon_arm/arm26.xml", 8),
        ("model/car/car.xml", 8),
        ("model/cube/cube_3x3x3.xml", 5),
        ("model/cards/cards.xml", 6),
        ("model/mug/mug.xml", 6),
        ("model/sleep/dominos.xml", 6),
        ("model/sleep/humanoid.xml", 6),
        ("model/surfacevel/treadmill.xml", 8),
        ("model/adhesion/fridge_door.xml", 8),
        ("model/speculative/newton.xml", 6),
        ("model/flex/cable.xml", 5),
        ("model/flex/curved_rods.xml", 5),
        ("model/flex/flag.xml", 5),
        ("model/flex/jelly.xml", 5),
        ("model/flex/softbox.xml", 5),
        ("model/flex/trilinear.xml", 5),
    ];

    for &(rel, nsteps) in models {
        let (c_model, r_model) = load_both_from_path(rel);
        let mut c_data = c_model.make_data().expect("c make_data");
        let mut r_data = make_data(&r_model);
        reset_data(&r_model, &mut r_data);
        c_data.reset();

        let nu = usize::try_from(r_model.nu).unwrap_or(0);
        for k in 0..nsteps {
            for u in 0..nu {
                let val = 0.2 * (((k + u) as f64) * 0.6).sin();
                c_data.ctrl_mut()[u] = val;
                r_data.ctrl[u] = f64_to_real(val);
            }
            c_data.step();
            step(&r_model, &mut r_data);
            assert_step_state_parity(&format!("{rel}@step{k}"), &r_model, &r_data, &c_data, false);
        }
    }
}

// ======================= Phase 4 Divergence Verification Tests =======================

/// `D-SKIP-AFTER-INVERSE`: `inv_position` leaves `efc_AR` empty when `DIAGEXACT` is disabled;
/// calling `forward_skip(..., Stage::Vel, false)` under `PGS` or `noslip` lazily projects `efc_AR`
/// instead of reading an unpopulated buffer.
#[test]
fn skip_after_inverse_populates_efc_ar() {
    let xml = r#"
    <mujoco>
      <option solver="PGS" noslip_iterations="3"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <body pos="0 0 0.06">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (_c_model, r_model) = load_both_from_xml(xml);
    let mut r_data = make_data(&r_model);

    inverse(&r_model, &mut r_data);
    assert!(r_data.nefc > 0);
    assert!(
        r_data.efc_AR.is_empty(),
        "inv_position without DIAGEXACT leaves efc_AR empty"
    );

    forward_skip(&r_model, &mut r_data, Stage::Vel, false);
    assert!(
        !r_data.efc_AR.is_empty(),
        "fwd_constraint lazily projects efc_AR before dual PGS/NoSlip"
    );
    assert!(r_data.qacc.iter().all(|x| x.is_finite()));
}

/// `D-LENGTHRANGE-NONFINITE`: `set_length_range` rejects non-finite/non-positive options upfront
/// and returns `Err(LengthRangeError::UnstableSimulation)` when an instability auto-resets `data`
/// instead of looping infinitely.
#[test]
fn lengthrange_rejects_nonfinite_and_resets() {
    let xml = r#"
    <mujoco>
      <worldbody>
        <body>
          <joint name="j" type="hinge" limited="true" range="-1 1"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <muscle joint="j"/>
      </actuator>
    </mujoco>
    "#;
    let (_c_model, mut r_model) = load_both_from_xml(xml);
    let mut r_data = make_data(&r_model);

    let bad_opt = MjLROpt {
        inttotal: Real::NAN,
        ..MjLROpt::default()
    };
    assert!(matches!(
        set_length_range(&mut r_model, &mut r_data, 0, &bad_opt),
        Err(LengthRangeError::InvalidOption { .. })
    ));

    let bad_accel = MjLROpt {
        accel: f64_to_real(-5.0),
        ..MjLROpt::default()
    };
    assert!(matches!(
        set_length_range(&mut r_model, &mut r_data, 0, &bad_accel),
        Err(LengthRangeError::InvalidOption { .. })
    ));

    // Extreme unstable muscle force causes `check_acc` / `check_vel` auto-reset during rollout,
    // which `set_length_range` detects and aborts cleanly with `Err`.
    let mut unstable_model = r_model.clone();
    unstable_model.opt.timestep = f64_to_real(0.01);
    unstable_model.actuator_gainprm[2] = f64_to_real(1.0e35);
    let mut unstable_data = make_data(&unstable_model);
    let sim_opt = MjLROpt {
        uselimit: 0,
        useexisting: 0,
        maxforce: f64_to_real(1.0e35),
        accel: f64_to_real(1.0e35),
        ..MjLROpt::default()
    };
    let res = set_length_range(&mut unstable_model, &mut unstable_data, 0, &sim_opt);
    assert!(
        res.is_err(),
        "extreme unstable muscle force must terminate cleanly with Err, got {res:?}"
    );
}

/// `D-ELLIPTIC-CONDIM2`: mutating a contact's `dim` to `2` in code under `cone="elliptic"` does
/// not overrun cone scratch buffers or panic during constraint instantiation or primal solve.
#[test]
fn elliptic_condim2_no_arena_overrun() {
    let xml = r#"
    <mujoco>
      <option cone="elliptic" solver="Newton"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <body pos="0 0 0.08">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1.0" condim="3"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (_c_model, r_model) = load_both_from_xml(xml);
    let mut r_data = make_data(&r_model);
    fwd_position(&r_model, &mut r_data);
    assert!(r_data.ncon > 0);
    r_data.contact[0].dim = 2;
    mujoco::constraint::make_constraint(&r_model, &mut r_data);
    mujoco::island::island(&r_model, &mut r_data);
    fwd_velocity(&r_model, &mut r_data);
    mujoco::fwd_actuation(&r_model, &mut r_data);
    mujoco::fwd_acceleration(&r_model, &mut r_data);
    mujoco::fwd_constraint(&r_model, &mut r_data);
    assert!(r_data.qacc.iter().all(|x| x.is_finite()));
}

/// `D-ISLAND-EFC-STATE`: `fwd_constraint` unconditionally synchronizes `iefc_state -> efc_state`
/// across all integrators (`Euler`, `RK4`, `Implicit`, `Discrete`) so `efc_state` matches
/// monolithic (`island="disable"`) constraint states.
#[test]
fn island_efc_state_synced_for_all_integrators() {
    for integrator in [Integrator::Euler, Integrator::Rk4, Integrator::Implicit] {
        let base_xml = r#"
        <mujoco>
          <option solver="Newton" cone="elliptic"/>
          <worldbody>
            <geom type="plane" size="3 3 0.1"/>
            <body pos="0 0 0.08">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="1.2"/>
            </body>
            <body pos="0.6 0 0.15">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="1.0"/>
            </body>
          </worldbody>
        </mujoco>
        "#;
        let (_c_isl, mut r_isl_model) = load_both_from_xml(base_xml);
        r_isl_model.opt.integrator = integrator as i32;
        let mut r_mono_model = r_isl_model.clone();
        r_mono_model.opt.disableflags |=
            i32::try_from(mujoco_types::DisableFlags::ISLAND.bits()).unwrap();

        let mut r_isl_data = make_data(&r_isl_model);
        let mut r_mono_data = make_data(&r_mono_model);
        // Start with a misleading warmstart so pre-solve `warmstart` state differs from converged state.
        r_isl_data.qacc_warmstart[2] = f64_to_real(50.0);
        r_mono_data.qacc_warmstart[2] = f64_to_real(50.0);

        forward(&r_isl_model, &mut r_isl_data);
        forward(&r_mono_model, &mut r_mono_data);

        let nefc = usize::try_from(r_isl_data.nefc).unwrap();
        assert!(nefc > 0 && r_isl_data.nisland > 0);
        assert_eq!(
            &r_isl_data.efc_state[..nefc],
            &r_mono_data.efc_state[..nefc],
            "efc_state under islands must match monolithic solver for {integrator:?}"
        );
    }
}

/// `D-FLUID-ELLIPSOID-DERIV`: `smooth_vel` scales ellipsoid fluid velocity derivatives by the
/// geom's `fluidcoef[0]` interaction multiplier and gates them on nonzero (not positive) medium
/// density or viscosity, matching central finite differences of `qfrc_passive`.
#[test]
fn ellipsoid_fluid_qderiv_matches_finite_differences() {
    // (density, viscosity). The second case has negative density and zero viscosity: `mj_fluid`
    // applies forces for it, and a positive-only gate in `smooth_vel` would emit no derivative.
    for (density, viscosity) in [(1.25, 0.015), (-1.25, 0.0)] {
        check_ellipsoid_fluid_qderiv(density, viscosity);
    }
}

fn check_ellipsoid_fluid_qderiv(density: f64, viscosity: f64) {
    let xml = r#"
    <mujoco>
      <option density="1.25" viscosity="0.015" wind="0.4 -0.3 0.2"/>
      <worldbody>
        <body pos="0 0 1">
          <freejoint/>
          <geom type="ellipsoid" size="0.14 0.09 0.06" mass="1.1"
                fluidshape="ellipsoid" fluidcoef="0.35 0.5 1.5 1.7 1.0"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (_c_model, mut r_model) = load_both_from_xml(xml);
    // Override after loading so both cases share one XML.
    r_model.opt.density = f64_to_real(density);
    r_model.opt.viscosity = f64_to_real(viscosity);
    let mut r_data = make_data(&r_model);
    let qvel0 = [1.3, -0.8, 0.6, 2.1, -1.5, 0.9];
    for (i, &v) in qvel0.iter().enumerate() {
        r_data.qvel[i] = f64_to_real(v);
    }
    forward(&r_model, &mut r_data);
    smooth_vel(&r_model, &mut r_data, false);

    let nv = 6_usize;
    let mut analytic = [[0.0_f64; 6]; 6];
    for r in 0..nv {
        let adr = usize::try_from(r_model.D_rowadr[r]).unwrap();
        let nnz = usize::try_from(r_model.D_rownnz[r]).unwrap();
        for k in 0..nnz {
            let c = usize::try_from(r_model.D_colind[adr + k]).unwrap();
            analytic[r][c] = f64::from(r_data.qDeriv[adr + k]);
        }
    }

    let eps = 1.0e-6_f64;
    let tol = 1.0e-5_f64;
    let mut max_fd = 0.0_f64;
    for col in 0..nv {
        let mut d_plus = r_data.clone();
        let mut d_minus = r_data.clone();
        d_plus.qvel[col] = f64_to_real(qvel0[col] + eps);
        d_minus.qvel[col] = f64_to_real(qvel0[col] - eps);
        fwd_velocity(&r_model, &mut d_plus);
        fwd_velocity(&r_model, &mut d_minus);
        for row in 0..nv {
            let fd = (f64::from(d_plus.qfrc_passive[row]) - f64::from(d_minus.qfrc_passive[row]))
                / (2.0 * eps);
            max_fd = max_fd.max(fd.abs());
            let err = (analytic[row][col] - fd).abs();
            assert!(
                err < tol,
                "density={density} viscosity={viscosity}: ellipsoid fluid qDeriv[{row},{col}] = {} \
                 != FD {} (err = {err})",
                analytic[row][col],
                fd
            );
        }
    }
    // Guard against a vacuous pass: a missing derivative is only caught if the true one is
    // well above the comparison tolerance.
    assert!(
        max_fd > 100.0 * tol,
        "density={density} viscosity={viscosity}: fluid derivative magnitude {max_fd} too small \
         to distinguish from a missing derivative"
    );
}

/// The Discrete integrator's fluid drag term keeps C's positive-only medium gate (`any_fluid` in
/// `mj_effBuild`), unlike `passive_vel`, which gates on nonzero (`D-FLUID-ELLIPSOID-DERIV`). This
/// pins C parity so the two gates are not unified by analogy. The positive case guards against a
/// vacuous pass where the metric path never allocates the term.
#[test]
fn discrete_metric_fluid_gate_stays_positive_only() {
    for (density, viscosity, expect_fluid) in
        [(1.25, 0.0, true), (-1.25, 0.0, false), (0.0, -0.015, false)]
    {
        let xml = format!(
            r#"
            <mujoco>
              <option integrator="discrete" density="{density}" viscosity="{viscosity}"/>
              <worldbody>
                <body pos="0 0 1">
                  <freejoint/>
                  <geom type="ellipsoid" size="0.14 0.09 0.06" mass="1.1"
                        fluidshape="ellipsoid" fluidcoef="0.35 0.5 1.5 1.7 1.0"/>
                </body>
              </worldbody>
            </mujoco>
            "#
        );
        let (c_model, r_model) = load_both_from_xml(&xml);
        let mut c_data = c_model.make_data().expect("c make_data");
        let mut r_data = make_data(&r_model);
        c_data.forward();
        forward(&r_model, &mut r_data);

        let ctx = format!("density={density} viscosity={viscosity}");
        assert_eq!(
            c_data.efm_fluid_allocated(),
            expect_fluid,
            "{ctx}: C efm_fluid allocation"
        );
        assert_eq!(
            !r_data.efm_fluid.is_empty(),
            expect_fluid,
            "{ctx}: Rust efm_fluid allocation must match C"
        );
    }
}

/// `D-INIT-SLEEP-MOCAP`: `make_data` / `reset_data` initializes `mocap_pos` and `mocap_quat`
/// before running the `sleep="init"` forward pass so mocap-welded or mocap-positioned bodies see
/// their authored pose rather than `(0, 0, 0)` / `(0, 0, 0, 0)`.
#[test]
fn init_sleep_forward_observes_initial_mocap_poses() {
    let xml = r#"
    <mujoco>
      <option><flag sleep="enable"/></option>
      <worldbody>
        <body name="target" mocap="true" pos="1.25 -0.5 0.75" quat="0.70710678 0 0 0.70710678">
          <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
        </body>
        <body name="sleeper" pos="0 0 0.5" sleep="init">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (_c_model, r_model) = load_both_from_xml(xml);
    let r_data = make_data(&r_model);
    assert_eq!(r_data.mocap_pos[0], f64_to_real(1.25));
    assert_eq!(r_data.mocap_pos[1], f64_to_real(-0.5));
    assert_eq!(r_data.mocap_pos[2], f64_to_real(0.75));
    // Body 1 (`target`) world `xpos` must reflect `mocap_pos`, not `(0, 0, 0)`.
    assert!((f64::from(r_data.xpos[3]) - 1.25).abs() < 1.0e-12);
    assert!((f64::from(r_data.xpos[4]) - (-0.5)).abs() < 1.0e-12);
    assert!((f64::from(r_data.xpos[5]) - 0.75).abs() < 1.0e-12);
}

/// `D-QDERIV-SLEEP`: `smooth_vel` clears all `qDeriv` entries even on `DoF` rows belonging to
/// trees that transitioned from awake to asleep mid-simulation.
#[test]
fn qderiv_clears_newly_sleeping_rows() {
    let xml = r#"
    <mujoco>
      <option sleep_tolerance="0.5">
        <flag sleep="enable"/>
      </option>
      <worldbody>
        <body name="b_sleep" pos="0 0 1">
          <joint name="j_sleep" type="hinge" damping="5.0"/>
          <geom type="sphere" size="0.1" mass="1.0" contype="0" conaffinity="0"/>
        </body>
        <body name="b_awake" pos="1 0 1">
          <joint name="j_awake" type="hinge" damping="3.0"/>
          <geom type="sphere" size="0.1" mass="1.0" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (_c_model, r_model) = load_both_from_xml(xml);
    let mut r_data = make_data(&r_model);
    r_data.qvel[0] = f64_to_real(0.01);
    r_data.qvel[1] = f64_to_real(50.0);

    // While both trees are awake, row 0 of `qDeriv` is populated (`-5.0`).
    forward(&r_model, &mut r_data);
    smooth_vel(&r_model, &mut r_data, true);
    let row0_adr = usize::try_from(r_model.D_rowadr[0]).unwrap();
    assert!(r_data.qDeriv[row0_adr].abs() > f64_to_real(1.0));

    // Step until tree 0 falls asleep (`mjMINAWAKE = 10` consecutive below-threshold steps).
    for _ in 0..20 {
        r_data.qvel[0] = f64_to_real(0.0);
        r_data.qvel[1] = f64_to_real(50.0);
        step(&r_model, &mut r_data);
    }
    assert_eq!(r_data.tree_awake[0], 0, "tree 0 should now be asleep");
    assert_eq!(r_data.tree_awake[1], 1, "tree 1 remains awake");

    smooth_vel(&r_model, &mut r_data, true);
    assert_eq!(
        r_data.qDeriv[row0_adr],
        f64_to_real(0.0),
        "newly sleeping tree row in qDeriv must be cleared to 0"
    );
}

/// `D-RK4-SLEEP`: when a tree transitions to sleep at the end of an `RK4` step while another high-
/// velocity tree stays awake, re-evaluating from `Stage::None` preserves stage-0 (`X[0]`) position
/// kinematics on the newly slept tree rather than leaving stage-3 trial positions in `xpos`.
#[test]
fn rk4_newly_slept_trees_keep_consistent_kinematics() {
    let xml = r#"
    <mujoco>
      <option timestep="0.02" integrator="RK4" gravity="0 0 0" sleep_tolerance="1.0">
        <flag sleep="enable"/>
      </option>
      <worldbody>
        <body name="sleeper" pos="0 0 0">
          <joint name="js" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.1" mass="1.0" contype="0" conaffinity="0"/>
        </body>
        <body name="runner" pos="0 2 0">
          <joint name="jr" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.1" mass="1.0" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    "#;
    let (_c_model, r_model) = load_both_from_xml(xml);
    let mut r_data = make_data(&r_model);
    r_data.qpos[0] = f64_to_real(0.5);
    r_data.qvel[0] = f64_to_real(0.01);
    r_data.qvel[1] = f64_to_real(20.0);

    // Step until `sleeper` goes to sleep (`mjMINAWAKE = 10` consecutive below-threshold steps).
    let mut slept_step = None;
    for s in 0..20 {
        let qpos_before = r_data.qpos[0];
        step(&r_model, &mut r_data);
        if r_data.tree_awake[0] == 0 {
            // On the exact transition step, `sleeper` had `qvel` zeroed before position integration
            // so `qpos[0] == qpos_before`, AND `xpos` of body 1 (`sleeper`) must match `qpos[0]`
            // (not the `X[3]` stage-3 trial position `qpos_before + dt * v_0`).
            assert_eq!(r_data.qpos[0], qpos_before);
            assert!(
                (f64::from(r_data.xpos[3]) - f64::from(r_data.qpos[0])).abs() < 1.0e-12,
                "newly slept body xpos ({}) must match X[0] qpos ({})",
                r_data.xpos[3],
                r_data.qpos[0]
            );
            slept_step = Some(s);
            break;
        }
    }
    assert!(
        slept_step.is_some(),
        "sleeper tree must transition to sleep"
    );
}

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

//! Phase 5 differential conformance suite: finite-difference derivatives (`mjd_passive_velFD`,
//! `mjd_smooth_velFD`, `mjd_stepFD`, `mjd_transitionFD`, `mjd_inverseFD`), remaining runtime
//! sensors (camera rangefinders, tactile, magnetometer, limits, delayed/interval history, contact
//! reductions, enclosed insidesite), and direct analytical derivative & effective metric parity
//! against the in-tree C MuJoCo 4.1.1 oracle (`build/lib/libmujoco`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mujoco::{
    DerivativeFdError, EnableFlags, Integrator, InverseFdOut, MjModel, Real, StepFdOut,
    derivative::{
        actuator_vel, flex_bend_mul, flex_interp_cache_krot, flex_interp_mul, flex_stretch_mul,
        free_bias_vel, free_gyro_joints, free_mhat, passive_vel, smooth_vel,
    },
    forward, fwd_velocity, inverse_fd, load_model_mjb, make_data,
    metric::{eff_lower, eff_lower_cap, eff_mul_add, eff_prec, eff_shift, eff_solve},
    passive_vel_fd, smooth_vel_fd, step, step_fd, transition_fd,
};
use mujoco_sys_oracle::OracleModel;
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
    let c_model = OracleModel::from_xml(xml).expect("C oracle compile XML");
    let mjb = c_model.to_mjb_bytes().expect("C oracle save MJB");
    let r_model = load_model_mjb(&mjb).expect("Rust load MJB");
    (c_model, r_model)
}

fn load_both_from_path(rel_path: &str) -> (OracleModel, MjModel) {
    let path = repo_root().join(rel_path);
    let c_model = OracleModel::from_xml_path(&path).expect("C oracle load XML path");
    let mjb = c_model.to_mjb_bytes().expect("C oracle save MJB");
    let r_model = load_model_mjb(&mjb).expect("Rust load MJB");
    (c_model, r_model)
}

#[inline]
fn to_reals(slice: &[f64]) -> Vec<Real> {
    slice.iter().copied().map(f64_to_real).collect()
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

fn assert_fd_slice_parity(ctx: &str, name: &str, rust_slice: &[Real], c_slice: &[f64]) {
    assert_slice_parity(ctx, name, rust_slice, c_slice);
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

#[test]
fn passive_vel_fd_and_smooth_vel_fd_parity() {
    let xml = r#"
    <mujoco>
      <option timestep="0.005" density="1.2" viscosity="0.0005" wind="0.4 -0.3 0.2"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <body name="base" pos="0 0 0.8">
          <freejoint/>
          <geom type="box" size="0.12 0.1 0.08" mass="2.5"/>
          <site name="s_base" pos="0.05 0.04 0.02"/>
          <body name="link1" pos="0.15 0 0">
            <joint name="jball" type="ball" damping="0.8" stiffness="4.0"/>
            <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.04" mass="0.9"/>
            <site name="s_mid" pos="0.25 0.03 0"/>
            <body name="link2" pos="0.25 0 0">
              <joint name="jhinge" type="hinge" axis="0 1 0" damping="0.5"
                     stiffness="3.0" limited="true" range="-1.2 1.2"/>
              <geom type="sphere" size="0.05" mass="0.6"/>
              <site name="s_tip" pos="0.05 0 -0.02"/>
            </body>
          </body>
        </body>
        <body name="slider" pos="0.6 0 0.5">
          <joint name="jslide" type="slide" axis="1 0 0" damping="1.2 0.4 0.15" stiffness="5.0"/>
          <geom type="sphere" size="0.06" mass="1.1"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="ten" damping="0.9" stiffness="10.0" springlength="0.2">
          <site site="s_base"/>
          <site site="s_tip"/>
        </spatial>
      </tendon>
      <actuator>
        <general name="a_hinge" joint="jhinge" gainprm="10" biastype="affine"
                 biasprm="0 -4 -0.9" ctrlrange="-2 2" ctrllimited="true"/>
        <muscle name="a_ten" tendon="ten" lengthrange="0.2 0.6"/>
        <general name="a_slide" joint="jslide" dyntype="filter" dynprm="0.1"
                 gainprm="8" biastype="affine" biasprm="0 -2 -0.5"/>
      </actuator>
    </mujoco>
    "#;

    let (c_model, r_model) = load_both_from_xml(xml);
    let mut c_data = c_model.make_data().expect("c data");
    let mut r_data = make_data(&r_model);

    let nv = usize::try_from(r_model.nv).unwrap();
    let na = usize::try_from(r_model.na).unwrap();
    let nu = usize::try_from(r_model.nu).unwrap();
    let nd = usize::try_from(r_model.nD).unwrap();

    for i in 0..nv {
        let v = 0.45 * ((i as f64) * 0.6 - 1.7);
        c_data.qvel_mut()[i] = v;
        r_data.qvel[i] = f64_to_real(v);
    }
    for i in 0..na {
        let a = 0.3 + 0.2 * (i as f64);
        c_data.act_mut()[i] = a;
        r_data.act[i] = f64_to_real(a);
    }
    for i in 0..nu {
        let u = 0.4 - 0.35 * (i as f64);
        c_data.ctrl_mut()[i] = u;
        r_data.ctrl[i] = f64_to_real(u);
    }

    c_data.forward();
    forward(&r_model, &mut r_data);

    // 1. Direct analytical `passive_vel` and `actuator_vel` parity.
    c_data.q_deriv_mut().fill(0.0);
    r_data.qDeriv.fill(0.0);
    c_data.passive_vel();
    passive_vel(&r_model, &mut r_data);
    assert_slice_parity(
        "analytical",
        "passive_vel",
        &r_data.qDeriv[..nd],
        c_data.q_deriv(),
    );

    c_data.q_deriv_mut().fill(0.0);
    r_data.qDeriv.fill(0.0);
    c_data.actuator_vel();
    actuator_vel(&r_model, &mut r_data);
    assert_slice_parity(
        "analytical",
        "actuator_vel",
        &r_data.qDeriv[..nd],
        c_data.q_deriv(),
    );

    // 2. `passive_vel_fd` parity (assumes `fwd_velocity` already called).
    let eps = 1e-6_f64;
    c_data.fwd_velocity();
    fwd_velocity(&r_model, &mut r_data);
    c_data.q_deriv_mut().fill(0.0);
    r_data.qDeriv.fill(0.0);
    c_data.passive_vel_fd(eps);
    passive_vel_fd(&r_model, &mut r_data, f64_to_real(eps)).expect("passive_vel_fd");
    assert_fd_slice_parity(
        "fd",
        "passive_vel_fd",
        &r_data.qDeriv[..nd],
        c_data.q_deriv(),
    );
    assert_slice_parity("fd_post", "qvel", &r_data.qvel, c_data.qvel());
    assert_slice_parity(
        "fd_post",
        "qfrc_passive",
        &r_data.qfrc_passive,
        c_data.qfrc_passive(),
    );

    // 3. `smooth_vel_fd` parity.
    c_data.q_deriv_mut().fill(0.0);
    r_data.qDeriv.fill(0.0);
    c_data.smooth_vel_fd(eps);
    smooth_vel_fd(&r_model, &mut r_data, f64_to_real(eps)).expect("smooth_vel_fd");
    assert_fd_slice_parity(
        "fd",
        "smooth_vel_fd",
        &r_data.qDeriv[..nd],
        c_data.q_deriv(),
    );
    assert_slice_parity("fd_post", "qvel", &r_data.qvel, c_data.qvel());
    assert_slice_parity(
        "fd_post",
        "qfrc_actuator",
        &r_data.qfrc_actuator,
        c_data.qfrc_actuator(),
    );
}

#[test]
fn transition_fd_all_integrators_forward_and_centered_parity() {
    let base_xml = r#"
    <mujoco>
      <option timestep="0.005" integrator="__INT__" solver="Newton" iterations="30">
        <flag energy="enable"/>
      </option>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 0.1"/>
        <body name="box" pos="0 0 0.13">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.14" mass="1.8"/>
          <site name="s_box" pos="0.06 0.04 0.03"/>
          <body name="arm" pos="0.12 0 0.05">
            <joint name="j1" type="hinge" axis="0 1 0" damping="0.5 0.2 0.1" stiffness="3.0"/>
            <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.03" mass="0.5"/>
            <site name="s_arm" pos="0.2 0 0"/>
          </body>
        </body>
        <body name="pend" pos="0.6 0 0.6">
          <joint name="j2" type="hinge" axis="0 1 0" damping="0.3" stiffness="2.0"/>
          <geom type="sphere" size="0.05" mass="0.7"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="t0" damping="0.4" stiffness="6.0">
          <site site="s_box"/>
          <site site="s_arm"/>
        </spatial>
      </tendon>
      <actuator>
        <general name="u_low" joint="j1" ctrlrange="-1 1" ctrllimited="true"
                 gainprm="8" biastype="affine" biasprm="0 -2 -0.3"/>
        <general name="u_hi" joint="j2" ctrlrange="-1 1" ctrllimited="true"
                 gainprm="6" dyntype="filter" dynprm="0.08"/>
        <general name="u_tight" joint="j2" ctrlrange="0.0 1e-8" ctrllimited="true" gainprm="5"/>
        <muscle name="u_ten" tendon="t0" lengthrange="0.15 0.45"/>
      </actuator>
      <sensor>
        <jointpos joint="j1"/>
        <jointvel joint="j1"/>
        <actuatorfrc actuator="u_low"/>
        <accelerometer site="s_box"/>
        <e_potential/>
        <e_kinetic/>
      </sensor>
    </mujoco>
    "#;

    let eps = 1e-6_f64;

    for integrator in ["Euler", "implicit", "implicitfast", "discrete"] {
        let xml = base_xml.replace("__INT__", integrator);
        let (c_model, r_model) = load_both_from_xml(&xml);
        let mut c_data = c_model.make_data().expect("c data");
        let mut r_data = make_data(&r_model);

        let nv = usize::try_from(r_model.nv).unwrap();
        let na = usize::try_from(r_model.na).unwrap();
        let nu = usize::try_from(r_model.nu).unwrap();
        let ns = usize::try_from(r_model.nsensordata).unwrap();
        let ndx = 2 * nv + na;

        for i in 0..nv {
            let v = 0.25 * ((i as f64) - 3.0);
            c_data.qvel_mut()[i] = v;
            r_data.qvel[i] = f64_to_real(v);
        }
        // Exercise lower bound, upper bound, tighter-than-eps range, and interior control.
        let ctrls = [-1.0_f64, 1.0, 0.5e-8, 0.4];
        for (i, &u) in ctrls.iter().enumerate() {
            c_data.ctrl_mut()[i] = u;
            r_data.ctrl[i] = f64_to_real(u);
        }
        for i in 0..na {
            let a = 0.25 + 0.1 * (i as f64);
            c_data.act_mut()[i] = a;
            r_data.act[i] = f64_to_real(a);
        }

        // Advance one step to populate contacts & warmstart before FD.
        c_data.step();
        step(&r_model, &mut r_data);

        let saved_qpos = r_data.qpos.clone();
        let saved_qvel = r_data.qvel.clone();
        let saved_act = r_data.act.clone();
        let saved_ctrl = r_data.ctrl.clone();
        let saved_warm = r_data.qacc_warmstart.clone();
        let saved_time = r_data.time;

        for centered in [false, true] {
            let ctx = format!("transition_fd({integrator},centered={centered})");
            let mut c_a = vec![0.0_f64; ndx * ndx];
            let mut c_b = vec![0.0_f64; ndx * nu];
            let mut c_c = vec![0.0_f64; ns * ndx];
            let mut c_d = vec![0.0_f64; ns * nu];

            let mut r_a = vec![0.0 as Real; ndx * ndx];
            let mut r_b = vec![0.0 as Real; ndx * nu];
            let mut r_c = vec![0.0 as Real; ns * ndx];
            let mut r_d = vec![0.0 as Real; ns * nu];

            c_data.transition_fd(
                eps,
                centered,
                Some(&mut c_a),
                Some(&mut c_b),
                Some(&mut c_c),
                Some(&mut c_d),
            );
            transition_fd(
                &r_model,
                &mut r_data,
                f64_to_real(eps),
                centered,
                Some(&mut r_a),
                Some(&mut r_b),
                Some(&mut r_c),
                Some(&mut r_d),
            )
            .expect("Rust transition_fd");

            assert_fd_slice_parity(&ctx, "A", &r_a, &c_a);
            assert_fd_slice_parity(&ctx, "B", &r_b, &c_b);
            assert_fd_slice_parity(&ctx, "C", &r_c, &c_c);
            assert_fd_slice_parity(&ctx, "D", &r_d, &c_d);

            // Verify zero state mutation after `transition_fd`.
            assert_eq!(r_data.time, saved_time);
            assert_eq!(r_data.qpos, saved_qpos);
            assert_eq!(r_data.qvel, saved_qvel);
            assert_eq!(r_data.act, saved_act);
            assert_eq!(r_data.ctrl, saved_ctrl);
            assert_eq!(r_data.qacc_warmstart, saved_warm);
        }

        // Also verify skipsensor subset (`B` only, no sensors requested) matches full `B`.
        let mut c_b_only = vec![0.0_f64; ndx * nu];
        let mut r_b_only = vec![0.0 as Real; ndx * nu];
        c_data.transition_fd(eps, true, None, Some(&mut c_b_only), None, None);
        transition_fd(
            &r_model,
            &mut r_data,
            f64_to_real(eps),
            true,
            None,
            Some(&mut r_b_only),
            None,
            None,
        )
        .expect("Rust transition_fd B-only");
        assert_fd_slice_parity(&format!("b_only({integrator})"), "B", &r_b_only, &c_b_only);
    }

    // Upstream humanoid (`nq != nv`, contacts, tendons, 21 actuators) + `nq == nv` linear pendulum.
    {
        let (c_model, r_model) = load_both_from_path("model/humanoid/humanoid.xml");
        let mut c_data = c_model.make_data().expect("c humanoid");
        let mut r_data = make_data(&r_model);
        let nu = usize::try_from(r_model.nu).unwrap();
        let nv = usize::try_from(r_model.nv).unwrap();
        let na = usize::try_from(r_model.na).unwrap();
        let ndx = 2 * nv + na;
        for i in 0..nu {
            let u = 0.1 * (((i % 5) as f64) - 2.0);
            c_data.ctrl_mut()[i] = u;
            r_data.ctrl[i] = f64_to_real(u);
        }
        c_data.step();
        step(&r_model, &mut r_data);

        let mut c_a = vec![0.0_f64; ndx * ndx];
        let mut c_b = vec![0.0_f64; ndx * nu];
        let mut r_a = vec![0.0 as Real; ndx * ndx];
        let mut r_b = vec![0.0 as Real; ndx * nu];
        c_data.transition_fd(eps, false, Some(&mut c_a), Some(&mut c_b), None, None);
        transition_fd(
            &r_model,
            &mut r_data,
            f64_to_real(eps),
            false,
            Some(&mut r_a),
            Some(&mut r_b),
            None,
            None,
        )
        .expect("humanoid transition_fd");
        assert_fd_slice_parity("humanoid", "A", &r_a, &c_a);
        assert_fd_slice_parity("humanoid", "B", &r_b, &c_b);
    }

    // Explicit `nq == nv` actuated 2-link system with `na > 0`, `nu > 0`, and `ns > 0`
    // (exercises the fast `nq == nv` branch in `state_diff`).
    {
        let nq_eq_nv_xml = r#"
        <mujoco>
          <option timestep="0.01" integrator="implicit"/>
          <worldbody>
            <body name="l1" pos="0 0 1">
              <joint name="h1" type="hinge" axis="0 1 0" damping="0.4" stiffness="3.0"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.03" mass="1.0"/>
              <body name="l2" pos="0 0 -0.4">
                <joint name="h2" type="hinge" axis="0 1 0" damping="0.3" stiffness="2.0"/>
                <geom type="sphere" pos="0 0 -0.3" size="0.05" mass="0.6"/>
              </body>
            </body>
          </worldbody>
          <actuator>
            <general name="a1" joint="h1" dyntype="filter" dynprm="0.1" gainprm="10"/>
            <motor name="a2" joint="h2" gear="5"/>
          </actuator>
          <sensor>
            <jointpos joint="h1"/>
            <jointvel joint="h2"/>
            <actuatorfrc actuator="a1"/>
          </sensor>
        </mujoco>
        "#;
        let (c_model, r_model) = load_both_from_xml(nq_eq_nv_xml);
        assert_eq!(r_model.nq, r_model.nv);
        let mut c_data = c_model.make_data().expect("c nq==nv");
        let mut r_data = make_data(&r_model);
        c_data.qpos_mut()[0] = 0.3;
        c_data.qpos_mut()[1] = -0.4;
        c_data.qvel_mut()[0] = 0.5;
        c_data.qvel_mut()[1] = -0.2;
        c_data.act_mut()[0] = 0.25;
        c_data.ctrl_mut()[0] = 0.6;
        c_data.ctrl_mut()[1] = -0.3;
        r_data
            .qpos
            .copy_from_slice(&[f64_to_real(0.3), f64_to_real(-0.4)]);
        r_data
            .qvel
            .copy_from_slice(&[f64_to_real(0.5), f64_to_real(-0.2)]);
        r_data.act[0] = f64_to_real(0.25);
        r_data
            .ctrl
            .copy_from_slice(&[f64_to_real(0.6), f64_to_real(-0.3)]);

        let ndx = 2 * usize::try_from(r_model.nv).unwrap() + usize::try_from(r_model.na).unwrap();
        let nu = usize::try_from(r_model.nu).unwrap();
        let ns = usize::try_from(r_model.nsensordata).unwrap();
        let mut c_a = vec![0.0_f64; ndx * ndx];
        let mut c_b = vec![0.0_f64; ndx * nu];
        let mut c_c = vec![0.0_f64; ns * ndx];
        let mut c_d = vec![0.0_f64; ns * nu];
        let mut r_a = vec![0.0 as Real; ndx * ndx];
        let mut r_b = vec![0.0 as Real; ndx * nu];
        let mut r_c = vec![0.0 as Real; ns * ndx];
        let mut r_d = vec![0.0 as Real; ns * nu];

        c_data.transition_fd(
            eps,
            true,
            Some(&mut c_a),
            Some(&mut c_b),
            Some(&mut c_c),
            Some(&mut c_d),
        );
        transition_fd(
            &r_model,
            &mut r_data,
            f64_to_real(eps),
            true,
            Some(&mut r_a),
            Some(&mut r_b),
            Some(&mut r_c),
            Some(&mut r_d),
        )
        .expect("nq==nv transition_fd");
        assert_fd_slice_parity("nq_eq_nv", "A", &r_a, &c_a);
        assert_fd_slice_parity("nq_eq_nv", "B", &r_b, &c_b);
        assert_fd_slice_parity("nq_eq_nv", "C", &r_c, &c_c);
        assert_fd_slice_parity("nq_eq_nv", "D", &r_d, &c_d);
    }

    // Deformable IPC continuation state save/restore parity inside `transition_fd`.
    {
        let ipc_xml = r#"
        <mujoco>
          <option timestep="0.005" integrator="discrete" solver="CG">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <geom name="floor" type="plane" size="2 2 0.1"/>
            <flexcomp name="patch" type="grid" count="2 2 1" spacing="0.15 0.15 0.15"
                      pos="0 0 0.02" dim="2" radius="0.015" mass="0.4">
              <edge equality="false"/>
              <elasticity young="500" poisson="0.2" thickness="0.01" damping="0.5"/>
              <contact condim="3"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        "#;
        let (c_model, r_model) = load_both_from_xml(ipc_xml);
        let mut c_data = c_model.make_data().expect("c ipc");
        let mut r_data = make_data(&r_model);
        for _ in 0..3 {
            c_data.step();
            step(&r_model, &mut r_data);
        }
        let saved_lambda = r_data.flexvert_lambda.clone();
        let saved_conage = r_data.flexvert_conage.clone();

        let nv = usize::try_from(r_model.nv).unwrap();
        let ndx = 2 * nv;
        let mut c_a = vec![0.0_f64; ndx * ndx];
        let mut r_a = vec![0.0 as Real; ndx * ndx];
        c_data.transition_fd(1e-6, true, Some(&mut c_a), None, None, None);
        transition_fd(
            &r_model,
            &mut r_data,
            f64_to_real(1e-6),
            true,
            Some(&mut r_a),
            None,
            None,
            None,
        )
        .expect("ipc transition_fd");
        assert_fd_slice_parity("ipc_cloth", "A", &r_a, &c_a);
        assert_eq!(r_data.flexvert_lambda, saved_lambda);
        assert_eq!(r_data.flexvert_conage, saved_conage);
    }
}

#[test]
fn inverse_fd_with_and_without_actuation_and_mass_jacobian_parity() {
    let base_xml = r#"
    <mujoco>
      <option timestep="0.005" integrator="__INT__" jacobian="__JAC__">
        <flag energy="enable"/>
      </option>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 0.1"/>
        <body name="root" pos="0 0 0.12">
          <freejoint/>
          <geom type="sphere" size="0.14" mass="2.0"/>
          <site name="s_root" pos="0 0 0.05"/>
          <body name="arm" pos="0.15 0 0">
            <joint name="jball" type="ball" damping="0.4" stiffness="2.0"/>
            <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.03" mass="0.6"/>
            <body name="tip" pos="0.2 0 0">
              <joint name="jhinge" type="hinge" axis="0 1 0" damping="0.3" stiffness="3.5"/>
              <geom type="sphere" size="0.04" mass="0.4"/>
              <site name="s_tip" pos="0.04 0 0"/>
            </body>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="ten" damping="0.5" stiffness="4.0">
          <site site="s_root"/>
          <site site="s_tip"/>
        </spatial>
      </tendon>
      <actuator>
        <general name="a1" joint="jhinge" gainprm="12" biastype="affine" biasprm="0 -3 -0.5"/>
        <general name="a2" tendon="ten" gainprm="5" biastype="affine" biasprm="0 -1 -0.2"/>
      </actuator>
      <sensor>
        <jointpos joint="jhinge"/>
        <jointvel joint="jhinge"/>
        <actuatorfrc actuator="a1"/>
        <jointactuatorfrc joint="jhinge"/>
        <accelerometer site="s_tip"/>
        <force site="s_tip"/>
      </sensor>
    </mujoco>
    "#;

    let eps = 1e-6_f64;

    for (integrator, jac) in [
        ("Euler", "sparse"),
        ("Euler", "dense"),
        ("implicit", "sparse"),
        ("implicitfast", "sparse"),
        ("discrete", "sparse"),
    ] {
        let xml = base_xml
            .replace("__INT__", integrator)
            .replace("__JAC__", jac);
        let (c_model, r_model) = load_both_from_xml(&xml);
        let mut c_data = c_model.make_data().expect("c inv data");
        let mut r_data = make_data(&r_model);

        let nv = usize::try_from(r_model.nv).unwrap();
        let nc = usize::try_from(r_model.nC).unwrap();
        let ns = usize::try_from(r_model.nsensordata).unwrap();

        for i in 0..nv {
            let v = 0.3 * ((i as f64) - 4.0);
            let a = -0.2 * ((i as f64) - 3.5);
            c_data.qvel_mut()[i] = v;
            r_data.qvel[i] = f64_to_real(v);
            c_data.qacc_mut()[i] = a;
            r_data.qacc[i] = f64_to_real(a);
        }
        c_data.ctrl_mut()[0] = 0.6;
        c_data.ctrl_mut()[1] = -0.4;
        r_data.ctrl[0] = f64_to_real(0.6);
        r_data.ctrl[1] = f64_to_real(-0.4);

        for flg_actuation in [false, true] {
            let ctx = format!("inverse_fd({integrator},{jac},act={flg_actuation})");

            let mut c_df_dq = vec![0.0_f64; nv * nv];
            let mut c_df_dv = vec![0.0_f64; nv * nv];
            let mut c_df_da = vec![0.0_f64; nv * nv];
            let mut c_ds_dq = vec![0.0_f64; nv * ns];
            let mut c_ds_dv = vec![0.0_f64; nv * ns];
            let mut c_ds_da = vec![0.0_f64; nv * ns];
            let mut c_dm_dq = vec![0.0_f64; nv * nc];

            let mut r_df_dq = vec![0.0 as Real; nv * nv];
            let mut r_df_dv = vec![0.0 as Real; nv * nv];
            let mut r_df_da = vec![0.0 as Real; nv * nv];
            let mut r_ds_dq = vec![0.0 as Real; nv * ns];
            let mut r_ds_dv = vec![0.0 as Real; nv * ns];
            let mut r_ds_da = vec![0.0 as Real; nv * ns];
            let mut r_dm_dq = vec![0.0 as Real; nv * nc];

            c_data.inverse_fd(
                eps,
                flg_actuation,
                Some(&mut c_df_dq),
                Some(&mut c_df_dv),
                Some(&mut c_df_da),
                Some(&mut c_ds_dq),
                Some(&mut c_ds_dv),
                Some(&mut c_ds_da),
                Some(&mut c_dm_dq),
            );
            inverse_fd(
                &r_model,
                &mut r_data,
                f64_to_real(eps),
                flg_actuation,
                InverseFdOut {
                    df_dq: Some(&mut r_df_dq),
                    df_dv: Some(&mut r_df_dv),
                    df_da: Some(&mut r_df_da),
                    ds_dq: Some(&mut r_ds_dq),
                    ds_dv: Some(&mut r_ds_dv),
                    ds_da: Some(&mut r_ds_da),
                    dm_dq: Some(&mut r_dm_dq),
                },
            )
            .expect("Rust inverse_fd");

            assert_fd_slice_parity(&ctx, "DfDq", &r_df_dq, &c_df_dq);
            assert_fd_slice_parity(&ctx, "DfDv", &r_df_dv, &c_df_dv);
            assert_fd_slice_parity(&ctx, "DfDa", &r_df_da, &c_df_da);
            assert_fd_slice_parity(&ctx, "DsDq", &r_ds_dq, &c_ds_dq);
            assert_fd_slice_parity(&ctx, "DsDv", &r_ds_dv, &c_ds_dv);
            assert_fd_slice_parity(&ctx, "DsDa", &r_ds_da, &c_ds_da);
            assert_fd_slice_parity(&ctx, "DmDq", &r_dm_dq, &c_dm_dq);
        }
    }
}

#[test]
fn fd_ctrl_columns_runs_passive_callback() {
    // Regression test for `D-FD-CTRL-COLUMNS`: when `ModelCallbacks::passive` is registered,
    // `step_fd` / `transition_fd` must step ctrl and act perturbation columns from `Stage::Pos`
    // rather than skipping `mj_passive` at `Stage::Vel`.
    let xml = r#"
    <mujoco>
      <option timestep="0.01" integrator="Euler"/>
      <worldbody>
        <body name="b" pos="0 0 0">
          <joint name="j" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
      </worldbody>
      <actuator>
        <general name="a" joint="j" dyntype="filter" dynprm="0.1" gainprm="4"/>
      </actuator>
    </mujoco>
    "#;
    let (_, mut model) = load_both_from_xml(xml);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    model.callbacks.passive = Some(Arc::new(move |_model, data, qfrc_passive| {
        calls_cb.fetch_add(1, Ordering::Relaxed);
        qfrc_passive[0] -= f64_to_real(0.25) * data.qvel[0];
    }));

    let mut data = make_data(&model);
    data.ctrl[0] = f64_to_real(0.5);
    data.act[0] = f64_to_real(0.2);

    // Centered B-only FD (1 baseline + 2 ctrl nudges = 3 passive callback invocations).
    let mut b = [0.0 as Real; 3];
    transition_fd(
        &model,
        &mut data,
        f64_to_real(1e-6),
        true,
        None,
        Some(&mut b),
        None,
        None,
    )
    .expect("transition_fd with passive callback");
    assert_eq!(
        calls.load(Ordering::Relaxed),
        3,
        "passive callback must run on baseline + both ctrl columns (D-FD-CTRL-COLUMNS)"
    );

    // Centered act-only `step_fd` (1 baseline + 2 act nudges = 3 passive callback invocations).
    calls.store(0, Ordering::Relaxed);
    let mut dy_da = [0.0 as Real; 3];
    step_fd(
        &model,
        &mut data,
        f64_to_real(1e-6),
        true,
        StepFdOut {
            dy_da: Some(&mut dy_da),
            ..StepFdOut::default()
        },
    )
    .expect("step_fd act column with passive callback");
    assert_eq!(
        calls.load(Ordering::Relaxed),
        3,
        "passive callback must run on baseline + both act columns (D-FD-CTRL-COLUMNS)"
    );

    // Verify unsupported modes return typed errors instead of panicking/aborting.
    model.opt.enableflags |= i32::try_from(EnableFlags::SLEEP.bits()).unwrap();
    assert_eq!(
        transition_fd(
            &model,
            &mut data,
            f64_to_real(1e-6),
            true,
            None,
            Some(&mut b),
            None,
            None
        ),
        Err(DerivativeFdError::SleepNotSupported)
    );
    assert_eq!(
        inverse_fd(
            &model,
            &mut data,
            f64_to_real(1e-6),
            false,
            InverseFdOut::default()
        ),
        Err(DerivativeFdError::SleepNotSupported)
    );
    model.opt.enableflags &= !i32::try_from(EnableFlags::SLEEP.bits()).unwrap();

    model.opt.integrator = Integrator::Rk4 as i32;
    assert_eq!(
        transition_fd(
            &model,
            &mut data,
            f64_to_real(1e-6),
            true,
            None,
            Some(&mut b),
            None,
            None
        ),
        Err(DerivativeFdError::Rk4NotSupported)
    );
    assert_eq!(
        inverse_fd(
            &model,
            &mut data,
            f64_to_real(1e-6),
            false,
            InverseFdOut::default()
        ),
        Err(DerivativeFdError::Rk4NotSupported)
    );
}

#[test]
fn remaining_sensors_camera_tactile_limits_history_parity() {
    // 1. Magnetometer, perspective/orthographic camera rangefinders, joint/tendon limits &
    //    actuator forces, FrameYAxis/FrameZAxis + referenced frames, Contact reductions
    //    (`none`, `mindist`, `maxforce`, `netforce`, site & xbody filters, linvel/angvel),
    //    enclosed Hausdorff `insidesite`, site-plane & site-geom distances, and cutoffs.
    let xml = r#"
    <mujoco>
      <option timestep="0.01" magnetic="0.25 -0.4 0.85"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <site name="ref_site" pos="0.1 -0.2 0.3" euler="15 -25 35" size="0.4" type="box"/>
        <site name="query_site" pos="0.0 0.0 0.3" size="0.08" type="sphere"/>
        <camera name="cam_persp" pos="0 -1.2 0.5" xyaxes="1 0 0 0 0.15 0.99"
                fovy="50" resolution="4 3"/>
        <camera name="cam_ortho" mode="fixed" projection="orthographic" fovy="1.2"
                pos="0 -1.2 0.5" xyaxes="1 0 0 0 0 1" resolution="3 2"/>
        <body name="box_body" pos="0 0 0.09">
          <freejoint/>
          <geom name="box_geom" type="box" size="0.12 0.12 0.1" mass="2.0"/>
          <site name="mag_site" pos="0 0 0.05" euler="20 30 -10" size="0.05"/>
          <body name="arm" pos="0.15 0 0.05">
            <joint name="jlim" type="hinge" axis="0 1 0" limited="true" range="-0.2 0.2"/>
            <geom name="arm_geom" type="capsule" fromto="0 0 0 0.25 0 0" size="0.04" mass="0.8"/>
            <site name="s_arm" pos="0.25 0 0" size="0.04"/>
          </body>
        </body>
        <body name="slider" pos="0.5 0 0.4">
          <joint name="jslide" type="slide" axis="1 0 0" limited="true" range="-0.1 0.1"/>
          <geom name="slide_geom" type="sphere" size="0.05" mass="0.5"/>
          <site name="s_slide" pos="0 0 0"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="ten_lim" limited="true" range="0.1 0.35">
          <site site="mag_site"/>
          <site site="s_slide"/>
        </spatial>
      </tendon>
      <actuator>
        <motor name="m_jlim" joint="jlim" gear="4"/>
        <motor name="m_ten" tendon="ten_lim" gear="3"/>
      </actuator>
      <sensor>
        <magnetometer site="mag_site"/>
        <rangefinder camera="cam_persp" data="dist dir origin point normal depth"/>
        <rangefinder camera="cam_ortho" data="dist dir origin point normal depth"/>
        <jointlimitpos joint="jlim"/>
        <jointlimitvel joint="jlim"/>
        <jointlimitfrc joint="jlim"/>
        <tendonlimitpos tendon="ten_lim"/>
        <tendonlimitvel tendon="ten_lim"/>
        <tendonlimitfrc tendon="ten_lim"/>
        <jointactuatorfrc joint="jlim"/>
        <tendonactuatorfrc tendon="ten_lim"/>
        <frameyaxis objtype="site" objname="mag_site"/>
        <framezaxis objtype="site" objname="mag_site"/>
        <frameyaxis objtype="site" objname="mag_site" reftype="site" refname="ref_site"/>
        <framezaxis objtype="site" objname="mag_site" reftype="site" refname="ref_site"/>
        <framequat objtype="body" objname="arm" reftype="site" refname="ref_site"/>
        <framelinvel objtype="site" objname="s_arm" reftype="site" refname="ref_site"/>
        <frameangvel objtype="body" objname="arm" reftype="site" refname="ref_site"/>
        <contact geom1="floor" num="2"
                 data="found force torque dist pos normal tangent linvel angvel" reduce="none"/>
        <contact geom1="floor" num="2"
                 data="found force torque dist pos normal tangent linvel angvel" reduce="mindist"/>
        <contact body1="box_body" num="2"
                 data="found force torque dist pos normal tangent linvel angvel" reduce="maxforce"/>
        <contact subtree1="box_body" num="1"
                 data="found force torque dist pos normal tangent" reduce="netforce"/>
        <contact site="ref_site" num="2"
                 data="found force dist pos normal" reduce="mindist"/>
        <insidesite site="ref_site" objtype="geom" objname="box_geom" enclosed="true"/>
        <insidesite site="ref_site" objtype="site" objname="query_site" enclosed="true"/>
        <insidesite site="ref_site" objtype="body" objname="box_body" enclosed="true"/>
        <insidesite site="ref_site" objtype="xbody" objname="box_body" enclosed="true"/>
        <distance geom1="floor" site2="query_site" cutoff="2.0"/>
        <normal geom1="floor" site2="query_site" cutoff="2.0"/>
        <fromto geom1="floor" site2="query_site" cutoff="2.0"/>
        <distance site1="query_site" geom2="box_geom" cutoff="2.0"/>
        <jointpos joint="jlim" cutoff="0.15"/>
      </sensor>
    </mujoco>
    "#;

    let (c_model, r_model) = load_both_from_xml(xml);
    let mut c_data = c_model.make_data().expect("c sensor data");
    let mut r_data = make_data(&r_model);

    // Push joints and tendon beyond their limits to activate all limit sensors.
    c_data.qpos_mut()[7] = 0.45;
    r_data.qpos[7] = f64_to_real(0.45);
    c_data.qpos_mut()[8] = 0.25;
    r_data.qpos[8] = f64_to_real(0.25);
    c_data.qvel_mut()[0] = 0.2;
    r_data.qvel[0] = f64_to_real(0.2);
    c_data.qvel_mut()[6] = 0.5;
    r_data.qvel[6] = f64_to_real(0.5);
    c_data.ctrl_mut()[0] = 1.2;
    r_data.ctrl[0] = f64_to_real(1.2);
    c_data.ctrl_mut()[1] = -0.8;
    r_data.ctrl[1] = f64_to_real(-0.8);

    c_data.forward();
    forward(&r_model, &mut r_data);
    assert_slice_parity(
        "sensors_all",
        "sensordata",
        &r_data.sensordata,
        c_data.sensordata(),
    );
    assert!(
        r_data.sensordata.iter().any(|&v| v != 0.0),
        "sensors should produce nontrivial readings"
    );

    // 2. Tactile sensor parity: both vertex-only (`builtin="sphere"`) and full 3-frame tangents
    //    (`builtin="wedge"` rotated with sliding velocity).
    let tactile_xml = r#"
    <mujoco>
      <option>
        <flag multiccd="enable"/>
      </option>
      <asset>
        <mesh name="sphere_mesh" builtin="sphere" params="0" scale="0.2 0.2 0.2"/>
        <mesh name="wedge_mesh" builtin="wedge" params="3 3 45 45 0" scale="0.2 0.2 0.2"/>
      </asset>
      <worldbody>
        <body name="pad_a" pos="0 0 0.15">
          <freejoint/>
          <geom name="g_sphere" type="mesh" mesh="sphere_mesh"/>
        </body>
        <body name="floor_box" pos="0 0 0">
          <geom type="box" size="0.7 0.7 0.1"/>
        </body>
        <body name="pad_b" pos="2 0 0">
          <geom type="box" size="0.25 0.25 0.25"/>
          <geom name="g_wedge" type="mesh" mesh="wedge_mesh" euler="0 90 0"
                mass="0" contype="0" conaffinity="0"/>
        </body>
        <body name="slider" pos="2 0 0">
          <joint type="slide" axis="1 0 0"/>
          <geom type="box" size="0.3 0.3 0.3"/>
        </body>
      </worldbody>
      <sensor>
        <tactile geom="g_sphere" mesh="sphere_mesh" cutoff="0.05"/>
        <tactile geom="g_wedge" mesh="wedge_mesh"/>
      </sensor>
    </mujoco>
    "#;
    let (c_tmodel, r_tmodel) = load_both_from_xml(tactile_xml);
    let mut c_tdata = c_tmodel.make_data().expect("c tactile");
    let mut r_tdata = make_data(&r_tmodel);
    c_tdata.qvel_mut()[6] = 2.0;
    r_tdata.qvel[6] = f64_to_real(2.0);
    c_tdata.forward();
    forward(&r_tmodel, &mut r_tdata);
    assert_slice_parity(
        "tactile",
        "sensordata",
        &r_tdata.sensordata,
        c_tdata.sensordata(),
    );
    assert!(
        r_tdata.sensordata.iter().any(|&v| v > 0.0),
        "tactile taxels must report penetration / slip"
    );

    // 3. Delayed & interval sensors (`zoh`, `linear`, `cubic` interpolation) across 10 steps.
    let history_xml = r#"
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body name="b" pos="0 0 0">
          <joint name="s" type="slide" axis="1 0 0" stiffness="8" damping="0.3"/>
          <geom type="sphere" size="0.05" mass="1.0"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos name="zoh_delay" joint="s" delay="0.02" nsample="5" interp="zoh"/>
        <jointpos name="lin_delay" joint="s" delay="0.015" nsample="5" interp="linear"/>
        <jointpos name="cub_delay" joint="s" delay="0.015" nsample="6" interp="cubic"/>
        <jointpos name="interval_s" joint="s" interval="0.025 -0.01" nsample="6"/>
        <jointvel name="delay_interval" joint="s" delay="0.02" interval="0.02 0" nsample="6"/>
      </sensor>
    </mujoco>
    "#;
    let (c_hmodel, r_hmodel) = load_both_from_xml(history_xml);
    let mut c_hdata = c_hmodel.make_data().expect("c history");
    let mut r_hdata = make_data(&r_hmodel);
    c_hdata.qpos_mut()[0] = 0.5;
    r_hdata.qpos[0] = f64_to_real(0.5);
    c_hdata.qvel_mut()[0] = 1.3;
    r_hdata.qvel[0] = f64_to_real(1.3);

    for k in 0..10 {
        c_hdata.step();
        step(&r_hmodel, &mut r_hdata);
        let ctx = format!("sensor_history@step{k}");
        assert_slice_parity(
            &ctx,
            "sensordata",
            &r_hdata.sensordata,
            c_hdata.sensordata(),
        );
        assert_slice_parity(&ctx, "history", &r_hdata.history, c_hdata.history());
    }
}

#[test]
fn phase5_analytical_derivatives_and_effective_metric_parity() {
    // 1. `free_bias_vel`, `free_mhat`, `free_gyro_joints`, and `eff_*` discrete metric kernels.
    let metric_xml = r#"
    <mujoco>
      <option timestep="0.005" integrator="discrete" solver="CG"/>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 0.1"/>
        <body name="rigid_free" pos="0 0 0.8">
          <freejoint name="jfree_rigid"/>
          <geom type="box" size="0.15 0.08 0.05" mass="2.0"/>
          <body name="welded_child" pos="0.1 0.05 0">
            <geom type="sphere" size="0.04" mass="0.5"/>
          </body>
        </body>
        <body name="articulated" pos="0.6 0 0.11">
          <freejoint name="jfree_art"/>
          <geom type="box" size="0.1 0.1 0.12" mass="1.5"/>
          <site name="s0" pos="0.05 0 0.05"/>
          <body name="child" pos="0.15 0 0">
            <joint name="jh" type="hinge" axis="0 1 0" stiffness="50" damping="1.5"/>
            <geom type="sphere" size="0.04" mass="0.4"/>
            <site name="s1" pos="0.05 0 0"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="t_stiff" stiffness="100" damping="2.0">
          <site site="s0"/>
          <site site="s1"/>
        </spatial>
      </tendon>
      <actuator>
        <position name="pos_act" joint="jh" kp="80" kv="3.0"/>
      </actuator>
    </mujoco>
    "#;
    let (c_model, r_model) = load_both_from_xml(metric_xml);
    let mut c_data = c_model.make_data().expect("c metric data");
    let mut r_data = make_data(&r_model);

    let nv = usize::try_from(r_model.nv).unwrap();
    let ntree = usize::try_from(r_model.ntree).unwrap();
    for i in 0..nv {
        let v = 0.6 * ((i as f64) - 5.0);
        c_data.qvel_mut()[i] = v;
        r_data.qvel[i] = f64_to_real(v);
    }
    c_data.ctrl_mut()[0] = 0.3;
    r_data.ctrl[0] = f64_to_real(0.3);

    c_data.forward();
    forward(&r_model, &mut r_data);

    // `free_bias_vel`, `free_mhat`, `free_gyro_joints`.
    c_data.smooth_vel(false);
    smooth_vel(&r_model, &mut r_data, false);

    let mut c_b = [0.0_f64; 36];
    let mut r_b = [0.0 as Real; 36];
    c_data.free_bias_vel(0, &mut c_b);
    free_bias_vel(&r_model, &r_data, 0, &mut r_b);
    assert_slice_parity("free_deriv", "free_bias_vel", &r_b, &c_b);

    for flg_discrete in [false, true] {
        let mut c_a = [0.0_f64; 36];
        let mut r_a = [0.0 as Real; 36];
        let c_ok = c_data.free_mhat(0, 0.005, &mut c_a, flg_discrete);
        let r_ok = free_mhat(
            &r_model,
            &r_data,
            0,
            f64_to_real(0.005),
            &mut r_a,
            flg_discrete,
        );
        assert_eq!(r_ok, c_ok);
        assert!(r_ok);
        assert_slice_parity(&format!("free_mhat(disc={flg_discrete})"), "A", &r_a, &c_a);
    }

    let mut c_jnts = vec![0_i32; ntree];
    let mut r_jnts = vec![0_usize; ntree];
    let c_ngyro = c_data.free_gyro_joints(&mut c_jnts);
    let r_ngyro = free_gyro_joints(&r_model, &mut r_data, &mut r_jnts);
    assert_eq!(r_ngyro, c_ngyro);
    for k in 0..r_ngyro {
        assert_eq!(i32::try_from(r_jnts[k]).unwrap(), c_jnts[k]);
    }

    // Effective metric kernels (`eff_shift`, `eff_mul_add`, `eff_prec`, `eff_solve`, `eff_lower`).
    c_data.eff_shift();
    eff_shift(&r_model, &mut r_data);
    assert_slice_parity("metric", "efm_c", &r_data.efm_c, c_data.efm_c());

    let vec_f64: Vec<f64> = (0..nv).map(|i| 0.25 * ((i as f64) - 4.0)).collect();
    let vec_r: Vec<Real> = vec_f64.iter().copied().map(f64_to_real).collect();

    for flg_contact in [false, true] {
        let mut c_res = vec![0.0_f64; nv];
        let mut r_res = vec![0.0 as Real; nv];
        c_data.eff_mul_add(&mut c_res, &vec_f64, flg_contact);
        eff_mul_add(&r_model, &mut r_data, &mut r_res, &vec_r, flg_contact);
        assert_slice_parity(
            &format!("metric(con={flg_contact})"),
            "eff_mul_add",
            &r_res,
            &c_res,
        );
    }

    let mut c_prec = vec![0.0_f64; nv];
    let mut r_prec = vec![0.0 as Real; nv];
    c_data.eff_prec(&mut c_prec, &vec_f64);
    eff_prec(&r_model, &mut r_data, &mut r_prec, &vec_r);
    assert_slice_parity("metric", "eff_prec", &r_prec, &c_prec);

    let mut c_sol = vec![0.0_f64; nv];
    let mut r_sol = vec![0.0 as Real; nv];
    c_data.eff_solve(&mut c_sol, &vec_f64);
    eff_solve(&r_model, &mut r_data, &mut r_sol, &vec_r);
    assert_slice_parity("metric", "eff_solve", &r_sol, &c_sol);

    for flg_add_m in [false, true] {
        let (c_cap, c_nr1, c_nr, c_conk) = c_data.eff_lower_cap(-1, flg_add_m);
        let mut r_nr1 = 0_usize;
        let mut r_nr = 0_usize;
        let mut r_conk = false;
        let r_cap = eff_lower_cap(
            &r_model,
            &mut r_data,
            -1,
            flg_add_m,
            &mut r_nr1,
            &mut r_nr,
            &mut r_conk,
        );
        assert_eq!(
            (
                i32::try_from(r_cap).unwrap(),
                i32::try_from(r_nr1).unwrap(),
                i32::try_from(r_nr).unwrap(),
                i32::from(r_conk),
            ),
            (c_cap, c_nr1, c_nr, c_conk)
        );

        let mut c_rownnz = vec![0_i32; nv];
        let mut c_rowadr = vec![0_i32; nv];
        let mut c_colind = vec![0_i32; r_cap];
        let mut c_val = vec![0.0_f64; r_cap];

        let mut r_rownnz = vec![0_i32; nv];
        let mut r_rowadr = vec![0_i32; nv];
        let mut r_colind = vec![0_i32; r_cap];
        let mut r_val = vec![0.0 as Real; r_cap];

        let c_nnz = c_data.eff_lower(
            -1,
            flg_add_m,
            c_nr1,
            c_nr,
            c_conk,
            &mut c_rownnz,
            &mut c_rowadr,
            &mut c_colind,
            &mut c_val,
        );
        let r_nnz = eff_lower(
            &r_model,
            &mut r_data,
            -1,
            flg_add_m,
            r_nr1,
            r_nr,
            r_conk,
            &mut r_rownnz,
            &mut r_rowadr,
            &mut r_colind,
            &mut r_val,
        );
        assert_eq!(r_nnz, usize::try_from(c_nnz).unwrap());
        assert_eq!(r_rownnz, c_rownnz);
        assert_eq!(r_rowadr, c_rowadr);
        assert_eq!(&r_colind[..r_nnz], &c_colind[..r_nnz]);
        assert_slice_parity(
            &format!("eff_lower(addM={flg_add_m})"),
            "val",
            &r_val[..r_nnz],
            &c_val[..r_nnz],
        );
    }

    // 2. Flex matrix-free derivative operators (`flex_bend_mul`, `flex_stretch_mul`,
    //    `flex_interp_cache_krot`, `flex_interp_mul`).
    let flex_xml = r#"
    <mujoco>
      <option timestep="0.005" integrator="discrete" solver="CG"/>
      <worldbody>
        <flexcomp name="shell" type="grid" count="3 3 1" spacing="0.15 0.15 0.15"
                  pos="0 0 0.5" dim="2" radius="0.01" mass="0.6">
          <edge equality="false"/>
          <elasticity young="400" poisson="0.25" thickness="0.01" damping="0.3"/>
          <pin id="0 2"/>
        </flexcomp>
        <flexcomp name="interp_box" type="grid" count="2 2 2" spacing="0.15 0.15 0.15"
                  pos="1.0 0 0.5" dim="3" radius="0.01" mass="0.8" dof="trilinear">
          <elasticity young="600" poisson="0.2" damping="0.2"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    "#;
    let (c_fmodel, r_fmodel) = load_both_from_xml(flex_xml);
    let mut c_fdata = c_fmodel.make_data().expect("c flex data");
    let mut r_fdata = make_data(&r_fmodel);

    let fnv = usize::try_from(r_fmodel.nv).unwrap();
    for i in 0..fnv {
        let p = 0.02 * (((i % 7) as f64) - 3.0);
        c_fdata.qpos_mut()[i] += p;
        r_fdata.qpos[i] += f64_to_real(p);
    }
    c_fdata.forward();
    forward(&r_fmodel, &mut r_fdata);

    let fvec_f64: Vec<f64> = (0..fnv).map(|i| 0.15 * (((i % 5) as f64) - 2.0)).collect();
    let fvec_r: Vec<Real> = fvec_f64.iter().copied().map(f64_to_real).collect();

    let mut c_bend = vec![0.0_f64; fnv];
    let mut r_bend = vec![0.0 as Real; fnv];
    c_fdata.flex_bend_mul(&mut c_bend, &fvec_f64, 0.01, 0.005);
    flex_bend_mul(
        &r_fmodel,
        &mut r_fdata,
        &mut r_bend,
        &fvec_r,
        f64_to_real(0.01),
        f64_to_real(0.005),
    );
    assert_slice_parity("flex_deriv", "flex_bend_mul", &r_bend, &c_bend);

    let mut c_stretch = vec![0.0_f64; fnv];
    let mut r_stretch = vec![0.0 as Real; fnv];
    c_fdata.flex_stretch_mul(&mut c_stretch, &fvec_f64, 0.01, 0.005);
    flex_stretch_mul(
        &r_fmodel,
        &mut r_fdata,
        &mut r_stretch,
        &fvec_r,
        f64_to_real(0.01),
        f64_to_real(0.005),
    );
    assert_slice_parity("flex_deriv", "flex_stretch_mul", &r_stretch, &c_stretch);

    let nstiff = usize::try_from(r_fmodel.nflexstiffness).unwrap();
    let mut c_krot = vec![0.0_f64; nstiff];
    let mut r_krot = vec![0.0 as Real; nstiff];
    c_fdata.flex_interp_cache_krot(&mut c_krot);
    flex_interp_cache_krot(&r_fmodel, &mut r_fdata, &mut r_krot);
    assert_slice_parity("flex_deriv", "flex_interp_cache_krot", &r_krot, &c_krot);

    let mut c_interp = vec![0.0_f64; fnv];
    let mut r_interp = vec![0.0 as Real; fnv];
    c_fdata.flex_interp_mul(&mut c_interp, &fvec_f64, 0.01, 0.005, Some(&c_krot));
    flex_interp_mul(
        &r_fmodel,
        &mut r_fdata,
        &mut r_interp,
        &fvec_r,
        f64_to_real(0.01),
        f64_to_real(0.005),
        Some(&r_krot),
    );
    assert_slice_parity("flex_deriv", "flex_interp_mul_cached", &r_interp, &c_interp);

    let mut c_interp_uncached = vec![0.0_f64; fnv];
    let mut r_interp_uncached = vec![0.0 as Real; fnv];
    c_fdata.flex_interp_mul(&mut c_interp_uncached, &fvec_f64, 0.01, 0.005, None);
    flex_interp_mul(
        &r_fmodel,
        &mut r_fdata,
        &mut r_interp_uncached,
        &fvec_r,
        f64_to_real(0.01),
        f64_to_real(0.005),
        None,
    );
    assert_slice_parity(
        "flex_deriv",
        "flex_interp_mul_uncached",
        &r_interp_uncached,
        &c_interp_uncached,
    );

    // Confirm scalar spot-check parity helper is also exercised.
    assert_val_parity("flex_deriv", "interp_0", r_interp[0], c_interp[0]);
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Inverse dynamics pipeline (`mj_inverse`, `mj_inverseSkip`, `mj_invPosition`,
//! `mj_invVelocity`, `mj_invConstraint`), discrete-to-continuous acceleration mapping, and
//! forward-vs-inverse consistency diagnostics (`mj_compareFwdInv`)
//! (`src/engine/engine_inverse.h` and `src/engine/engine_inverse.c` port).

#![forbid(unsafe_code)]
#![allow(clippy::many_single_char_names, clippy::similar_names)]

use mujoco_types::{EnableFlags, Integrator, MjData, MjModel, MjSize, Real, Stage, TimerType};

use crate::collision::collision;
use crate::constraint::{
    constraint_update, make_constraint, project_constraint, reference_constraint,
    regularize_constraint,
};
use crate::core_util::{check_discrete, is_metric, model_enabled, mul_jac_vec};
use crate::derivative::{free_gyro_joints, free_mhat};
use crate::forward::{dof_damping_deriv, fwd_velocity, has_euler_damping, implicit_matrix};
use crate::math::{add, copy, mul_mat_vec, norm, sub, sub_from, zero};
use crate::metric::{eff_actuation, eff_build, eff_mul_add, eff_shift};
use crate::sensor::{energy_pos, energy_vel, sensor_acc, sensor_pos, sensor_vel};
use crate::smooth::{
    camlight, com_pos, factor_m, flex, kinematics, make_m, rne, solve_m, tendon, tendon_bias,
    transmission,
};
use crate::sparse::{mul_mat_vec_sparse, mul_sym_vec_sparse};
use crate::support::{mul_m, xfrc_accumulate};

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

/// Evaluate position-dependent inverse dynamics quantities (`mj_invPosition`).
///
/// Computes kinematics, center-of-mass/spatial inertias, cameras/lights, flexes, tendons, `CRB` +
/// tendon armature mass matrix and factorization, collision detection, constraint instantiation
/// (plus exact constraint projection when [`EnableFlags::DIAGEXACT`] is enabled), actuator
/// transmissions, and multiply-only effective-metric assembly.
pub fn inv_position(model: &MjModel, data: &mut MjData) {
    data.flg_energypos = false;
    data.flg_energyvel = false;

    kinematics(model, data);
    com_pos(model, data);
    camlight(model, data);
    flex(model, data);
    tendon(model, data);
    let tm_kin = &mut data.timer[TimerType::PosKinematics as usize];
    tm_kin.number = tm_kin.number.saturating_add(1);

    make_m(model, data);
    factor_m(model, data);

    collision(model, data);

    make_constraint(model, data);
    let tm_make = &mut data.timer[TimerType::PosMake as usize];
    tm_make.number = tm_make.number.saturating_add(1);

    if model_enabled(model, EnableFlags::DIAGEXACT) {
        project_constraint(model, data);
        let tm_proj = &mut data.timer[TimerType::PosProject as usize];
        tm_proj.number = tm_proj.number.saturating_add(1);
    }

    transmission(model, data);

    eff_build(model, data, is_metric(model), false);

    let tm_pos = &mut data.timer[TimerType::Position as usize];
    tm_pos.number = tm_pos.number.saturating_add(1);
}

/// Evaluate velocity-dependent inverse dynamics quantities (`mj_invVelocity`).
#[inline]
pub fn inv_velocity(model: &MjModel, data: &mut MjData) {
    fwd_velocity(model, data);
}

/// Map discrete-time generalized acceleration `data.qacc` in place to continuous-time acceleration
/// consistent with the active [`Integrator`] (`discreteAcc`).
fn discrete_acc(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let mut qfrc = vec![0.0 as Real; nv];

    match Integrator::try_from(model.opt.integrator) {
        Ok(Integrator::Discrete) => {
            assert!(
                !model_enabled(model, EnableFlags::IPC),
                "discrete inverse dynamics is not supported with flag ipc"
            );
            return;
        }

        Ok(Integrator::Rk4) => {
            panic!("discrete inverse dynamics is not supported by RK4 integrator");
        }

        Ok(Integrator::Euler) => {
            if !has_euler_damping(model, None, nv) {
                return;
            }
            mul_m(model, data, &mut qfrc, &data.qacc[..nv]);
            for (i, slot) in qfrc.iter_mut().enumerate().take(nv) {
                *slot += model.opt.timestep * dof_damping_deriv(model, data, i) * data.qacc[i];
            }
        }

        Ok(Integrator::Implicit) => {
            let n_d = mjsize_usize(model.nD);
            let mut q_lu = vec![0.0 as Real; n_d];
            implicit_matrix(model, data, &mut q_lu, true);
            mul_mat_vec_sparse(
                &mut qfrc,
                &q_lu,
                &data.qacc[..nv],
                nv,
                &model.D_rownnz,
                &model.D_rowadr,
                &model.D_colind,
                None,
            );
        }

        Ok(Integrator::ImplicitFast) => {
            let n_c = mjsize_usize(model.nC);
            let mut q_h = vec![0.0 as Real; n_c];
            implicit_matrix(model, data, &mut q_h, false);
            mul_sym_vec_sparse(
                &mut qfrc,
                &q_h,
                &data.qacc[..nv],
                nv,
                &model.M_rownnz,
                &model.M_rowadr,
                &model.M_colind,
            );

            let njnt = mjsize_usize(model.njnt);
            for j in 0..njnt {
                let mut a_mat = [0.0 as Real; 36];
                if !free_mhat(model, data, j, model.opt.timestep, &mut a_mat, false) {
                    continue;
                }
                let adr = idx(model.jnt_dofadr[j]);
                mul_mat_vec(
                    &mut qfrc[adr..adr + 6],
                    &a_mat,
                    &data.qacc[adr..adr + 6],
                    6,
                    6,
                );
            }
        }

        Err(err) => panic!("invalid integrator {}: {err}", model.opt.integrator),
    }

    let mut qacc_new = data.qacc[..nv].to_vec();
    solve_m(model, data, &mut qacc_new, &qfrc, 1);
    copy(&mut data.qacc[..nv], &qacc_new);

    eff_shift(model, data);
}

/// Evaluate analytical inverse constraint forces `data.efc_force` and `data.qfrc_constraint` from
/// `jar = J * qacc - efc_aref` (`mj_invConstraint`).
pub fn inv_constraint(model: &MjModel, data: &mut MjData) {
    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);
    if nefc == 0 {
        let nv = mjsize_usize(model.nv);
        zero(&mut data.qfrc_constraint[..nv]);
        let tm_con = &mut data.timer[TimerType::Constraint as usize];
        tm_con.number = tm_con.number.saturating_add(1);
        return;
    }

    let mut jar = vec![0.0 as Real; nefc];
    mul_jac_vec(model, data, &mut jar, &data.qacc);
    sub_from(&mut jar, &data.efc_aref[..nefc]);

    constraint_update(model, data, &jar, None);

    let tm_con = &mut data.timer[TimerType::Constraint as usize];
    tm_con.number = tm_con.number.saturating_add(1);
}

/// Run inverse dynamics into `data.qfrc_inverse` while skipping stages up to `skipstage` and
/// optionally skipping sensor evaluation (`mj_inverseSkip`).
///
/// # Panics
/// Panics if discrete-integrator option validation fails (`mj_checkDiscrete`), or if
/// [`EnableFlags::INVDISCRETE`] is active with `Integrator::Rk4` or `EnableFlags::IPC`.
pub fn inverse_skip(model: &MjModel, data: &mut MjData, skipstage: Stage, skipsensor: bool) {
    if let Err(err) = check_discrete(model) {
        panic!("{err}");
    }

    let nv = mjsize_usize(model.nv);
    let skip_i32 = skipstage as i32;

    if skip_i32 < (Stage::Pos as i32) {
        inv_position(model, data);
        if !skipsensor {
            sensor_pos(model, data);
        }
        if model_enabled(model, EnableFlags::ENERGY) && !data.flg_energypos {
            energy_pos(model, data);
        }
    }

    if skip_i32 < (Stage::Vel as i32) {
        inv_velocity(model, data);
        if !skipsensor {
            sensor_vel(model, data);
        }
        if model_enabled(model, EnableFlags::ENERGY) && !data.flg_energyvel {
            energy_vel(model, data);
        }
    }

    eff_actuation(model, data, model_enabled(model, EnableFlags::DIAGEXACT));
    if is_metric(model) {
        regularize_constraint(model, data, false, skip_i32 >= (Stage::Pos as i32));
        reference_constraint(model, data);
    }

    let saved_qacc = if model_enabled(model, EnableFlags::INVDISCRETE) {
        let saved = data.qacc[..nv].to_vec();
        discrete_acc(model, data);
        Some(saved)
    } else {
        None
    };

    inv_constraint(model, data);

    let mut qfrc_inv = core::mem::take(&mut data.qfrc_inverse);
    rne(model, data, false, &mut qfrc_inv[..nv]);
    tendon_bias(model, data, &mut qfrc_inv[..nv]);
    data.qfrc_inverse = qfrc_inv;

    if !skipsensor {
        data.flg_rnepost = false;
        sensor_acc(model, data);
    }

    let mut ma = vec![0.0 as Real; nv];
    mul_m(model, data, &mut ma, &data.qacc[..nv]);

    if data.efm_active != 0 {
        let qacc_cur = data.qacc[..nv].to_vec();
        eff_mul_add(model, data, &mut ma, &qacc_cur, true);

        let ntree = mjsize_usize(model.ntree);
        if ntree > 0 {
            let mut jnts = vec![0_usize; ntree];
            let njnt = free_gyro_joints(model, data, &mut jnts);
            for &j in &jnts[..njnt] {
                let mut a_mat = [0.0 as Real; 36];
                if !free_mhat(model, data, j, model.opt.timestep, &mut a_mat, true) {
                    continue;
                }
                let adr = idx(model.jnt_dofadr[j]);
                mul_mat_vec(
                    &mut ma[adr..adr + 6],
                    &a_mat,
                    &data.qacc[adr..adr + 6],
                    6,
                    6,
                );
            }
        }

        if data.efm_c.len() >= nv {
            sub_from(&mut ma, &data.efm_c[..nv]);
        }
        if data.efm_ca.len() >= nv {
            sub_from(&mut ma, &data.efm_ca[..nv]);
        }
    }

    for (i, &ma_i) in ma.iter().enumerate().take(nv) {
        data.qfrc_inverse[i] += ma_i - data.qfrc_passive[i] - data.qfrc_constraint[i];
    }

    if let Some(saved) = saved_qacc {
        copy(&mut data.qacc[..nv], &saved);
    }

    let tm_inv = &mut data.timer[TimerType::Inverse as usize];
    tm_inv.number = tm_inv.number.saturating_add(1);
}

/// Execute the full inverse dynamics pipeline (`mj_inverse`).
#[inline]
pub fn inverse(model: &MjModel, data: &mut MjData) {
    inverse_skip(model, data, Stage::None, false);
}

/// Compare forward and inverse dynamics solutions at the current acceleration state without
/// altering forward dynamics constraint outputs (`mj_compareFwdInv`).
///
/// Populates:
/// - `data.solver_fwdinv[0] = ||qfrc_constraint(forward) - qfrc_constraint(inverse)||_2`
/// - `data.solver_fwdinv[1] = ||qfrc_applied + J^T * xfrc_applied + qfrc_actuator - qfrc_inverse||_2`
pub fn compare_fwd_inv(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);

    data.solver_fwdinv = [0.0, 0.0];
    if nefc == 0 {
        return;
    }

    let mut qforce = vec![0.0 as Real; nv];
    let mut dif = vec![0.0 as Real; nv];

    add(
        &mut qforce,
        &data.qfrc_applied[..nv],
        &data.qfrc_actuator[..nv],
    );
    xfrc_accumulate(model, data, &mut qforce);

    let save_qfrc_constraint = data.qfrc_constraint[..nv].to_vec();
    let save_efc_force = data.efc_force[..nefc].to_vec();

    inverse_skip(model, data, Stage::Vel, true);

    sub(&mut dif, &save_qfrc_constraint, &data.qfrc_constraint[..nv]);
    data.solver_fwdinv[0] = norm(&dif);
    sub(&mut dif, &qforce, &data.qfrc_inverse[..nv]);
    data.solver_fwdinv[1] = norm(&dif);

    copy(&mut data.qfrc_constraint[..nv], &save_qfrc_constraint);
    copy(&mut data.efc_force[..nefc], &save_efc_force);
}

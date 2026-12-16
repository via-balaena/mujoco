// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Actuator operating length-range estimation via damped bidirectional closed-loop simulation
//! (`mj_setLengthRange`, `src/engine/engine_lengthrange.h` and `src/engine/engine_lengthrange.c`
//! port, including the `D-LENGTHRANGE-RESET` finite-option and monotonic-time safety fix).

#![forbid(unsafe_code)]
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use core::fmt;

use mujoco_types::{
    BiasType, GainType, LrMode, MJ_MINVAL, MjData, MjLROpt, MjModel, MjSize, Real, TrnType,
    f64_to_real,
};

use crate::math::{mju_max, norm, scl, scl_in_place};
use crate::smooth::solve_m;
use crate::sparse::sparse2dense;
use crate::step::{step1, step2};
use crate::support::reset_data;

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

/// Errors returned by [`set_length_range`] when actuator bounds, simulation options, stability, or
/// terminal convergence checks fail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LengthRangeError {
    /// `index` exceeded `model.nactuator`.
    ActuatorOutOfBounds {
        /// Requested actuator index.
        index: usize,
        /// Total number of actuators in the model.
        nactuator: usize,
    },
    /// A required simulation or [`MjLROpt`] parameter was non-finite or outside its valid domain
    /// (`D-LENGTHRANGE-RESET`).
    InvalidOption {
        /// Name of the invalid option field.
        field: &'static str,
    },
    /// Simulation auto-reset or failed to advance `data.time` during length-range rollout
    /// (`D-LENGTHRANGE-RESET`).
    UnstableSimulation {
        /// Actuator index being evaluated.
        actuator: usize,
    },
    /// Estimated upper length bound was not strictly greater than the lower bound.
    InvalidRange {
        /// Actuator index being evaluated.
        actuator: usize,
        /// Formatted `(min, max)` length range.
        range: String,
    },
    /// Length fluctuations over the terminal `opt.interval` window exceeded `opt.tolrange * dif`.
    DidNotConverge {
        /// Actuator index being evaluated.
        actuator: usize,
        /// Direction side (`0` for negative/minimum, `1` for positive/maximum).
        side: usize,
        /// Formatted `(lmin, lmax)` window fluctuation interval.
        eval: String,
        /// Formatted `(min, max)` overall estimated range.
        range: String,
    },
}

impl fmt::Display for LengthRangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ActuatorOutOfBounds { index, nactuator } => {
                write!(
                    f,
                    "invalid actuator index {index} (nactuator = {nactuator})"
                )
            }
            Self::InvalidOption { field } => {
                write!(
                    f,
                    "invalid non-finite or out-of-range lengthrange option `{field}`"
                )
            }
            Self::UnstableSimulation { actuator } => {
                write!(f, "Unstable lengthrange simulation in actuator {actuator}")
            }
            Self::InvalidRange { actuator, range } => {
                write!(f, "Invalid lengthrange {range} in actuator {actuator}")
            }
            Self::DidNotConverge {
                actuator,
                eval,
                range,
                ..
            } => {
                write!(
                    f,
                    "Lengthrange computation did not converge in actuator {actuator}:\n  eval {eval}\n  range {range}"
                )
            }
        }
    }
}

impl std::error::Error for LengthRangeError {}

/// Validate finite positive simulation and [`MjLROpt`] parameters on entry (`D-LENGTHRANGE-RESET`).
fn validate_options(model: &MjModel, opt: &MjLROpt) -> Result<(), LengthRangeError> {
    if !model.opt.timestep.is_finite() || model.opt.timestep <= 0.0 {
        return Err(LengthRangeError::InvalidOption {
            field: "model.opt.timestep",
        });
    }
    if !opt.inttotal.is_finite() || opt.inttotal <= 0.0 {
        return Err(LengthRangeError::InvalidOption {
            field: "opt.inttotal",
        });
    }
    if !opt.interval.is_finite() || opt.interval < 0.0 {
        return Err(LengthRangeError::InvalidOption {
            field: "opt.interval",
        });
    }
    if !opt.tolrange.is_finite() {
        return Err(LengthRangeError::InvalidOption {
            field: "opt.tolrange",
        });
    }
    if !opt.accel.is_finite() || opt.accel <= 0.0 {
        return Err(LengthRangeError::InvalidOption { field: "opt.accel" });
    }
    if !opt.maxforce.is_finite() || opt.maxforce < 0.0 {
        return Err(LengthRangeError::InvalidOption {
            field: "opt.maxforce",
        });
    }
    if !opt.timeconst.is_finite() || opt.timeconst <= 0.0 {
        return Err(LengthRangeError::InvalidOption {
            field: "opt.timeconst",
        });
    }
    Ok(())
}

/// Advance one damped closed-loop length-range evaluation step along `side` (`0` = negative,
/// `1` = positive) and return the updated `actuator_length` (`evalAct`).
fn eval_act(
    model: &MjModel,
    data: &mut MjData,
    index: usize,
    side: usize,
    opt: &MjLROpt,
) -> Result<Real, LengthRangeError> {
    let nv = mjsize_usize(model.nv);
    let out = idx(model.actuator_outadr[index]);
    let prev_time_entry = data.time;

    // Exponentially damp generalized velocities before evaluating inertia and moments.
    let decay = (-model.opt.timestep / mju_max(f64_to_real(0.01), opt.timeconst)).exp();
    scl_in_place(&mut data.qvel[..nv], decay);

    // Phase 1: compute inertia matrix and actuator moment arm row.
    step1(model, data);

    let mut moment = vec![0.0 as Real; nv];
    if nv > 0 {
        sparse2dense(
            &mut moment,
            &data.actuator_moment,
            1,
            nv,
            &data.moment_rownnz[out..=out],
            &data.moment_rowadr[out..=out],
            &data.moment_colind,
        );
    }

    // Apply generalized force producing target acceleration along the actuator moment arm.
    let mut qfrc_tmp = vec![0.0 as Real; nv];
    solve_m(model, data, &mut qfrc_tmp, &moment, 1);
    let mut nrm = norm(&qfrc_tmp);
    let sign: Real = if side == 0 { -1.0 } else { 1.0 };
    scl(
        &mut data.qfrc_applied[..nv],
        &moment,
        sign * opt.accel / mju_max(MJ_MINVAL, nrm),
    );

    // Clamp applied generalized force norm to `opt.maxforce` when positive.
    nrm = norm(&data.qfrc_applied[..nv]);
    if opt.maxforce > 0.0 && nrm > opt.maxforce {
        let cap_scale = opt.maxforce / mju_max(MJ_MINVAL, nrm);
        scl_in_place(&mut data.qfrc_applied[..nv], cap_scale);
    }

    // Phase 2: apply forces and integrate; reject resets or stalled time (`D-LENGTHRANGE-RESET`).
    let prev_time = data.time;
    step2(model, data);
    if data.time == 0.0
        || !data.time.is_finite()
        || data.time <= prev_time
        || data.time <= prev_time_entry
    {
        return Err(LengthRangeError::UnstableSimulation { actuator: index });
    }

    Ok(data.actuator_length[out])
}

/// Estimate and store `model.actuator_lengthrange` for actuator `index` according to `opt`
/// (`mj_setLengthRange`).
///
/// Validates finite positive options on entry and verifies strict monotonic time advancement
/// across every `step2` integration step (`D-LENGTHRANGE-RESET`) so `check_acc` auto-resets cannot
/// cause an infinite simulation loop.
///
/// # Errors
/// Returns [`LengthRangeError`] if `index >= model.nactuator`, any required option is non-finite or
/// out of domain, the rollout resets or stalls, the resulting range is non-positive, or terminal
/// fluctuations exceed `opt.tolrange`.
pub fn set_length_range(
    model: &mut MjModel,
    data: &mut MjData,
    index: usize,
    opt: &MjLROpt,
) -> Result<(), LengthRangeError> {
    let nactuator = mjsize_usize(model.nactuator);
    if index >= nactuator {
        return Err(LengthRangeError::ActuatorOutOfBounds { index, nactuator });
    }

    validate_options(model, opt)?;

    // First output row (remaining rows of multi-output actuators keep compiled values).
    let out = idx(model.actuator_outadr[index]);

    // Filter actuator according to `opt.mode` and gain/bias types.
    let ismuscle = model.actuator_gaintype[index] == (GainType::Muscle as i32)
        || model.actuator_biastype[index] == (BiasType::Muscle as i32);
    let isuser = model.actuator_gaintype[index] == (GainType::User as i32)
        || model.actuator_biastype[index] == (BiasType::User as i32);
    if opt.mode == (LrMode::None as i32)
        || (opt.mode == (LrMode::Muscle as i32) && !ismuscle)
        || (opt.mode == (LrMode::MuscleUser as i32) && !ismuscle && !isuser)
    {
        return Ok(());
    }

    // Preserve existing valid length range if requested.
    if opt.useexisting != 0
        && model.actuator_lengthrange[2 * out] < model.actuator_lengthrange[2 * out + 1]
    {
        return Ok(());
    }

    // Copy joint or tendon range limits directly if requested and available.
    if opt.uselimit != 0
        && let Ok(trnid) = usize::try_from(model.actuator_trnid[2 * index])
    {
        let trntype = model.actuator_trntype[index];
        if (trntype == (TrnType::Joint as i32) || trntype == (TrnType::JointInParent as i32))
            && trnid < mjsize_usize(model.njnt)
            && model.jnt_limited[trnid]
        {
            model.actuator_lengthrange[2 * out] = model.jnt_range[2 * trnid];
            model.actuator_lengthrange[2 * out + 1] = model.jnt_range[2 * trnid + 1];
            return Ok(());
        }
        if trntype == (TrnType::Tendon as i32)
            && trnid < mjsize_usize(model.ntendon)
            && model.tendon_limited[trnid]
        {
            model.actuator_lengthrange[2 * out] = model.tendon_range[2 * trnid];
            model.actuator_lengthrange[2 * out + 1] = model.tendon_range[2 * trnid + 1];
            return Ok(());
        }
    }

    // Run damped closed-loop rollout in both directions from `qpos0`.
    let mut lmin = [0.0 as Real; 2];
    let mut lmax = [0.0 as Real; 2];
    for side in 0..2 {
        reset_data(model, data);

        let mut updated = false;
        while data.time < opt.inttotal {
            let len = eval_act(model, data, index, side, opt)?;

            if data.time > opt.inttotal - opt.interval {
                if len < lmin[side] || !updated {
                    lmin[side] = len;
                }
                if len > lmax[side] || !updated {
                    lmax[side] = len;
                }
                updated = true;
            }
        }

        model.actuator_lengthrange[2 * out + side] = if side == 0 { lmin[0] } else { lmax[1] };
    }

    let lo = model.actuator_lengthrange[2 * out];
    let hi = model.actuator_lengthrange[2 * out + 1];
    let dif = hi - lo;
    if dif <= 0.0 || !dif.is_finite() {
        return Err(LengthRangeError::InvalidRange {
            actuator: index,
            range: format!("({lo}, {hi})"),
        });
    }

    for side in 0..2 {
        if lmax[side] - lmin[side] > opt.tolrange * dif {
            return Err(LengthRangeError::DidNotConverge {
                actuator: index,
                side,
                eval: format!("({}, {})", lmin[side], lmax[side]),
                range: format!("({lo}, {hi})"),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use mujoco_types::{
        GainType, JointType, LrMode, MjData, MjLROpt, MjModel, MjModelSizes, Real, TrnType,
        f64_to_real,
    };

    use super::*;

    fn make_single_joint_actuator_model() -> MjModel {
        let sizes = MjModelSizes {
            nq: 1,
            nv: 1,
            nu: 1,
            nbody: 2,
            njnt: 1,
            ntree: 1,
            nM: 1,
            nC: 1,
            nD: 1,
            nB: 1,
            nactuator: 1,
            nout: 1,
            nJmom: 1,
            narena: 4096,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("1-dof actuator model");
        model.body_mocapid.fill(-1);
        model.body_plugin.fill(-1);
        model.body_bvhadr.fill(-1);
        model.body_geomadr.fill(-1);
        model.jnt_actuatorid.fill(-1);
        model.jnt_plasticadr.fill(-1);
        model.body_parentid.copy_from_slice(&[0, 0]);
        model.body_rootid.copy_from_slice(&[0, 1]);
        model.body_weldid.copy_from_slice(&[0, 1]);
        model.body_treeid.copy_from_slice(&[-1, 0]);
        model.body_jntadr.copy_from_slice(&[-1, 0]);
        model.body_jntnum.copy_from_slice(&[0, 1]);
        model.body_dofadr.copy_from_slice(&[-1, 0]);
        model.body_dofnum.copy_from_slice(&[0, 1]);
        model
            .body_quat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        model
            .body_iquat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        model.body_mass.copy_from_slice(&[0.0, 1.0]);
        model.body_subtreemass.copy_from_slice(&[1.0, 1.0]);
        model
            .body_inertia
            .copy_from_slice(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);

        model.tree_bodyadr[0] = 1;
        model.tree_bodynum[0] = 1;
        model.tree_dofadr[0] = 0;
        model.tree_dofnum[0] = 1;

        model.jnt_type[0] = JointType::Slide as i32;
        model.jnt_bodyid[0] = 1;
        model.jnt_axis[0..3].copy_from_slice(&[1.0, 0.0, 0.0]);
        model.jnt_stiffness[0] = 10.0;

        model.dof_bodyid[0] = 1;
        model.dof_jntid[0] = 0;
        model.dof_parentid[0] = -1;
        model.dof_treeid[0] = 0;
        model.dof_damping[0] = 4.0;
        model.dof_M0[0] = 1.0;

        model.M_rownnz[0] = 1;
        model.M_rowadr[0] = 0;
        model.M_colind[0] = 0;
        model.D_rownnz[0] = 1;
        model.D_rowadr[0] = 0;
        model.D_colind[0] = 0;
        model.D_diag[0] = 0;
        model.mapM2M[0] = 0;
        model.mapM2D[0] = 0;
        model.mapD2M[0] = 0;

        model.actuator_trntype[0] = TrnType::Joint as i32;
        model.actuator_gaintype[0] = GainType::Fixed as i32;
        model.actuator_trnid[0] = 0;
        model.actuator_ctrlnum[0] = 1;
        model.actuator_ctrladr[0] = 0;
        model.actuator_outnum[0] = 1;
        model.actuator_outadr[0] = 0;
        model.actuator_actadr[0] = -1;
        model.actuator_plugin[0] = -1;
        model.actuator_historyadr[0] = -1;
        model.actuator_gear[0] = 1.0;

        model
    }

    #[test]
    fn validates_bounds_options_modes_and_limits() {
        let mut model = make_single_joint_actuator_model();
        let mut data = MjData::new(&model);
        let mut opt = MjLROpt::default();

        // Out-of-bounds actuator index.
        assert_eq!(
            set_length_range(&mut model, &mut data, 1, &opt),
            Err(LengthRangeError::ActuatorOutOfBounds {
                index: 1,
                nactuator: 1
            })
        );

        // Non-positive or NaN options fail on entry (`D-LENGTHRANGE-RESET`).
        let mut bad_opt = opt;
        bad_opt.inttotal = 0.0;
        assert_eq!(
            set_length_range(&mut model, &mut data, 0, &bad_opt),
            Err(LengthRangeError::InvalidOption {
                field: "opt.inttotal"
            })
        );

        bad_opt = opt;
        bad_opt.tolrange = Real::NAN;
        assert_eq!(
            set_length_range(&mut model, &mut data, 0, &bad_opt),
            Err(LengthRangeError::InvalidOption {
                field: "opt.tolrange"
            })
        );

        model.opt.timestep = 0.0;
        assert_eq!(
            set_length_range(&mut model, &mut data, 0, &opt),
            Err(LengthRangeError::InvalidOption {
                field: "model.opt.timestep"
            })
        );
        model.opt.timestep = f64_to_real(0.002);

        // Default mode is `Muscle`; non-muscle actuator is skipped cleanly.
        assert_eq!(set_length_range(&mut model, &mut data, 0, &opt), Ok(()));
        assert_eq!(model.actuator_lengthrange, vec![0.0, 0.0]);

        // `uselimit` copies joint range directly when `LrMode::All` is active.
        opt.mode = LrMode::All as i32;
        opt.uselimit = 1;
        model.jnt_limited[0] = true;
        model
            .jnt_range
            .copy_from_slice(&[f64_to_real(-0.75), f64_to_real(1.25)]);
        assert_eq!(set_length_range(&mut model, &mut data, 0, &opt), Ok(()));
        assert_eq!(
            model.actuator_lengthrange,
            vec![f64_to_real(-0.75), f64_to_real(1.25)]
        );

        // `useexisting` preserves existing valid lengthrange without overwriting.
        opt.uselimit = 0;
        opt.useexisting = 1;
        model.jnt_range.copy_from_slice(&[-2.0, 2.0]);
        assert_eq!(set_length_range(&mut model, &mut data, 0, &opt), Ok(()));
        assert_eq!(
            model.actuator_lengthrange,
            vec![f64_to_real(-0.75), f64_to_real(1.25)]
        );
    }

    #[test]
    fn converges_on_spring_damped_slide_joint_and_catches_autoreset() {
        let mut model = make_single_joint_actuator_model();
        let mut data = MjData::new(&model);
        let opt = MjLROpt {
            mode: LrMode::All as i32,
            useexisting: 0,
            uselimit: 0,
            accel: 5.0,
            maxforce: 0.0,
            timeconst: f64_to_real(0.2),
            timestep: f64_to_real(0.01),
            inttotal: 3.0,
            interval: f64_to_real(0.5),
            tolrange: f64_to_real(0.05),
        };
        model.opt.timestep = f64_to_real(0.01);

        assert_eq!(set_length_range(&mut model, &mut data, 0, &opt), Ok(()));
        assert!(model.actuator_lengthrange[0] < f64_to_real(-0.4));
        assert!(model.actuator_lengthrange[1] > f64_to_real(0.4));

        // Corrupting `qpos0` triggers `check_pos` auto-reset inside `step1`/`step2`;
        // `D-LENGTHRANGE-RESET` must terminate immediately with `UnstableSimulation`!
        model.qpos0[0] = Real::NAN;
        assert_eq!(
            set_length_range(&mut model, &mut data, 0, &opt),
            Err(LengthRangeError::UnstableSimulation { actuator: 0 })
        );
    }
}

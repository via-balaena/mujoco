// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust MuJoCo 4.1+ runtime simulation engine (`src/engine/` port).

pub mod collision;
pub mod constraint;
pub mod contact_param;
pub mod core_util;
pub mod derivative;
pub mod derivative_fd;
pub mod flex_util;
pub mod forward;
pub mod inverse;
pub mod ipc;
pub mod island;
pub mod lengthrange;
pub mod math;
pub mod metric;
pub mod passive;
pub mod ray;
pub(crate) mod scratch;
pub mod sensor;
pub mod setconst;
pub mod sleep;
pub mod smooth;
pub mod solve;
pub mod solver;
pub mod sort;
pub mod sparse;
pub mod spatial;
pub mod step;
pub mod support;
pub mod wrap;

pub use mujoco_types as types;

/// Return the target MuJoCo header version implemented by `mujoco-engine` (`4001001` for `4.1.1`).
pub const fn engine_version() -> i32 {
    mujoco_types::MJ_VERSION_HEADER
}

/// Return the semantic version string implemented by `mujoco-engine`.
pub const fn engine_version_string() -> &'static str {
    mujoco_types::MJ_VERSION_STRING
}

#[cfg(test)]
mod tests {
    use mujoco_types::{MJ_MINVAL, MjModel, MjModelSizes, Real};

    use super::*;

    #[test]
    fn engine_reports_4_1_1_version() {
        assert_eq!(engine_version(), 4_001_001);
        assert_eq!(engine_version_string(), "4.1.1");
    }

    #[test]
    fn engine_kernels_work_in_both_f64_and_single_precision() {
        // Quaternion -> rotation matrix -> quaternion round-trip.
        let axis = [0.0 as Real, 0.0, 1.0];
        let q = spatial::axis_angle_2_quat(&axis, 0.7);
        let rot = spatial::quat_2_mat(&q);
        let q_back = spatial::mat_2_quat(&rot);
        for k in 0..4 {
            assert!((q[k] - q_back[k]).abs() < 1e-5);
        }

        // Dense Cholesky & LU solve in active `Real` precision (`f64` or `f32`).
        let spd: [Real; 9] = [4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.5];
        let rhs: [Real; 3] = [1.0, -2.0, 0.5];
        let mut chol = spd;
        assert_eq!(solve::chol_factor(&mut chol, 3, MJ_MINVAL), 3);
        let mut x_chol: [Real; 3] = [0.0; 3];
        solve::chol_solve(&mut x_chol, &chol, &rhs, 3);

        let mut lu = spd;
        let mut piv = [0_usize; 3];
        assert!(solve::factor_lu(&mut lu, 3, &mut piv));
        let mut x_lu: [Real; 3] = [0.0; 3];
        solve::solve_lu(&mut x_lu, &lu, &rhs, &piv, 3);
        for k in 0..3 {
            assert!((x_chol[k] - x_lu[k]).abs() < 1e-5);
        }

        // Circular history buffer init/insert/read (ZOH, linear, cubic).
        let mut hist: [Real; 14] = [0.0; 14]; // 2 + n + n*dim for n=4, dim=2
        let times: [Real; 4] = [0.0, 1.0, 2.0, 3.0];
        let vals: [Real; 8] = [0.0, 0.0, 1.0, 2.0, 2.0, 4.0, 3.0, 6.0];
        support::history_init(&mut hist, 4, 2, Some(&times), Some(&vals), 0.0)
            .expect("monotonic history_init");
        let mut interp_out: [Real; 2] = [0.0; 2];
        let lin = support::history_read(&hist, 4, 2, &mut interp_out, 1.5, 1);
        assert!((lin[0] - 1.5).abs() < 1e-5 && (lin[1] - 3.0).abs() < 1e-5);
        let slot = support::history_insert(&mut hist, 4, 2, 4.0);
        slot.copy_from_slice(&[4.0, 8.0]);
        let cub = support::history_read(&hist, 4, 2, &mut interp_out, 2.5, 2);
        assert!((cub[0] - 2.5).abs() < 1e-4 && (cub[1] - 5.0).abs() < 1e-4);

        // Minimal pure-Rust `.mjb` round-trip in active `Real` precision (`f64` or `f32`).
        let sizes = MjModelSizes {
            nbody: 1,
            narena: 1024,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("1-body world model");
        model.body_mocapid[0] = -1;
        model.body_treeid[0] = -1;
        let bytes = support::save_model_mjb(&model);
        assert_eq!(bytes.len(), support::size_model_mjb(&model));
        let reloaded = support::load_model_mjb(&bytes).expect("reload mjb in active precision");
        assert_eq!(reloaded.nbuffer, model.nbuffer);
        let data = support::make_data(&reloaded);
        assert_eq!(data.narena, 1024);
    }
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust MuJoCo 4.1+ batched multi-environment simulator and rollout recorder
//! (`src/batch/batch.cc` port).
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`) with zero external dependencies beyond
//! `mujoco-types` and `mujoco-engine`.

#![forbid(unsafe_code)]

mod batch;
mod fields;

pub use batch::{BatchConfig, BatchError, BatchRecord, MjBatch};
pub use fields::{FieldData, FieldKind};

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use mujoco_types::{
        EnableFlags, GeomType, JointType, MjModel, MjModelSizes, ModelCallbacks, Real, Stage,
        StateSpec, f64_to_real, real_to_f64,
    };

    use super::*;

    /// Build a minimal 1-DOF vertical slide mass model (1 body + 1 slide joint) without needing
    /// `mujoco-compile` (avoids dev-dependency cycle).
    fn make_free_slider_model() -> MjModel {
        let sizes = MjModelSizes {
            nbody: 2,
            njnt: 1,
            nq: 1,
            nv: 1,
            ntree: 1,
            nM: 1,
            nD: 1,
            nB: 1,
            nC: 1,
            nkey: 1,
            ..Default::default()
        };
        let mut m = MjModel::make_from_sizes(&sizes).expect("valid minimal model");

        m.body_parentid = vec![0, 0];
        m.body_rootid = vec![0, 1];
        m.body_weldid = vec![0, 1];
        m.body_mocapid = vec![-1, -1];
        m.body_jntnum = vec![0, 1];
        m.body_jntadr = vec![-1, 0];
        m.body_dofnum = vec![0, 1];
        m.body_dofadr = vec![-1, 0];
        m.body_treeid = vec![-1, 0];
        m.body_geomnum = vec![0, 0];
        m.body_geomadr = vec![-1, -1];
        m.body_bvhadr = vec![-1, -1];
        m.body_bvhnum = vec![0, 0];
        m.body_simple = vec![0, 2];
        m.body_pos = vec![
            0.0 as Real,
            0.0 as Real,
            0.0 as Real,
            0.0 as Real,
            0.0 as Real,
            1.0 as Real,
        ];
        m.body_quat = vec![
            1.0 as Real,
            0.0 as Real,
            0.0 as Real,
            0.0 as Real,
            1.0 as Real,
            0.0 as Real,
            0.0 as Real,
            0.0 as Real,
        ];
        m.body_iquat = m.body_quat.clone();
        m.body_mass = vec![0.0 as Real, 2.0 as Real];
        m.body_inertia = vec![
            0.0 as Real,
            0.0 as Real,
            0.0 as Real,
            0.1 as Real,
            0.1 as Real,
            0.1 as Real,
        ];

        m.jnt_type = vec![JointType::Slide as i32];
        m.jnt_qposadr = vec![0];
        m.jnt_dofadr = vec![0];
        m.jnt_bodyid = vec![1];
        m.jnt_axis = vec![0.0 as Real, 0.0 as Real, 1.0 as Real];

        m.dof_bodyid = vec![1];
        m.dof_jntid = vec![0];
        m.dof_parentid = vec![-1];
        m.dof_treeid = vec![0];
        m.dof_Madr = vec![0];
        m.dof_simplenum = vec![1];
        m.M_rownnz = vec![1];
        m.M_rowadr = vec![0];
        m.M_colind = vec![0];
        m.D_rownnz = vec![1];
        m.D_rowadr = vec![0];
        m.D_colind = vec![0];
        m.B_rownnz = vec![0, 1];
        m.B_rowadr = vec![0, 0];
        m.B_colind = vec![0];
        m.mapM2M = vec![0];
        m.mapM2D = vec![0];
        m.mapD2M = vec![0];

        m.key_time = vec![0.0 as Real];
        m.key_qpos = vec![f64_to_real(0.5)];
        m.key_qvel = vec![f64_to_real(-1.0)];

        let mut d = mujoco_engine::support::make_data(&m);
        mujoco_engine::setconst::set_const(&mut m, &mut d);
        m
    }

    #[test]
    fn default_batch_config_and_multi_thread_step_work() {
        let cfg = BatchConfig::default();
        assert_eq!(cfg.nthread, 0);
        assert!(!cfg.persistent);

        let m = make_free_slider_model();
        let mut b = MjBatch::new(
            &m,
            8,
            BatchConfig {
                nthread: 3,
                persistent: false,
            },
        )
        .expect("make batch");
        assert_eq!(b.nsim(), 8);
        assert_eq!(b.nthread(), 3);
        assert!(!b.persistent());

        let (qpos_off, qpos_sz) = b
            .state_component_range(StateSpec::QPOS)
            .expect("qpos range");
        assert_eq!(qpos_sz, 1);
        for i in 0..8 {
            b.sim_state_mut(i).unwrap()[qpos_off] = f64_to_real(i as f64 * 0.25);
        }

        let (xpos_len, _) = b.register_output("xpos").expect("register xpos");
        assert_eq!(xpos_len, 6);
        assert!(b.register_output("qpos").is_err(), "state field rejected");

        let failed = b.step(None, 5, Stage::Pos).expect("step");
        assert_eq!(failed, 0);

        let xpos = b.output("xpos").unwrap().as_real().unwrap();
        let dt = real_to_f64(m.opt.timestep);
        let g = real_to_f64(m.opt.gravity[2]);
        for i in 0..8 {
            // Semi-implicit Euler 5 steps from qpos0 = i*0.25, qvel0 = 0:
            let mut z = i as f64 * 0.25;
            let mut v = 0.0;
            for _ in 0..5 {
                v += g * dt;
                z += v * dt;
            }
            let tol = if cfg!(feature = "single-precision") {
                1e-5
            } else {
                1e-12
            };
            let got_q = real_to_f64(b.sim_state(i).unwrap()[qpos_off]);
            assert!((got_q - z).abs() < tol, "sim {i}: got {got_q} vs {z}");
            let got_xpos_z = real_to_f64(xpos[i * 6 + 5]);
            assert!((got_xpos_z - (1.0 + z)).abs() < tol);
        }
    }

    #[test]
    fn expand_set_const_rollout_and_per_env_callbacks_work() {
        let m = make_free_slider_model();
        let mut b = MjBatch::new(
            &m,
            4,
            BatchConfig {
                nthread: 2,
                persistent: true,
            },
        )
        .expect("persistent batch");

        b.expand("opt.gravity").expect("expand opt.gravity");
        {
            let grav = b
                .expanded_mut("opt.gravity")
                .unwrap()
                .as_real_mut()
                .unwrap();
            for i in 0..4 {
                grav[i * 3 + 2] = f64_to_real(-((i + 1) as f64));
            }
        }
        assert_eq!(b.set_const(None).expect("set_const"), 0);

        let mut xpos_rec = FieldData::zeros(FieldKind::Real, 4 * 3 * 6);
        let mut state_rec = vec![0.0 as Real; 4 * 3 * 2];
        let mut recs = [
            BatchRecord::Field {
                name: "xpos",
                buf: &mut xpos_rec,
            },
            BatchRecord::State {
                spec: StateSpec::QPOS | StateSpec::QVEL,
                buf: &mut state_rec,
            },
        ];
        assert_eq!(b.rollout(None, 3, None, &mut recs).expect("rollout"), 0);
        // Stronger gravity yields more negative qvel.
        for i in 0..3 {
            let v_i = real_to_f64(state_rec[(i * 3 + 2) * 2 + 1]);
            let v_next = real_to_f64(state_rec[((i + 1) * 3 + 2) * 2 + 1]);
            assert!(v_next < v_i, "v[{i}]={v_i}, v[{}]={v_next}", i + 1);
        }

        // Per-environment ModelCallbacks (`PerEnvStack` pattern).
        let hits = Arc::new(AtomicUsize::new(0));
        let cbs: Vec<ModelCallbacks> = (0..4)
            .map(|env| {
                let h = Arc::clone(&hits);
                let force = f64_to_real((f64::from(env) + 1.0) * 10.0);
                ModelCallbacks {
                    passive: Some(Arc::new(move |_qpos, _qvel, qfrc| {
                        h.fetch_add(1, Ordering::Relaxed);
                        qfrc[0] += force;
                    })),
                    ..ModelCallbacks::default()
                }
            })
            .collect();
        let mut pb = MjBatch::new_per_env(
            &m,
            cbs,
            BatchConfig {
                nthread: 2,
                persistent: false,
            },
        )
        .expect("per-env batch");
        assert_eq!(pb.step(None, 2, Stage::None).expect("per-env step"), 0);
        assert!(hits.load(Ordering::Relaxed) >= 8);
        let (v_off, _) = pb.state_component_range(StateSpec::QVEL).unwrap();
        for i in 0..3 {
            assert!(pb.sim_state(i + 1).unwrap()[v_off] > pb.sim_state(i).unwrap()[v_off]);
        }
    }

    #[test]
    fn bvh_aabb_body_only_expansion_and_set_const_refit() {
        let sizes = MjModelSizes {
            nbody: 2,
            njnt: 1,
            nq: 1,
            nv: 1,
            ntree: 1,
            ngeom: 1,
            nbvh: 2,
            nbvhstatic: 2,
            nM: 1,
            nD: 1,
            nB: 1,
            nC: 1,
            ..Default::default()
        };
        let mut m = MjModel::make_from_sizes(&sizes).expect("bvh model");

        m.body_parentid = vec![0, 0];
        m.body_rootid = vec![0, 1];
        m.body_weldid = vec![0, 1];
        m.body_mocapid = vec![-1, -1];
        m.body_jntnum = vec![0, 1];
        m.body_jntadr = vec![-1, 0];
        m.body_dofnum = vec![0, 1];
        m.body_dofadr = vec![-1, 0];
        m.body_treeid = vec![-1, 0];
        m.body_geomnum = vec![0, 1];
        m.body_geomadr = vec![-1, 0];
        // Node 0 is body 1's static BVH leaf; node 1 is a synthetic non-body (mesh) BVH entry.
        m.body_bvhadr = vec![-1, 0];
        m.body_bvhnum = vec![0, 1];
        m.bvh_child = vec![-1, -1, -1, -1];
        m.bvh_nodeid = vec![0, -1];
        m.bvh_aabb = vec![f64_to_real(99.0); 12];
        m.body_simple = vec![0, 2];
        m.body_quat = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        m.body_iquat = m.body_quat.clone();
        m.body_mass = vec![0.0, 1.0];
        m.body_inertia = vec![0.0, 0.0, 0.0, 0.1, 0.1, 0.1];

        m.jnt_type = vec![JointType::Slide as i32];
        m.jnt_qposadr = vec![0];
        m.jnt_dofadr = vec![0];
        m.jnt_bodyid = vec![1];
        m.jnt_axis = vec![0.0, 0.0, 1.0];

        m.dof_bodyid = vec![1];
        m.dof_jntid = vec![0];
        m.dof_parentid = vec![-1];
        m.dof_treeid = vec![0];
        m.dof_Madr = vec![0];
        m.dof_simplenum = vec![1];
        m.M_rownnz = vec![1];
        m.M_rowadr = vec![0];
        m.M_colind = vec![0];
        m.D_rownnz = vec![1];
        m.D_rowadr = vec![0];
        m.D_colind = vec![0];
        m.B_rownnz = vec![0, 1];
        m.B_rowadr = vec![0, 0];
        m.B_colind = vec![0];
        m.mapM2M = vec![0];
        m.mapM2D = vec![0];
        m.mapD2M = vec![0];

        m.geom_type = vec![GeomType::Sphere as i32];
        m.geom_bodyid = vec![1];
        m.geom_dataid = vec![-1];
        m.geom_quat = vec![1.0, 0.0, 0.0, 0.0];
        m.geom_size = vec![f64_to_real(0.1), 0.0, 0.0];

        let mut d = mujoco_engine::support::make_data(&m);
        mujoco_engine::setconst::set_const(&mut m, &mut d);

        let mut b = MjBatch::new(
            &m,
            3,
            BatchConfig {
                nthread: 2,
                persistent: false,
            },
        )
        .expect("bvh batch");
        b.expand("geom_size").expect("expand geom_size");
        {
            let gs = b.expanded_mut("geom_size").unwrap().as_real_mut().unwrap();
            for i in 0..3 {
                gs[i * 3] = f64_to_real(0.2 + 0.1 * (i as f64));
            }
        }
        assert_eq!(b.set_const(None).expect("set_const"), 0);

        // `bvh_aabb` must be derived-expanded with body-only row length 6 (not 12).
        let bvh = b
            .expanded("bvh_aabb")
            .expect("bvh_aabb derived-expanded")
            .as_real()
            .expect("Real slice");
        assert_eq!(bvh.len(), 3 * 6);
        let tol = if cfg!(feature = "single-precision") {
            1e-5
        } else {
            1e-12
        };
        let mut dst = m.clone();
        for i in 0..3 {
            let expected_r = 0.2 + 0.1 * (i as f64);
            assert!((real_to_f64(bvh[i * 6 + 3]) - expected_r).abs() < tol);
            b.get_model(i, &mut dst).expect("get_model");
            assert!((real_to_f64(dst.bvh_aabb[3]) - expected_r).abs() < tol);
            // Non-body (mesh) BVH suffix at indices 6..12 remains untouched!
            for &v in &dst.bvh_aabb[6..12] {
                assert!((real_to_f64(v) - 99.0).abs() < tol);
            }
        }
    }

    #[test]
    fn get_model_get_data_and_rollout_validation_errors() {
        let m = make_free_slider_model();
        let mut b = MjBatch::new(
            &m,
            3,
            BatchConfig {
                nthread: 2,
                persistent: false,
            },
        )
        .expect("batch");

        // `get_model` / `get_data` out-of-range and size-mismatch rejection.
        let mut m_same = m.clone();
        assert!(matches!(
            b.get_model(3, &mut m_same),
            Err(BatchError::InvalidArgument(_))
        ));
        let wrong_sizes = MjModelSizes {
            nbody: 1,
            ..Default::default()
        };
        let mut m_small = MjModel::make_from_sizes(&wrong_sizes).expect("small model");
        m_small.body_treeid = vec![-1];
        m_small.body_mocapid = vec![-1];
        assert!(matches!(
            b.get_model(0, &mut m_small),
            Err(BatchError::InvalidArgument(_))
        ));
        let mut d_small = mujoco_engine::support::make_data(&m_small);
        assert!(matches!(
            b.get_data(3, &mut d_small),
            Err(BatchError::InvalidArgument(_))
        ));
        assert!(matches!(
            b.get_data(0, &mut d_small),
            Err(BatchError::InvalidArgument(_))
        ));

        // Rollout argument validation.
        assert!(matches!(
            b.rollout(None, 0, None, &mut []),
            Err(BatchError::InvalidArgument(_))
        ));
        let bad_ctrl = vec![0.0 as Real; 3];
        assert!(matches!(
            b.rollout(None, 1, Some((&bad_ctrl, StateSpec::QPOS)), &mut []),
            Err(BatchError::InvalidArgument(_))
        ));
        let mut short_state = vec![0.0 as Real; 1];
        let mut bad_state_rec = [BatchRecord::State {
            spec: StateSpec::QPOS,
            buf: &mut short_state,
        }];
        assert!(matches!(
            b.rollout(None, 2, None, &mut bad_state_rec),
            Err(BatchError::InvalidArgument(_))
        ));
        let mut wrong_kind = FieldData::zeros(FieldKind::I32, 3 * 2 * 6);
        let mut bad_kind_rec = [BatchRecord::Field {
            name: "xpos",
            buf: &mut wrong_kind,
        }];
        assert!(matches!(
            b.rollout(None, 2, None, &mut bad_kind_rec),
            Err(BatchError::InvalidArgument(_))
        ));
        let mut unk_buf = FieldData::zeros(FieldKind::Real, 3);
        let mut bad_name_rec = [BatchRecord::Field {
            name: "does_not_exist",
            buf: &mut unk_buf,
        }];
        assert!(matches!(
            b.rollout(None, 1, None, &mut bad_name_rec),
            Err(BatchError::InvalidField(_))
        ));
    }

    #[test]
    fn expanded_enableflags_sleep_on_non_persistent_traps_cleanly() {
        let m = make_free_slider_model();
        let mut b = MjBatch::new(
            &m,
            3,
            BatchConfig {
                nthread: 2,
                persistent: false,
            },
        )
        .expect("non-persistent batch");
        b.expand("opt.enableflags").expect("expand opt.enableflags");
        {
            let flags = b
                .expanded_mut("opt.enableflags")
                .unwrap()
                .as_i32_mut()
                .unwrap();
            flags[1] |= EnableFlags::SLEEP.bits().cast_signed();
        }
        let nfail = b.step(None, 2, Stage::Pos).expect("step traps cleanly");
        assert_eq!(nfail, 1);
        assert_eq!(b.status(), &[0, 1, 0]);
        assert!(
            b.error(1).contains("persistent"),
            "unexpected error: {}",
            b.error(1)
        );
        assert_eq!(b.error(0), "");
        assert_eq!(b.error(2), "");
    }
}

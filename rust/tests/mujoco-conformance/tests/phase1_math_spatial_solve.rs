#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

//! Phase 1 differential conformance tests for `math`, `spatial`, `sparse`, `solve`, and `support`
//! against the in-tree C MuJoCo 4.1.1 oracle (`build/lib/libmujoco`).

use std::path::Path;

use mujoco::{
    MJ_MINVAL, Real, load_model_mjb, make_data,
    math::{
        dot, l1, mju_round, mul_mat_mat, mul_mat_t_vec, mul_mat_vec, normalize3, normalize4,
        sqr_mat_td, sum,
    },
    solve::{
        band_mul_mat_vec, band2dense, chol_factor, chol_factor_band, chol_factor_sparse,
        chol_solve, chol_solve_band, chol_solve_sparse, chol_update, chol_update_sparse,
        dense2band, factor_i, factor_lu, factor_lu_sparse, factor_lu6, factor_m, qcqp, qcqp2,
        qcqp3, solve_ld, solve_lu, solve_lu_sparse, solve_lu6, solve_m,
    },
    sparse::{
        dense2sparse, make_b_sparse, make_dof_dof_maps, make_dof_dof_sparse, mul_mat_t_vec_sparse,
        mul_mat_vec_sparse, mul_sym_vec_sparse, sparse2dense, super_sparse, sym2dense,
        transpose_sparse,
    },
    spatial::{
        cross_force, cross_motion, deriv_expmap, deriv_quat, eig3, euler_2_quat, inert_com,
        mat_2_quat, mat_2_rot, mul_inert_vec, mul_pose, mul_quat, mul_quat_axis, neg_pose,
        quat_2_mat, quat_2_vel, quat_integrate, quat_z_2_vec, rot_vec_quat, sub_quat,
        transform_spatial, trn_vec_pose, try_make_frame,
    },
    support::{apply_ft, differentiate_pos, full_m, integrate_pos, mul_m, mul_m2, normalize_quat},
};
use mujoco_sys_oracle::{OracleModel, c_ops};
use mujoco_types::{ParityMode, StateSpec, compare_real, compare_real_slice, f64_to_real};

/// Deterministic pseudo-random `f64` generator in `[-1.0, 1.0]` so tests need zero RNG deps.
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

    #[allow(clippy::cast_precision_loss)]
    fn next_f64(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64);
        2.0 * bits - 1.0
    }

    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.next_f64()).collect()
    }
}

fn to_reals(xs: &[f64]) -> Vec<Real> {
    xs.iter().copied().map(f64_to_real).collect()
}

fn assert_parity_vec(name: &str, rust: &[Real], oracle: &[f64]) {
    let oracle_r = to_reals(oracle);
    compare_real_slice(name, rust, &oracle_r, ParityMode::default())
        .unwrap_or_else(|e| panic!("{name} parity mismatch: {e}"));
}

#[test]
fn dense_blas_and_rounding_match_c_oracle_bitwise() {
    for x in [
        -100.5,
        -2.5,
        -1.5,
        -0.500_000_1,
        -0.5,
        -0.499_999_9,
        -0.0,
        0.0,
        0.499_999_9,
        0.5,
        0.500_000_1,
        1.5,
        2.5,
        42.75,
    ] {
        assert_eq!(mju_round(f64_to_real(x)), c_ops::round(x), "mju_round({x})");
    }

    let mut rng = DetRng::new(0x5EED_0001);
    for len in 0..=37 {
        let a_f64 = rng.vec(len);
        let b_f64 = rng.vec(len);
        let a_r = to_reals(&a_f64);
        let b_r = to_reals(&b_f64);

        compare_real(
            "dot",
            len,
            dot(&a_r, &b_r),
            f64_to_real(c_ops::dot(&a_f64, &b_f64)),
            ParityMode::default(),
        )
        .expect("mju_dot parity");
        compare_real(
            "sum",
            len,
            sum(&a_r),
            f64_to_real(c_ops::sum(&a_f64)),
            ParityMode::default(),
        )
        .expect("mju_sum parity");
        compare_real(
            "l1",
            len,
            l1(&a_r),
            f64_to_real(c_ops::l1(&a_f64)),
            ParityMode::default(),
        )
        .expect("mju_L1 parity");
    }

    // Test dense matrix routines across odd/even/large dimensions (including >128 rows for `mulMatTVec`).
    for (nr, nc, c2) in [(1, 1, 1), (3, 5, 4), (7, 9, 6), (135, 11, 7)] {
        let mat = rng.vec(nr * nc);
        let mut vec_in = rng.vec(nr.max(nc));
        if nr > 3 {
            vec_in[2] = 0.0; // exercise zero-skip branch in `mul_mat_t_vec`
        }
        let mat2 = rng.vec(nc * c2);
        let diag: Vec<f64> = (0..nr).map(|i| 0.2 + (i % 5) as f64 * 0.35).collect();

        let mat_r = to_reals(&mat);
        let vec_r = to_reals(&vec_in);
        let mat2_r = to_reals(&mat2);
        let diag_r = to_reals(&diag);

        let mut r_mv = vec![0.0 as Real; nr];
        let mut c_mv = vec![0.0_f64; nr];
        mul_mat_vec(&mut r_mv, &mat_r, &vec_r[..nc], nr, nc);
        c_ops::mul_mat_vec(&mut c_mv, &mat, &vec_in[..nc], nr, nc);
        assert_parity_vec("mul_mat_vec", &r_mv, &c_mv);

        let mut r_mtv = vec![0.0 as Real; nc];
        let mut c_mtv = vec![0.0_f64; nc];
        mul_mat_t_vec(&mut r_mtv, &mat_r, &vec_r[..nr], nr, nc);
        c_ops::mul_mat_t_vec(&mut c_mtv, &mat, &vec_in[..nr], nr, nc);
        assert_parity_vec("mul_mat_t_vec", &r_mtv, &c_mtv);

        let mut r_mm = vec![0.0 as Real; nr * c2];
        let mut c_mm = vec![0.0_f64; nr * c2];
        mul_mat_mat(&mut r_mm, &mat_r, &mat2_r, nr, nc, c2);
        c_ops::mul_mat_mat(&mut c_mm, &mat, &mat2, nr, nc, c2);
        assert_parity_vec("mul_mat_mat", &r_mm, &c_mm);

        let mut r_sq = vec![0.0 as Real; nc * nc];
        let mut c_sq = vec![0.0_f64; nc * nc];
        sqr_mat_td(&mut r_sq, &mat_r, Some(&diag_r), nr, nc);
        c_ops::sqr_mat_td(&mut c_sq, &mat, Some(&diag), nr, nc);
        assert_parity_vec("sqr_mat_td(diag)", &r_sq, &c_sq);

        sqr_mat_td(&mut r_sq, &mat_r, None, nr, nc);
        c_ops::sqr_mat_td(&mut c_sq, &mat, None, nr, nc);
        assert_parity_vec("sqr_mat_td(None)", &r_sq, &c_sq);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn quaternions_poses_and_spatial_algebra_match_c_oracle_bitwise() {
    let mut rng = DetRng::new(0x5EED_0002);

    for trial in 0..24 {
        let mut q1_r = [
            f64_to_real(rng.next_f64()),
            f64_to_real(rng.next_f64()),
            f64_to_real(rng.next_f64()),
            f64_to_real(rng.next_f64()),
        ];
        let mut q2_r = [
            f64_to_real(rng.next_f64()),
            f64_to_real(rng.next_f64()),
            f64_to_real(rng.next_f64()),
            f64_to_real(rng.next_f64()),
        ];
        let _ = normalize4(&mut q1_r);
        let _ = normalize4(&mut q2_r);
        let q1 = [
            q1_r[0] as f64,
            q1_r[1] as f64,
            q1_r[2] as f64,
            q1_r[3] as f64,
        ];
        let q2 = [
            q2_r[0] as f64,
            q2_r[1] as f64,
            q2_r[2] as f64,
            q2_r[3] as f64,
        ];

        let v = [rng.next_f64(), rng.next_f64(), rng.next_f64()];
        let v_r = [f64_to_real(v[0]), f64_to_real(v[1]), f64_to_real(v[2])];

        assert_parity_vec(
            "rot_vec_quat",
            &rot_vec_quat(&v_r, &q1_r),
            &c_ops::rot_vec_quat(&v, &q1),
        );
        assert_parity_vec(
            "mul_quat",
            &mul_quat(&q1_r, &q2_r),
            &c_ops::mul_quat(&q1, &q2),
        );
        assert_parity_vec(
            "mul_quat_axis",
            &mul_quat_axis(&q1_r, &v_r),
            &c_ops::mul_quat_axis(&q1, &v),
        );
        assert_parity_vec(
            "quat_2_vel",
            &quat_2_vel(&q1_r, f64_to_real(0.02)),
            &c_ops::quat_2_vel(&q1, 0.02),
        );
        assert_parity_vec(
            "sub_quat",
            &sub_quat(&q1_r, &q2_r),
            &c_ops::sub_quat(&q1, &q2),
        );

        let mat_r = quat_2_mat(&q1_r);
        let mat_c = c_ops::quat_2_mat(&q1);
        assert_parity_vec("quat_2_mat", &mat_r, &mat_c);
        assert_parity_vec(
            "mat_2_quat",
            &mat_2_quat(&mat_r),
            &c_ops::mat_2_quat(&mat_c),
        );
        assert_parity_vec(
            "deriv_quat",
            &deriv_quat(&q1_r, &v_r),
            &c_ops::deriv_quat(&q1, &v),
        );

        // Exercise all regimes of `deriv_expmap` (tiny, < 1.75 minimax, >= 1.75 closed-form, > pi wrap).
        let scale = match trial % 4 {
            0 => 1e-9,
            1 => 0.8,
            2 => 2.4,
            _ => 4.2,
        };
        let expmap = [v[0] * scale, v[1] * scale, v[2] * scale];
        let expmap_r = [
            f64_to_real(expmap[0]),
            f64_to_real(expmap[1]),
            f64_to_real(expmap[2]),
        ];
        assert_parity_vec(
            "deriv_expmap",
            &deriv_expmap(&expmap_r, &v_r),
            &c_ops::deriv_expmap(&expmap, &v),
        );

        let dt = if trial % 2 == 0 { 1e-8 } else { 0.15 };
        let mut qi_r = q1_r;
        let mut qi_c = q1;
        quat_integrate(&mut qi_r, &v_r, f64_to_real(dt));
        c_ops::quat_integrate(&mut qi_c, &v, dt);
        assert_parity_vec("quat_integrate", &qi_r, &qi_c);

        assert_parity_vec(
            "quat_z_2_vec",
            &quat_z_2_vec(&v_r),
            &c_ops::quat_z_2_vec(&v),
        );

        let p1 = [rng.next_f64(), rng.next_f64(), rng.next_f64()];
        let p2 = [rng.next_f64(), rng.next_f64(), rng.next_f64()];
        let p1_r = [f64_to_real(p1[0]), f64_to_real(p1[1]), f64_to_real(p1[2])];
        let p2_r = [f64_to_real(p2[0]), f64_to_real(p2[1]), f64_to_real(p2[2])];

        let (mp_r, mq_r) = mul_pose(&p1_r, &q1_r, &p2_r, &q2_r);
        let (mp_c, mq_c) = c_ops::mul_pose(&p1, &q1, &p2, &q2);
        assert_parity_vec("mul_pose.pos", &mp_r, &mp_c);
        assert_parity_vec("mul_pose.quat", &mq_r, &mq_c);

        let (np_r, nq_r) = neg_pose(&p1_r, &q1_r);
        let (np_c, nq_c) = c_ops::neg_pose(&p1, &q1);
        assert_parity_vec("neg_pose.pos", &np_r, &np_c);
        assert_parity_vec("neg_pose.quat", &nq_r, &nq_c);

        assert_parity_vec(
            "trn_vec_pose",
            &trn_vec_pose(&p1_r, &q1_r, &v_r),
            &c_ops::trn_vec_pose(&p1, &q1, &v),
        );

        // 6D spatial algebra
        let vel6: [f64; 6] = core::array::from_fn(|_| rng.next_f64());
        let f6: [f64; 6] = core::array::from_fn(|_| rng.next_f64());
        let vel6_r: [Real; 6] = core::array::from_fn(|i| f64_to_real(vel6[i]));
        let f6_r: [Real; 6] = core::array::from_fn(|i| f64_to_real(f6[i]));
        assert_parity_vec(
            "cross_motion",
            &cross_motion(&vel6_r, &f6_r),
            &c_ops::cross_motion(&vel6, &f6),
        );
        assert_parity_vec(
            "cross_force",
            &cross_force(&vel6_r, &f6_r),
            &c_ops::cross_force(&vel6, &f6),
        );

        let inert_principal = [
            f64_to_real(0.4 + rng.next_f64().abs()),
            f64_to_real(0.6 + rng.next_f64().abs()),
            f64_to_real(0.9 + rng.next_f64().abs()),
        ];
        let cinert_r = inert_com(&inert_principal, &mat_r, &p1_r, f64_to_real(2.5));
        let cinert_c: [f64; 10] = core::array::from_fn(|i| cinert_r[i] as f64);
        assert_parity_vec(
            "mul_inert_vec",
            &mul_inert_vec(&cinert_r, &vel6_r),
            &c_ops::mul_inert_vec(&cinert_c, &vel6),
        );

        for flg_force in [false, true] {
            assert_parity_vec(
                "transform_spatial(rot)",
                &transform_spatial(&vel6_r, flg_force, &p1_r, &p2_r, Some(&mat_r)),
                &c_ops::transform_spatial(&vel6, flg_force, &p1, &p2, Some(&mat_c)),
            );
            assert_parity_vec(
                "transform_spatial(None)",
                &transform_spatial(&vel6_r, flg_force, &p1_r, &p2_r, None),
                &c_ops::transform_spatial(&vel6, flg_force, &p1, &p2, None),
            );
        }
    }

    // `eig3`, `mat_2_rot`, `euler_2_quat`, and `try_make_frame`.
    for seq in ["xyz", "ZYX", "zxz", "YZX"] {
        let euler = [0.35, -0.7, 1.1];
        let euler_r = [
            f64_to_real(euler[0]),
            f64_to_real(euler[1]),
            f64_to_real(euler[2]),
        ];
        let q_r = euler_2_quat(&euler_r, seq).expect("valid euler sequence");
        let q_c = c_ops::euler_2_quat(&euler, seq);
        assert_parity_vec("euler_2_quat", &q_r, &q_c);
    }

    let sym = [4.2, -1.1, 0.7, -1.1, 3.3, -0.4, 0.7, -0.4, 2.1];
    let sym_r: [Real; 9] = core::array::from_fn(|i| f64_to_real(sym[i]));
    let (mut val_r, mut vec_r, mut eq_r) = ([0.0 as Real; 3], [0.0 as Real; 9], [0.0 as Real; 4]);
    let (mut val_c, mut vec_c, mut eq_c) = ([0.0_f64; 3], [0.0_f64; 9], [0.0_f64; 4]);
    let it_r = eig3(&mut val_r, &mut vec_r, &mut eq_r, &sym_r);
    let it_c = usize::try_from(c_ops::eig3(&mut val_c, &mut vec_c, &mut eq_c, &sym)).unwrap();
    assert_eq!(it_r, it_c);
    assert_parity_vec("eig3.val", &val_r, &val_c);
    assert_parity_vec("eig3.vec", &vec_r, &vec_c);
    assert_parity_vec("eig3.quat", &eq_r, &eq_c);

    let def_grad = [1.1, 0.25, -0.1, -0.2, 0.95, 0.3, 0.15, -0.25, 1.05];
    let def_grad_r: [Real; 9] = core::array::from_fn(|i| f64_to_real(def_grad[i]));
    let mut rot_q_r = [f64_to_real(1.0), 0.0, 0.0, 0.0];
    let mut rot_q_c = [1.0_f64, 0.0, 0.0, 0.0];
    let rot_it_r = mat_2_rot(&mut rot_q_r, &def_grad_r);
    let rot_it_c = usize::try_from(c_ops::mat_2_rot(&mut rot_q_c, &def_grad)).unwrap();
    assert_eq!(rot_it_r, rot_it_c);
    assert_parity_vec("mat_2_rot", &rot_q_r, &rot_q_c);

    let mut axis = [f64_to_real(0.3), f64_to_real(-0.7), f64_to_real(0.5)];
    let _ = normalize3(&mut axis);
    let mut frame_r = [axis[0], axis[1], axis[2], 0.1, 0.8, -0.2, 0.0, 0.0, 0.0];
    let mut frame_c: [f64; 9] = core::array::from_fn(|i| frame_r[i] as f64);
    try_make_frame(&mut frame_r).expect("valid frame x-axis");
    c_ops::make_frame(&mut frame_c);
    assert_parity_vec("try_make_frame", &frame_r, &frame_c);
}

#[test]
fn csr_sparse_and_kinematic_topology_builders_match_c_oracle() {
    // 6x8 matrix with contiguous supernode rows (rows 1..=3 share identical sparsity pattern).
    let nr = 6_usize;
    let nc = 8_usize;
    #[rustfmt::skip]
    let dense: [f64; 48] = [
        1.5, 0.0, -2.0, 0.0, 0.5, 0.0, 0.0, 3.0,
        0.0, 2.0, -1.0, 0.5, 0.0, 4.0, -0.5, 0.0,
        0.0, -3.0, 2.5, 1.5, 0.0, -1.0, 0.25, 0.0,
        0.0, 0.5, 1.25, -2.5, 0.0, 0.75, 1.5, 0.0,
        -1.0, 0.0, 0.0, 0.0, 2.25, 0.0, 0.0, -0.75,
        0.0, 0.0, 1.0, -1.0, 0.5, 0.25, -0.5, 2.0,
    ];
    let dense_r = to_reals(&dense);

    let cap = nr * nc;
    let (mut sp_r, mut rnnz_r, mut radr_r, mut cind_r) = (
        vec![0.0 as Real; cap],
        vec![0_i32; nr],
        vec![0_i32; nr],
        vec![0_i32; cap],
    );
    let (mut sp_c, mut rnnz_c, mut radr_c, mut cind_c) = (
        vec![0.0_f64; cap],
        vec![0_i32; nr],
        vec![0_i32; nr],
        vec![0_i32; cap],
    );
    dense2sparse(
        &mut sp_r,
        &dense_r,
        nr,
        nc,
        &mut rnnz_r,
        &mut radr_r,
        &mut cind_r,
    )
    .expect("dense2sparse");
    assert_eq!(
        c_ops::dense2sparse(
            &mut sp_c,
            &dense,
            nr,
            nc,
            &mut rnnz_c,
            &mut radr_c,
            &mut cind_c
        ),
        0
    );
    let total_nnz = usize::try_from(radr_r[nr - 1] + rnnz_r[nr - 1]).unwrap();
    assert_eq!(rnnz_r, rnnz_c);
    assert_eq!(radr_r, radr_c);
    assert_eq!(cind_r[..total_nnz], cind_c[..total_nnz]);
    assert_parity_vec("dense2sparse", &sp_r[..total_nnz], &sp_c[..total_nnz]);

    let mut roundtrip_r = vec![0.0 as Real; cap];
    let mut roundtrip_c = vec![0.0_f64; cap];
    sparse2dense(&mut roundtrip_r, &sp_r, nr, nc, &rnnz_r, &radr_r, &cind_r);
    c_ops::sparse2dense(&mut roundtrip_c, &sp_c, nr, nc, &rnnz_c, &radr_c, &cind_c);
    assert_parity_vec("sparse2dense", &roundtrip_r, &roundtrip_c);

    let mut super_r = vec![0_i32; nr];
    let mut super_c = vec![0_i32; nr];
    super_sparse(nr, &mut super_r, &rnnz_r, &radr_r, &cind_r);
    c_ops::super_sparse(nr, &mut super_c, &rnnz_c, &radr_c, &cind_c);
    assert_eq!(super_r, super_c);
    assert_eq!(super_r[1], 2); // 3-row supernode at rows 1, 2, 3

    let mut rng = DetRng::new(0x5EED_0003);
    let vec_nc = rng.vec(nc);
    let vec_nc_r = to_reals(&vec_nc);
    let (mut mv_r, mut mv_c) = (vec![0.0 as Real; nr], vec![0.0_f64; nr]);
    mul_mat_vec_sparse(
        &mut mv_r,
        &sp_r,
        &vec_nc_r,
        nr,
        &rnnz_r,
        &radr_r,
        &cind_r,
        Some(&super_r),
    );
    c_ops::mul_mat_vec_sparse(
        &mut mv_c,
        &sp_c,
        &vec_nc,
        nr,
        &rnnz_c,
        &radr_c,
        &cind_c,
        Some(&super_c),
    );
    assert_parity_vec("mul_mat_vec_sparse(super)", &mv_r, &mv_c);

    let vec_nr = rng.vec(nr);
    let vec_nr_r = to_reals(&vec_nr);
    let (mut mtv_r, mut mtv_c) = (vec![0.0 as Real; nc], vec![0.0_f64; nc]);
    mul_mat_t_vec_sparse(
        &mut mtv_r, &sp_r, &vec_nr_r, nr, nc, &rnnz_r, &radr_r, &cind_r,
    );
    c_ops::mul_mat_t_vec_sparse(
        &mut mtv_c, &sp_c, &vec_nr, nr, nc, &rnnz_c, &radr_c, &cind_c,
    );
    assert_parity_vec("mul_mat_t_vec_sparse", &mtv_r, &mtv_c);

    let (mut tr_val_r, mut tr_rnnz_r, mut tr_radr_r, mut tr_cind_r, mut tr_sup_r) = (
        vec![0.0 as Real; total_nnz],
        vec![0_i32; nc],
        vec![0_i32; nc],
        vec![0_i32; total_nnz],
        vec![0_i32; nc],
    );
    let (mut tr_val_c, mut tr_rnnz_c, mut tr_radr_c, mut tr_cind_c, mut tr_sup_c) = (
        vec![0.0_f64; total_nnz],
        vec![0_i32; nc],
        vec![0_i32; nc],
        vec![0_i32; total_nnz],
        vec![0_i32; nc],
    );
    transpose_sparse(
        Some(&mut tr_val_r),
        &sp_r,
        nr,
        nc,
        Some(&mut tr_rnnz_r),
        &mut tr_radr_r,
        &mut tr_cind_r,
        Some(&mut tr_sup_r),
        &rnnz_r,
        &radr_r,
        &cind_r,
        Some(&super_r),
    );
    c_ops::transpose_sparse(
        Some(&mut tr_val_c),
        &sp_c,
        nr,
        nc,
        Some(&mut tr_rnnz_c),
        &mut tr_radr_c,
        &mut tr_cind_c,
        Some(&mut tr_sup_c),
        &rnnz_c,
        &radr_c,
        &cind_c,
        Some(&super_c),
    );
    assert_eq!(tr_rnnz_r, tr_rnnz_c);
    assert_eq!(tr_radr_r, tr_radr_c);
    assert_eq!(tr_cind_r, tr_cind_c);
    assert_eq!(tr_sup_r, tr_sup_c);
    assert_parity_vec("transpose_sparse", &tr_val_r, &tr_val_c);

    // Rebuild kinematic-tree `M`, `D`, `B`, `mapM2D`, `mapD2M`, and `mapM2M` from scratch on `humanoid.xml`!
    let humanoid_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("model/humanoid/humanoid.xml");
    let c_humanoid = OracleModel::from_xml_path(&humanoid_path).expect("compile humanoid.xml");
    let hm = load_model_mjb(&c_humanoid.to_mjb_bytes().expect("mjb")).expect("load humanoid");

    let nv = usize::try_from(hm.nv).unwrap();
    let nbody = usize::try_from(hm.nbody).unwrap();
    let n_m = usize::try_from(hm.nM).unwrap();
    let n_c = usize::try_from(hm.nC).unwrap();
    let n_d = usize::try_from(hm.nD).unwrap();
    let n_b = usize::try_from(hm.nB).unwrap();

    let mut m_rownnz = vec![0_i32; nv];
    let mut m_rowadr = vec![0_i32; nv];
    let mut m_colind = vec![0_i32; n_c];
    let mut scratch_nv = vec![0_i32; nv];
    make_dof_dof_sparse(
        nv,
        n_c,
        n_d,
        n_m,
        &hm.dof_parentid,
        &hm.dof_simplenum,
        &mut m_rownnz,
        &mut m_rowadr,
        None,
        &mut m_colind,
        true,
        false,
        &mut scratch_nv,
    )
    .expect("make M sparse");
    assert_eq!(m_rownnz, hm.M_rownnz);
    assert_eq!(m_rowadr, hm.M_rowadr);
    assert_eq!(m_colind, hm.M_colind);

    let mut d_rownnz = vec![0_i32; nv];
    let mut d_rowadr = vec![0_i32; nv];
    let mut d_diag = vec![0_i32; nv];
    let mut d_colind = vec![0_i32; n_d];
    make_dof_dof_sparse(
        nv,
        n_c,
        n_d,
        n_m,
        &hm.dof_parentid,
        &hm.dof_simplenum,
        &mut d_rownnz,
        &mut d_rowadr,
        Some(&mut d_diag),
        &mut d_colind,
        false,
        true,
        &mut scratch_nv,
    )
    .expect("make D sparse");
    assert_eq!(d_rownnz, hm.D_rownnz);
    assert_eq!(d_rowadr, hm.D_rowadr);
    assert_eq!(d_diag, hm.D_diag);
    assert_eq!(d_colind, hm.D_colind);

    let mut b_rownnz = vec![0_i32; nbody];
    let mut b_rowadr = vec![0_i32; nbody];
    let mut b_colind = vec![0_i32; n_b];
    let mut scratch_body = vec![0_i32; nbody];
    make_b_sparse(
        nv,
        nbody,
        n_b,
        &hm.body_dofnum,
        &hm.body_parentid,
        &hm.body_dofadr,
        &mut b_rownnz,
        &mut b_rowadr,
        &mut b_colind,
        &mut scratch_body,
    )
    .expect("make B sparse");
    assert_eq!(b_rownnz, hm.B_rownnz);
    assert_eq!(b_rowadr, hm.B_rowadr);
    assert_eq!(b_colind, hm.B_colind);

    let mut map_m2d = vec![0_i32; n_d];
    let mut map_d2m = vec![0_i32; n_c];
    let mut map_m2m = vec![0_i32; n_c];
    let mut scratch_nm = vec![0_i32; n_m];
    make_dof_dof_maps(
        nv,
        n_m,
        n_c,
        &hm.dof_Madr,
        &hm.dof_simplenum,
        &hm.dof_parentid,
        &d_rownnz,
        &d_rowadr,
        &d_colind,
        &m_rownnz,
        &m_rowadr,
        &m_colind,
        &mut map_m2d,
        &mut map_d2m,
        &mut map_m2m,
        &mut scratch_nm,
        &mut scratch_nv,
    )
    .expect("make_dof_dof_maps");
    assert_eq!(map_m2d, hm.mapM2D);
    assert_eq!(map_d2m, hm.mapD2M);
    assert_eq!(map_m2m, hm.mapM2M);
}

#[test]
#[allow(clippy::too_many_lines)]
fn cholesky_lu_qcqp_and_live_humanoid_ldl_match_c_oracle_bitwise() {
    let mut rng = DetRng::new(0x5EED_0004);

    // 1. Dense Cholesky (`cholFactorSmall` for `n < 12` and `cholFactorPanel2x4` for `n >= 12`), solve, and rank-1 update/downdate.
    for n in [1_usize, 3, 4, 7, 11, 12, 13, 16, 19, 24] {
        let b = rng.vec(n * n);
        let mut spd = vec![0.0_f64; n * n];
        c_ops::sqr_mat_td(&mut spd, &b, None, n, n);
        for i in 0..n {
            spd[i * (n + 1)] += 0.5;
        }

        let mut l_r = to_reals(&spd);
        let mut l_c = spd.clone();
        let rank_r = chol_factor(&mut l_r, n, MJ_MINVAL);
        let rank_c = usize::try_from(c_ops::chol_factor(&mut l_c, n, MJ_MINVAL as f64)).unwrap();
        assert_eq!(rank_r, n);
        assert_eq!(rank_r, rank_c);
        assert_parity_vec("chol_factor", &l_r, &l_c);

        let rhs = rng.vec(n);
        let rhs_r = to_reals(&rhs);
        let (mut sol_r, mut sol_c) = (vec![0.0 as Real; n], vec![0.0_f64; n]);
        chol_solve(&mut sol_r, &l_r, &rhs_r, n);
        c_ops::chol_solve(&mut sol_c, &l_c, &rhs, n);
        assert_parity_vec("chol_solve", &sol_r, &sol_c);

        let mut u_c = rng.vec(n);
        for v in &mut u_c {
            *v *= 0.1;
        }
        if n >= 4 {
            u_c[1] = 0.0; // exercise single-column fast path inside `chol_update`
        }
        let mut u_r = to_reals(&u_c);
        let up_rank_r = chol_update(&mut l_r, &mut u_r, n, true);
        let up_rank_c = usize::try_from(c_ops::chol_update(&mut l_c, &mut u_c, n, true)).unwrap();
        assert_eq!(up_rank_r, up_rank_c);
        assert_parity_vec("chol_update(+)", &l_r, &l_c);
    }

    // 2. Band-dense Cholesky + band conversions + band matrix-vector multiply.
    let (ntotal, nband, ndense) = (9_usize, 3_usize, 2_usize);
    let raw = rng.vec(ntotal * ntotal);
    let mut full_spd = vec![0.0_f64; ntotal * ntotal];
    c_ops::sqr_mat_td(&mut full_spd, &raw, None, ntotal, ntotal);
    for i in 0..ntotal {
        full_spd[i * (ntotal + 1)] += 2.0;
    }
    let full_spd_r = to_reals(&full_spd);
    let band_len = (ntotal - ndense) * nband + ndense * ntotal;
    let (mut band_r, mut band_c) = (vec![0.0 as Real; band_len], vec![0.0_f64; band_len]);
    dense2band(&mut band_r, &full_spd_r, ntotal, nband, ndense);
    c_ops::dense2band(&mut band_c, &full_spd, ntotal, nband, ndense);
    assert_parity_vec("dense2band", &band_r, &band_c);

    let vec2 = rng.vec(ntotal * 2);
    let vec2_r = to_reals(&vec2);
    let (mut bmv_r, mut bmv_c) = (vec![0.0 as Real; ntotal * 2], vec![0.0_f64; ntotal * 2]);
    band_mul_mat_vec(&mut bmv_r, &band_r, &vec2_r, ntotal, nband, ndense, 2, true);
    c_ops::band_mul_mat_vec(&mut bmv_c, &band_c, &vec2, ntotal, nband, ndense, 2, true);
    assert_parity_vec("band_mul_mat_vec", &bmv_r, &bmv_c);

    let (mut dense_back_r, mut dense_back_c) = (
        vec![0.0 as Real; ntotal * ntotal],
        vec![0.0_f64; ntotal * ntotal],
    );
    band2dense(&mut dense_back_r, &band_r, ntotal, nband, ndense, true);
    c_ops::band2dense(&mut dense_back_c, &band_c, ntotal, nband, ndense, true);
    assert_parity_vec("band2dense", &dense_back_r, &dense_back_c);

    let min_r = chol_factor_band(
        &mut band_r,
        ntotal,
        nband,
        ndense,
        f64_to_real(0.05),
        f64_to_real(0.01),
    );
    let min_c = c_ops::chol_factor_band(&mut band_c, ntotal, nband, ndense, 0.05, 0.01);
    compare_real(
        "chol_factor_band.min",
        0,
        min_r,
        f64_to_real(min_c),
        ParityMode::default(),
    )
    .expect("chol_factor_band min");
    assert_parity_vec("chol_factor_band", &band_r, &band_c);

    let (mut bsol_r, mut bsol_c) = (vec![0.0 as Real; ntotal], vec![0.0_f64; ntotal]);
    chol_solve_band(
        &mut bsol_r,
        &band_r,
        &vec2_r[..ntotal],
        ntotal,
        nband,
        ndense,
    );
    c_ops::chol_solve_band(&mut bsol_c, &band_c, &vec2[..ntotal], ntotal, nband, ndense);
    assert_parity_vec("chol_solve_band", &bsol_r, &bsol_c);

    // 3. Dense LU (`factor_lu` / `solve_lu`) and unrolled 6x6 LU (`factor_lu6` / `solve_lu6`).
    for n in [1_usize, 4, 6, 9] {
        let mut a_c = rng.vec(n * n);
        for i in 0..n {
            a_c[i * (n + 1)] += 2.0;
        }
        let mut a_r = to_reals(&a_c);
        let mut piv_r = vec![0_usize; n];
        let mut piv_c = vec![0_i32; n];
        assert!(factor_lu(&mut a_r, n, &mut piv_r));
        assert!(c_ops::factor_lu(&mut a_c, n, &mut piv_c));
        assert_parity_vec("factor_lu", &a_r, &a_c);

        let rhs = rng.vec(n);
        let rhs_r = to_reals(&rhs);
        let (mut x_r, mut x_c) = (vec![0.0 as Real; n], vec![0.0_f64; n]);
        solve_lu(&mut x_r, &a_r, &rhs_r, &piv_r, n);
        c_ops::solve_lu(&mut x_c, &a_c, &rhs, &piv_c, n);
        assert_parity_vec("solve_lu", &x_r, &x_c);
    }

    let mut a6_c: [f64; 36] = core::array::from_fn(|i| {
        let v = rng.next_f64();
        if i % 7 == 0 { v + 2.5 } else { v }
    });
    let mut a6_r: [Real; 36] = core::array::from_fn(|i| f64_to_real(a6_c[i]));
    let mut piv6_r = [0_usize; 6];
    let mut piv6_c = [0_i32; 6];
    assert!(factor_lu6(&mut a6_r, &mut piv6_r));
    assert!(c_ops::factor_lu6(&mut a6_c, &mut piv6_c));
    assert_parity_vec("factor_lu6", &a6_r, &a6_c);
    let b6_c: [f64; 6] = core::array::from_fn(|_| rng.next_f64());
    let b6_r: [Real; 6] = core::array::from_fn(|i| f64_to_real(b6_c[i]));
    assert_parity_vec(
        "solve_lu6",
        &solve_lu6(&a6_r, &b6_r, &piv6_r),
        &c_ops::solve_lu6(&a6_c, &b6_c, &piv6_c),
    );

    // 4. QCQP (2D, 3D, and n = 4, 5) across constrained and unconstrained radii.
    for radius in [0.15_f64, 50.0] {
        let a2 = [3.5, 0.6, 0.6, 2.8];
        let b2 = [-1.2, 0.9];
        let d2 = [0.8, 1.3];
        let mut r2_r = [0.0 as Real; 2];
        let mut r2_c = [0.0_f64; 2];
        let act2_r = qcqp2(
            &mut r2_r,
            &a2.map(f64_to_real),
            &b2.map(f64_to_real),
            &d2.map(f64_to_real),
            f64_to_real(radius),
        );
        let act2_c = c_ops::qcqp2(&mut r2_c, &a2, &b2, &d2, radius);
        assert_eq!(act2_r, act2_c);
        assert_parity_vec("qcqp2", &r2_r, &r2_c);

        let a3 = [4.0, 0.5, -0.3, 0.5, 3.2, 0.4, -0.3, 0.4, 2.7];
        let b3 = [1.5, -2.1, 0.8];
        let d3 = [1.1, 0.7, 0.9];
        let mut r3_r = [0.0 as Real; 3];
        let mut r3_c = [0.0_f64; 3];
        let act3_r = qcqp3(
            &mut r3_r,
            &a3.map(f64_to_real),
            &b3.map(f64_to_real),
            &d3.map(f64_to_real),
            f64_to_real(radius),
        );
        let act3_c = c_ops::qcqp3(&mut r3_c, &a3, &b3, &d3, radius);
        assert_eq!(act3_r, act3_c);
        assert_parity_vec("qcqp3", &r3_r, &r3_c);

        let raw4 = rng.vec(16);
        let mut a4 = [0.0_f64; 16];
        c_ops::sqr_mat_td(&mut a4, &raw4, None, 4, 4);
        for i in 0..4 {
            a4[i * 5] += 2.0;
        }
        let b4 = [0.9, -1.4, 1.1, -0.7];
        let d4 = [0.9, 1.2, 0.8, 1.0];
        let (mut r4_r, mut r4_c) = ([0.0 as Real; 4], [0.0_f64; 4]);
        let act4_r = qcqp(
            &mut r4_r,
            &to_reals(&a4),
            &b4.map(f64_to_real),
            &d4.map(f64_to_real),
            f64_to_real(radius),
            4,
        )
        .expect("qcqp n=4");
        let act4_c = c_ops::qcqp(&mut r4_c, &a4, &b4, &d4, radius, 4);
        assert_eq!(act4_r, act4_c);
        assert_parity_vec("qcqp(4)", &r4_r, &r4_c);
    }

    // 5. Live `humanoid.xml` tree-sparse inertia LDL (`factor_i`, `factor_m`, `solve_ld`, `solve_m`,
    //    `full_m`, `mul_m`, `mul_m2`), reverse-order sparse Cholesky, tree-sparse LU, and manifold
    //    `integrate_pos` / `differentiate_pos` / `normalize_quat`!
    let humanoid_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("model/humanoid/humanoid.xml");
    let c_model = OracleModel::from_xml_path(&humanoid_path).expect("compile humanoid.xml");
    let rust_model = load_model_mjb(&c_model.to_mjb_bytes().expect("mjb")).expect("load humanoid");
    let mut c_data = c_model.make_data().expect("c make_data");
    let mut rust_data = make_data(&rust_model);

    // Perturb `qpos` into an asymmetric articulated posture, normalize quaternions, and run C `mj_forward`.
    let nq = usize::try_from(rust_model.nq).unwrap();
    assert!(nq > 0);
    let nv = usize::try_from(rust_model.nv).unwrap();
    let n_c = usize::try_from(rust_model.nC).unwrap();
    let n_d = usize::try_from(rust_model.nD).unwrap();

    let mut qpos_c = c_data.get_state(StateSpec::QPOS);
    for (i, slot) in qpos_c.iter_mut().enumerate() {
        *slot += 0.15 * ((i as f64 + 1.0) * 0.7).sin();
    }
    c_model.normalize_quat(&mut qpos_c);
    c_data
        .set_state(StateSpec::QPOS, &qpos_c)
        .expect("set qpos");
    c_data.forward();

    // Extract live `d->M` from C and populate `rust_data.M`.
    let m_c = c_data.extract_sparse_m(nv, n_c, &rust_model.M_rowadr);
    rust_data.M = to_reals(&m_c);

    // Compare `factor_i` + `solve_ld` (`n = 1` and `n = 3`) directly against C `mj_factorI` + `mj_solveLD`.
    let mut qld_c = m_c.clone();
    let mut diaginv_c = vec![0.0_f64; nv];
    let clamped_c = c_ops::factor_i(
        &mut qld_c,
        &mut diaginv_c,
        nv,
        &rust_model.M_rownnz,
        &rust_model.M_rowadr,
        &rust_model.M_colind,
        None,
    );
    assert_eq!(clamped_c, -1);

    let mut qld_r = to_reals(&m_c);
    let mut diaginv_r = vec![0.0 as Real; nv];
    let clamped_r = factor_i(
        &mut qld_r,
        Some(&mut diaginv_r),
        nv,
        &rust_model.M_rownnz,
        &rust_model.M_rowadr,
        &rust_model.M_colind,
        None,
    );
    assert_eq!(clamped_r, None);
    assert_parity_vec("mj_factorI.qLD", &qld_r, &qld_c);
    assert_parity_vec("mj_factorI.qLDiagInv", &diaginv_r, &diaginv_c);

    // Run `factor_m` on `rust_data` and compare `full_m`, `mul_m`, `mul_m2`, and `solve_m` (`n = 1` & `n = 3`).
    factor_m(&rust_model, &mut rust_data);
    assert_parity_vec("factor_m.qLD", &rust_data.qLD, &qld_c);

    let mut dense_m_r = vec![0.0 as Real; nv * nv];
    full_m(&rust_model, &rust_data, &mut dense_m_r);
    let dense_m_c = c_data.full_m(nv);
    assert_parity_vec("mj_fullM", &dense_m_r, &dense_m_c);

    let v1 = rng.vec(nv);
    let v1_r = to_reals(&v1);
    let mut mulm_r = vec![0.0 as Real; nv];
    mul_m(&rust_model, &rust_data, &mut mulm_r, &v1_r);
    assert_parity_vec("mj_mulM", &mulm_r, &c_data.mul_m(&v1));

    let mut mulm2_r = vec![0.0 as Real; nv];
    mul_m2(&rust_model, &rust_data, &mut mulm2_r, &v1_r);
    assert_parity_vec("mj_mulM2", &mulm2_r, &c_data.mul_m2(&v1));

    for n_rhs in [1_usize, 3] {
        let y = rng.vec(nv * n_rhs);
        let y_r = to_reals(&y);
        let mut x_r = vec![0.0 as Real; nv * n_rhs];
        solve_m(&rust_model, &rust_data, &mut x_r, &y_r, n_rhs);
        let x_c = c_data.solve_m(&y, nv, n_rhs);
        assert_parity_vec("mj_solveM", &x_r, &x_c);

        let mut x_ld_r = y_r.clone();
        let mut x_ld_c = y.clone();
        solve_ld(
            &mut x_ld_r,
            &qld_r,
            &diaginv_r,
            nv,
            n_rhs,
            &rust_model.M_rownnz,
            &rust_model.M_rowadr,
            &rust_model.M_colind,
            None,
        );
        c_ops::solve_ld(
            &mut x_ld_c,
            &qld_c,
            &diaginv_c,
            nv,
            n_rhs,
            &rust_model.M_rownnz,
            &rust_model.M_rowadr,
            &rust_model.M_colind,
            None,
        );
        assert_parity_vec("mj_solveLD", &x_ld_r, &x_ld_c);
    }

    // Sparse reverse-Cholesky (`chol_factor_sparse` + `chol_solve_sparse` + `chol_update_sparse`) on `d->M`!
    // Note: tree-sparse lower-triangular `M` is Chordal in reverse elimination order (`n-1 ..= 0`), so it has zero fill-in!
    let mut sp_chol_r = to_reals(&m_c);
    let mut sp_chol_c = m_c.clone();
    let mut sp_rnnz_r = rust_model.M_rownnz.clone();
    let mut sp_rnnz_c = rust_model.M_rownnz.clone();
    let mut sp_cind_r = rust_model.M_colind.clone();
    let mut sp_cind_c = rust_model.M_colind.clone();
    let sp_rank_r = chol_factor_sparse(
        &mut sp_chol_r,
        nv,
        MJ_MINVAL,
        &mut sp_rnnz_r,
        &rust_model.M_rowadr,
        &mut sp_cind_r,
    );
    let sp_rank_c = usize::try_from(c_ops::chol_factor_sparse(
        &mut sp_chol_c,
        nv,
        MJ_MINVAL as f64,
        &mut sp_rnnz_c,
        &rust_model.M_rowadr,
        &mut sp_cind_c,
    ))
    .unwrap();
    assert_eq!(sp_rank_r, nv);
    assert_eq!(sp_rank_r, sp_rank_c);
    assert_parity_vec("chol_factor_sparse", &sp_chol_r, &sp_chol_c);

    let (mut sp_sol_r, mut sp_sol_c) = (vec![0.0 as Real; nv], vec![0.0_f64; nv]);
    chol_solve_sparse(
        &mut sp_sol_r,
        &sp_chol_r,
        &v1_r,
        nv,
        &sp_rnnz_r,
        &rust_model.M_rowadr,
        &sp_cind_r,
    );
    c_ops::chol_solve_sparse(
        &mut sp_sol_c,
        &sp_chol_c,
        &v1,
        nv,
        &sp_rnnz_c,
        &rust_model.M_rowadr,
        &sp_cind_c,
    );
    assert_parity_vec("chol_solve_sparse", &sp_sol_r, &sp_sol_c);

    let x_upd_ind = [0_i32, 2, 5];
    let x_upd_val = [0.15_f64, -0.08, 0.22];
    let mut scratch_r = vec![0.0 as Real; nv];
    let mut scratch_c = vec![0.0_f64; nv];
    let upd_r = chol_update_sparse(
        &mut sp_chol_r,
        &x_upd_val.map(f64_to_real),
        nv,
        true,
        &sp_rnnz_r,
        &rust_model.M_rowadr,
        &sp_cind_r,
        x_upd_ind.len(),
        &x_upd_ind,
        &mut scratch_r,
    );
    let upd_c = usize::try_from(c_ops::chol_update_sparse(
        &mut sp_chol_c,
        &x_upd_val,
        nv,
        true,
        &sp_rnnz_c,
        &rust_model.M_rowadr,
        &sp_cind_c,
        x_upd_ind.len(),
        &x_upd_ind,
        &mut scratch_c,
    ))
    .unwrap();
    assert_eq!(upd_r, upd_c);
    assert_parity_vec("chol_update_sparse", &sp_chol_r, &sp_chol_c);

    // Tree-sparse LU (`factor_lu_sparse` + `solve_lu_sparse`) on `humanoid.xml`'s symmetric `D` pattern:
    // scatter `M` into `D` via `mapM2D`, solve `D * x = v1`, and verify `x` matches `solve_m`!
    let mut d_mat = vec![0.0 as Real; n_d];
    for (dst_slot, &src_idx) in rust_model.mapM2D.iter().enumerate() {
        if src_idx >= 0 {
            d_mat[dst_slot] = rust_data.M[usize::try_from(src_idx).unwrap()];
        }
    }
    let mut lu_scratch = vec![0_i32; nv];
    let lu_clamped = factor_lu_sparse(
        &mut d_mat,
        nv,
        &mut lu_scratch,
        &rust_model.D_rownnz,
        &rust_model.D_rowadr,
        &rust_model.D_colind,
        None,
    )
    .expect("factor_lu_sparse");
    assert_eq!(lu_clamped, None);
    let mut lu_sol = vec![0.0 as Real; nv];
    solve_lu_sparse(
        &mut lu_sol,
        &d_mat,
        &v1_r,
        nv,
        &rust_model.D_rownnz,
        &rust_model.D_rowadr,
        &rust_model.D_diag,
        &rust_model.D_colind,
        None,
    );
    let expected_sol_c = c_data.solve_m(&v1, nv, 1);
    compare_real_slice(
        "solve_lu_sparse_vs_solve_m",
        &lu_sol,
        &to_reals(&expected_sol_c),
        ParityMode::WithinTolerance(mujoco_types::Tolerance::new(1e-12, 1e-12)),
    )
    .expect("tree-sparse LU solution must match LDL solve");

    // Manifold `integrate_pos`, `differentiate_pos`, and `normalize_quat` parity against C!
    let qvel_step = rng.vec(nv);
    let qvel_step_r = to_reals(&qvel_step);
    let mut qpos2_c = qpos_c.clone();
    let mut qpos2_r = to_reals(&qpos_c);
    c_model.integrate_pos(&mut qpos2_c, &qvel_step, 0.015);
    integrate_pos(&rust_model, &mut qpos2_r, &qvel_step_r, f64_to_real(0.015));
    assert_parity_vec("mj_integratePos", &qpos2_r, &qpos2_c);

    let mut diff_c = vec![0.0_f64; nv];
    let mut diff_r = vec![0.0 as Real; nv];
    c_model.differentiate_pos(&mut diff_c, 0.015, &qpos_c, &qpos2_c);
    differentiate_pos(
        &rust_model,
        &mut diff_r,
        f64_to_real(0.015),
        &to_reals(&qpos_c),
        &qpos2_r,
    );
    assert_parity_vec("mj_differentiatePos", &diff_r, &diff_c);

    let mut unnorm_c = qpos2_c;
    unnorm_c[3] *= 1.3;
    let mut unnorm_r = to_reals(&unnorm_c);
    c_model.normalize_quat(&mut unnorm_c);
    normalize_quat(&rust_model, &mut unnorm_r);
    assert_parity_vec("mj_normalizeQuat", &unnorm_r, &unnorm_c);

    // Verify `sym2dense` and `mul_sym_vec_sparse` directly against C `mju_sym2dense` and `mju_mulSymVecSparse`.
    let (mut sym_d_r, mut sym_d_c) = (vec![0.0 as Real; nv * nv], vec![0.0_f64; nv * nv]);
    sym2dense(
        &mut sym_d_r,
        &rust_data.M,
        nv,
        &rust_model.M_rownnz,
        &rust_model.M_rowadr,
        &rust_model.M_colind,
    );
    c_ops::sym2dense(
        &mut sym_d_c,
        &m_c,
        nv,
        &rust_model.M_rownnz,
        &rust_model.M_rowadr,
        &rust_model.M_colind,
    );
    assert_parity_vec("mju_sym2dense", &sym_d_r, &sym_d_c);

    let (mut msv_r, mut msv_c) = (vec![0.0 as Real; nv], vec![0.0_f64; nv]);
    mul_sym_vec_sparse(
        &mut msv_r,
        &rust_data.M,
        &v1_r,
        nv,
        &rust_model.M_rownnz,
        &rust_model.M_rowadr,
        &rust_model.M_colind,
    );
    c_ops::mul_sym_vec_sparse(
        &mut msv_c,
        &m_c,
        &v1,
        nv,
        &rust_model.M_rownnz,
        &rust_model.M_rowadr,
        &rust_model.M_colind,
    );
    assert_parity_vec("mju_mulSymVecSparse", &msv_r, &msv_c);

    // Also smoke-check `apply_ft` out-of-bounds error handling.
    let mut qfrc = vec![0.0 as Real; nv];
    assert!(
        apply_ft(
            &rust_model,
            &rust_data,
            Some(&[1.0, 2.0, 3.0]),
            None,
            &[0.0, 0.0, 0.0],
            999,
            &mut qfrc,
        )
        .is_err()
    );
}

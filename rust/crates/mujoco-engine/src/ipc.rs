// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Barrier-free augmented-Lagrangian deformable `IPC` contact solver (`mj_ipc`,
//! `mj_ipcCountDistinct`; `src/engine/engine_ipc.h` and `src/engine/engine_ipc.c` port).
//!
//! Implements MuJoCo 4.1.1's discrete-integrator `IPC` contact mode (`EnableFlags::IPC`),
//! minimizing the incremental potential over deformable flexes (`1D` circular `DER` rods, `2D`
//! shells, and interpolated `2D`/`3D` lattices/cages) and appended articulated trees with a
//! per-pair augmented-Lagrangian multiplier, persistent active set, lagged Coulomb friction in the
//! effective metric, `C^1` piecewise-quadratic `RCC` adhesion, and conservative-advancement `CCD`.

#![forbid(unsafe_code)]
#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use core::cmp::Ordering;
use core::mem::{align_of, size_of};

use mujoco_types::{
    Arena, ConstraintState, ConstraintType, DisableFlags, GeomType, JointType, MJ_MINVAL, MJ_NIMP,
    MJ_NISLAND, MJ_NREF, MjData, MjModel, MjSize, ObjType, Real, TimerType, WarningType,
    f64_to_real, i32_to_real,
};

use crate::collision::continuous::candidates_topo_into;
use crate::collision::{
    FlexPair, FlexPairType, advance, cand_topo_init, geom_edges, geom_verts, ipc_owns_flex_flex,
    pair_band, pair_gap, pair_verts, standoff,
};
use crate::constraint::constraint_update;
use crate::contact_param::contact_param;
use crate::core_util::{
    MJ_MAX_FLEX_INTERP_W, MJ_SHELL_BEND_SIZE, body_chain, flex_body_simple, flex_cage_edge_num,
    flex_cage_elem_num, flex_has_stiffness, flex_interp_nodes, flex_interp_vert, flex_node_pos,
    flex_vert_weights, is_sparse, is_zero, jac_sparse, model_disabled, mul_jac_vec,
    rod_edge_twist_jnt, rod_has_twist, rod_vert_elem, warning,
};
use crate::derivative::{
    MJ_FLEXCONTACT_OMEGA2, flex_contact_friction, flex_contact_residual, flex_interp_processed,
    flex_vert_mass,
};
use crate::flex_util::{
    FlexCageTopoScratch, dihedral_angle_grad, flex_cage_edge_len0, flex_cage_hessian,
    flex_cage_topo_model_into, shell_bend_patch,
};
use crate::forward::{commit, fwd_constraint};
use crate::math::{
    add, add_to, add_to_scl, add_to3, copy, dot, dot3, mju_max, mju_min, mul_mat_t_vec3,
    mul_mat_vec3, norm3, normalize3, sub, sub_from, sub3, zero, zero3,
};
use crate::metric::{eff_con_k_reserve_stack, eff_mul_add, eff_solve};
use crate::scratch::{SLOT_IPC, reuse_cap, reuse_fill, reuse_slice, reuse_zero, with_slot};
use crate::sensor::sensor_acc;
use crate::smooth::{com_pos, kinematics, solve_m};
use crate::spatial::{cross, try_make_frame};
use crate::support::{integrate_pos, mul_m};

// ------------------------------ Solver tuning constants ------------------------------

/// Maximum number of free vertex triples in one contact pair (`1 + 3` or `2 + 2`, `IPC_NPT`).
const IPC_NPT: usize = 8;

/// Drop a never-engaged pair after this many quiet outer updates (`IPC_ASET_AGE`).
const IPC_ASET_AGE: i32 = 25;

/// Drop a previously engaged pair after this many quiet outer updates (`IPC_EVICT`).
const IPC_EVICT: i32 = 44;

/// Stiffness decay factor per quiet outer update (`IPC_DECAY`).
const IPC_DECAY: Real = f64_to_real(0.9);

/// Minimum `CCD` step fraction required to advance `xfree` (`IPC_ALPHA_LB`).
const IPC_ALPHA_LB: Real = f64_to_real(1e-6);

/// Maximum consecutive outer iterations without a feasible advance before stalling (`IPC_STALL_MAX`).
const IPC_STALL_MAX: i32 = 64;

/// Maximum consecutive `1D` admission holds before advancing anyway (`IPC_HOLD_MAX`).
const IPC_HOLD_MAX: i32 = 16;

/// Round-off guard on the working set's residual admission test in meters (`IPC_WS_TOL`).
const IPC_WS_TOL: Real = f64_to_real(1e-8);

/// Relative standoff slack within which a pair still contributes Coulomb friction (`IPC_FRIC_REST`).
const IPC_FRIC_REST: Real = f64_to_real(0.1);

/// Peak-force separation fraction `d_p / d_a` for `RCC` adhesion (`IPC_ADH_PEAK`).
const IPC_ADH_PEAK: Real = f64_to_real(0.25);

/// Minimum normal alignment cosine for a one-sided sticky `2D` face (`IPC_ADH_SIDE_COS`).
const IPC_ADH_SIDE_COS: Real = f64_to_real(0.2);

/// Minimum absolute normal alignment cosine for face-to-face self-adhesion (`IPC_ADH_SELF_COS`).
const IPC_ADH_SELF_COS: Real = f64_to_real(0.5);

/// Outer iteration cap after `beta == 1` when active adhesion is present (`IPC_ADH_OUTER_CAP`).
const IPC_ADH_OUTER_CAP: usize = 64;

/// Timestep-invariant elastic stiffness floor multiplier for interpolated `IPC` nodes (`IPC_ELASTIC_MU_SCALE`).
const IPC_ELASTIC_MU_SCALE: Real = f64_to_real(20.0);

/// Maximum rest gap standoff between `2D` midsurfaces in meters (`IPC_DELTACAP`).
const IPC_DELTACAP: Real = f64_to_real(1e-3);

/// Base broad-phase detection band in meters (`IPC_GHAT = 3 * IPC_DELTACAP`).
const IPC_GHAT: Real = 3.0 * IPC_DELTACAP;

/// Velocity step convergence threshold in `m/s` (`IPC_VEL_TOL`).
const IPC_VEL_TOL: Real = f64_to_real(0.05);

/// Unbounded distance cutoff passed to `pair_gap` during linearization (`1e30`).
const PAIR_GAP_INF: Real = f64_to_real(1e30);

// ------------------------------ Index, slice & stack-accounting helpers ------------------------------

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn adr_or_zero(adr: i32) -> usize {
    usize::try_from(adr).unwrap_or(0)
}

#[inline]
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
const fn to_i32(i: usize) -> i32 {
    i as i32
}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn i32_as_u32(x: i32) -> u32 {
    x as u32
}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn i32_as_u64(x: i32) -> u64 {
    x as u64
}

#[inline]
const fn slice3(buf: &[Real], base: usize) -> [Real; 3] {
    [buf[base], buf[base + 1], buf[base + 2]]
}

#[inline]
const fn slice9(buf: &[Real], base: usize) -> [Real; 9] {
    [
        buf[base],
        buf[base + 1],
        buf[base + 2],
        buf[base + 3],
        buf[base + 4],
        buf[base + 5],
        buf[base + 6],
        buf[base + 7],
        buf[base + 8],
    ]
}

/// Account for a scratch-stack allocation of `count * size_of::<T>()` bytes on `arena` (`mjSTACKALLOC`).
///
/// Zero-sized requests are no-ops, matching `engine_memory.c:stackalloc`.
#[inline]
fn stack_alloc_typed<T>(arena: &mut Arena, count: usize) {
    let bytes = count.saturating_mul(size_of::<T>());
    if bytes > 0 {
        let _ = arena.alloc_stack(bytes, align_of::<T>());
    }
}

/// Maximum element count permitted for `Real`-strided solver buffers (`min(INT_MAX, SIZE_MAX / sizeof(mjtNum))`).
#[inline]
const fn max_num_elems() -> u64 {
    let int_max = i32::MAX as u64;
    let size_lim = (usize::MAX / size_of::<Real>()) as u64;
    if int_max < size_lim {
        int_max
    } else {
        size_lim
    }
}

// ------------------------------ 1D standoff & active-set pair layout ------------------------------

/// Return `true` when `IPC` point `v` belongs to a `dim == 1` flex (`ipc_vertIs1d`).
#[inline]
fn vert_is_1d(model: &MjModel, pt2flex: &[i32], flist: &[i32], v: usize) -> bool {
    model.flex_dim[idx(flist[idx(pt2flex[v])])] == 1
}

/// Return `true` when any flex participant of `pair` belongs to a `dim == 1` flex (`ipc_pairHas1d`).
#[inline]
fn pair_has_1d(model: &MjModel, pt2flex: &[i32], flist: &[i32], pair: &FlexPair) -> bool {
    let mut vv = [0_i32; 4];
    let nvv = pair_verts(&mut vv, pair);
    for &vi in &vv[..nvv] {
        if vert_is_1d(model, pt2flex, flist, idx(vi)) {
            return true;
        }
    }
    false
}

/// Per-pair rest standoff for a pair already known to involve a `dim == 1` flex (`ipc_pairStandoff1d`).
fn pair_standoff_1d(
    model: &MjModel,
    pt2flex: &[i32],
    flist: &[i32],
    pair: &FlexPair,
    rad: &[Real],
) -> Real {
    if matches!(
        pair.pair_type,
        FlexPairType::FlexEdgeEdge | FlexPairType::FlexVertTri
    ) {
        let v1 = idx(pair.idx[0]);
        let v2 = if pair.pair_type == FlexPairType::FlexVertTri {
            idx(pair.idx[1])
        } else {
            idx(pair.idx[2])
        };
        let r1 = if vert_is_1d(model, pt2flex, flist, v1) {
            rad[v1]
        } else {
            standoff(rad[v1], IPC_DELTACAP)
        };
        let r2 = if vert_is_1d(model, pt2flex, flist, v2) {
            rad[v2]
        } else {
            standoff(rad[v2], IPC_DELTACAP)
        };
        return r1 + r2;
    }
    let mut vv = [0_i32; 4];
    let _ = pair_verts(&mut vv, pair);
    rad[idx(vv[0])]
}

/// Per-pair rest standoff between midsurfaces or centerlines (`ipc_pairStandoff`).
#[inline]
fn pair_standoff(
    model: &MjModel,
    pt2flex: &[i32],
    flist1d: Option<&[i32]>,
    pair: &FlexPair,
    rad: &[Real],
    ghat: Real,
) -> Real {
    if let Some(flist) = flist1d
        && pair_has_1d(model, pt2flex, flist, pair)
    {
        return pair_standoff_1d(model, pt2flex, flist, pair, rad);
    }
    standoff(pair_band(pair, rad, ghat), IPC_DELTACAP)
}

/// Solver-side `IPC` contact pair mirroring C `ipcCon` byte-for-byte (`128` B in `f64`, `80` B in `f32`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IpcCon {
    /// Leading geometric feature-pair identity (`type`, `idx[4]`, `gi == g`).
    pair: FlexPair,
    /// Augmented-Lagrangian multiplier (`lam`).
    lam: Real,
    /// Cached `AL` penalty stiffness (`mu`).
    mu: Real,
    /// Cached rest standoff (`delta`).
    delta: Real,
    /// Linearized gap at `xfree` (`ld0`).
    ld0: Real,
    /// Linearized unit gap normal at `xfree` (`ln`).
    ln: [Real; 3],
    /// Linearized barycentric / segment contact weights at `xfree` (`lcw`).
    lcw: [Real; 4],
    /// Number of active flex vertices in `con_verts` (`lniv`).
    lniv: i32,
    /// Active-set aging counter (`cnt`).
    cnt: i32,
    /// `-1` when live, else canonical representative index in `aset` (`dup_rep`).
    dup_rep: i32,
}

impl IpcCon {
    #[inline]
    const fn from_pair(pair: FlexPair) -> Self {
        Self {
            pair,
            lam: 0.0,
            mu: 0.0,
            delta: 0.0,
            ld0: 0.0,
            ln: [0.0; 3],
            lcw: [0.0; 4],
            lniv: 0,
            cnt: 0,
            dup_rep: 0,
        }
    }
}

// ------------------------------ Reusable per-subsystem scratch buffers ------------------------------

#[derive(Default)]
struct MergeActiveSetScratch {
    mkey: Vec<u64>,
    mtab: Vec<i32>,
    rem: Vec<Real>,
    nnew: Vec<i32>,
    amerge: Vec<IpcCon>,
}

#[derive(Default)]
struct CountDistinctScratch {
    cadmit: Vec<i32>,
    pal: Vec<Real>,
    conage: Vec<i32>,
    pt2vg: Vec<i32>,
}

#[derive(Default)]
struct SeamDedupScratch {
    key_v: Vec<i32>,
    key_w: Vec<Real>,
    key_n: Vec<i32>,
    key_g: Vec<i32>,
    key_f: Vec<i32>,
    key_sgn: Vec<Real>,
    htab: Vec<i32>,
    next: Vec<i32>,
}

#[derive(Default)]
struct ElasticMassScratch {
    cage_topo: FlexCageTopoScratch,
    rest: Vec<Real>,
    diag: Vec<Real>,
    off: Vec<Real>,
    grads: Vec<Real>,
    valid: Vec<bool>,
}

#[derive(Default)]
struct AreaMassScratch {
    vact: Vec<bool>,
    vseen: Vec<bool>,
    seenlist: Vec<usize>,
    wnn: Vec<usize>,
    wnode: Vec<i32>,
    wval: Vec<Real>,
}

#[derive(Default)]
struct EfcPublishScratch {
    efc_type: Vec<i32>,
    efc_id: Vec<i32>,
    rownnz: Vec<i32>,
    rowadr: Vec<i32>,
    rowsuper: Vec<i32>,
    colind: Vec<i32>,
    state: Vec<i32>,
    j_mat: Vec<Real>,
    d_arr: Vec<Real>,
    r_arr: Vec<Real>,
    floss: Vec<Real>,
    aref: Vec<Real>,
    force: Vec<Real>,
    b_arr: Vec<Real>,
}

#[derive(Default)]
struct MeritScratch {
    qacc: Vec<Real>,
    da: Vec<Real>,
    mda: Vec<Real>,
    jar: Vec<Real>,
}

#[derive(Default)]
struct SeedLambdaScratch {
    eng: Vec<bool>,
    rem: Vec<Real>,
    wsum: Vec<Real>,
}

#[derive(Default)]
struct FrictionScratch {
    rest: Vec<bool>,
    mu: Vec<Real>,
    fn_eff: Vec<Real>,
}

#[derive(Default)]
struct IpcScratch {
    lam_gcnt: Vec<i32>,
    merge: MergeActiveSetScratch,
    count_distinct: CountDistinctScratch,
    seam: SeamDedupScratch,
    elastic_mass: ElasticMassScratch,
    area_mass: AreaMassScratch,
    efc_pub: EfcPublishScratch,
    merit: MeritScratch,
    adh_best_c: Vec<i32>,
    seed_lam: SeedLambdaScratch,
    fric: FrictionScratch,
    flist: Vec<i32>,
    fxadr: Vec<i32>,
    pt2vg: Vec<i32>,
    pt2flex: Vec<i32>,
    isflexvert: Vec<bool>,
    dofadr: Vec<i32>,
    fidx: Vec<i32>,
    mass: Vec<Real>,
    rad: Vec<Real>,
    pbody: Vec<i32>,
    nvertbody: Vec<i32>,
    nnodebody: Vec<i32>,
    nemass: Vec<Real>,
    interp: IpcInterp,
    isartictree: Vec<bool>,
    atid: Vec<usize>,
    own: Vec<bool>,
    isflexdof: Vec<bool>,
    pjnv: Vec<i32>,
    pjadr: Vec<i32>,
    apinned: Vec<bool>,
    chain: Vec<i32>,
    npin: Vec<i32>,
    pjdof: Vec<i32>,
    pjac: Vec<Real>,
    pvel: Vec<Real>,
    gv: Vec<Real>,
    ge: Vec<Real>,
    gvgeom: Vec<i32>,
    gegeom: Vec<i32>,
    w: Vec<Real>,
    wfree: Vec<Real>,
    wtil: Vec<Real>,
    wn: Vec<Real>,
    wprop: Vec<Real>,
    ddw: Vec<Real>,
    wtmp: Vec<Real>,
    qn_a: Vec<Real>,
    x: Vec<Real>,
    xfree: Vec<Real>,
    xtil: Vec<Real>,
    xold: Vec<Real>,
    xn: Vec<Real>,
    xprop: Vec<Real>,
    dxp: Vec<Real>,
    qfrc_rows: Vec<Real>,
    ageload: Vec<bool>,
    crad_adh: Vec<Real>,
    adh: IpcAdh,
    aset: Vec<IpcCon>,
    efm_c_saved: Vec<Real>,
    qacc_smooth_saved: Vec<Real>,
    adh_fmax: Vec<Real>,
    adh_da: Vec<Real>,
    qfrc_eff: Vec<Real>,
    efm_c_base: Vec<Real>,
    qfrc_smooth_base: Vec<Real>,
    qacc_smooth_base: Vec<Real>,
    tcol: Vec<i32>,
    tval: Vec<Real>,
    qfrc_soft: Vec<Real>,
    esnpt: Vec<i32>,
    esbase: Vec<i32>,
    esw: Vec<Real>,
    es_d: Vec<Real>,
    esref: Vec<Real>,
    esxadr: Vec<i32>,
    esxnum: Vec<i32>,
    esxdof: Vec<i32>,
    esxval: Vec<Real>,
    inws: Vec<bool>,
    inws_adh: Vec<bool>,
    ws_entry: Vec<Real>,
    cgap: Vec<Real>,
    toi: Vec<Real>,
    appr: Vec<i32>,
    actc: Vec<i32>,
    vmin: Vec<Real>,
    qend: Vec<Real>,
    vend: Vec<Real>,
    aeff: Vec<Real>,
    act_dot: Vec<Real>,
    cand_pairs: Vec<FlexPair>,
}

/// Involved flex vertex slice of `con` (`idx[1..]` for `GeomCornerTri..=GeomCornerEdge`, else `idx[0..]`; `ipc_conVerts`).
#[inline]
fn con_verts(con: &IpcCon) -> &[i32] {
    if (con.pair.pair_type as i32) >= (FlexPairType::GeomCornerTri as i32) {
        &con.pair.idx[1..]
    } else {
        &con.pair.idx[..]
    }
}

/// Per-pair `AL` penalty stiffness `MJ_FLEXCONTACT_OMEGA2 * min_v(mass[v])` (`ipc_muPair`).
fn mu_pair(con: &IpcCon, mass: &[Real]) -> Real {
    let mut vv = [0_i32; 4];
    let nvv = pair_verts(&mut vv, &con.pair);
    let mut mmin = f64_to_real(1e30);
    for &vi in &vv[..nvv] {
        let mv = mass[idx(vi)];
        if mv > 0.0 && mv < mmin {
            mmin = mv;
        }
    }
    if mmin >= f64_to_real(1e29) {
        mmin = f64_to_real(1e-9);
    }
    MJ_FLEXCONTACT_OMEGA2 * mmin
}

/// Populate cached `delta` and `mu` on newly inserted pairs (`mu == 0`; `ipc_initPairParams`).
#[allow(clippy::float_cmp)]
fn init_pair_params(
    model: &MjModel,
    aset: &mut [IpcCon],
    mass: &[Real],
    rad: &[Real],
    ghat: Real,
    pt2flex: &[i32],
    flist1d: Option<&[i32]>,
) {
    for con in aset.iter_mut() {
        if con.mu == 0.0 {
            con.delta = pair_standoff(model, pt2flex, flist1d, &con.pair, rad, ghat);
            con.mu = mu_pair(con, mass);
        }
    }
}

/// Map active-set counter `cnt` to `IPC_DECAY` exponent (`ipc_cntExp`).
#[inline]
const fn cnt_exp(cnt: i32) -> i32 {
    if cnt >= 0 {
        cnt
    } else if -cnt - 6 > 0 {
        -cnt - 6
    } else {
        0
    }
}

#[inline]
#[allow(clippy::manual_swap)]
const fn sort2_arr(arr: &mut [i32; 4], i: usize, j: usize) {
    if arr[i] > arr[j] {
        let tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

/// Canonicalize `con.idx` within each feature role (`ipc_canonIdx`).
#[inline]
const fn canon_idx(con: &FlexPair) -> [i32; 4] {
    let mut id = con.idx;
    match con.pair_type {
        FlexPairType::FlexVertTri | FlexPairType::GeomCornerTri => {
            sort2_arr(&mut id, 1, 2);
            sort2_arr(&mut id, 2, 3);
            sort2_arr(&mut id, 1, 2);
        }
        FlexPairType::FlexEdgeEdge => {
            sort2_arr(&mut id, 0, 1);
            sort2_arr(&mut id, 2, 3);
            if id[0] > id[2] || (id[0] == id[2] && id[1] > id[3]) {
                let (t0, t1) = (id[0], id[1]);
                id[0] = id[2];
                id[1] = id[3];
                id[2] = t0;
                id[3] = t1;
            }
        }
        FlexPairType::FlexVertGeom => {
            id[1] = 0;
            id[2] = 0;
            id[3] = 0;
        }
        FlexPairType::GeomEdgeEdge | FlexPairType::GeomCornerEdge => {
            sort2_arr(&mut id, 1, 2);
            id[3] = 0;
        }
    }
    id
}

/// Per-pair hash over `(type, geom, canonical_idx)` (`ipc_pairHash`).
#[inline]
const fn pair_hash(con: &FlexPair) -> u64 {
    let id = canon_idx(con);
    let mut hh = (con.pair_type as u64)
        .wrapping_mul(1_000_003_u64)
        .wrapping_add(i32_as_u64(con.g.wrapping_add(1)));
    let mut k = 0;
    while k < 4 {
        hh = hh
            .wrapping_mul(1_000_003_u64)
            .wrapping_add(i32_as_u64(id[k].wrapping_add(1)));
        k += 1;
    }
    hh
}

/// Pair identity test over `(type, geom, canonical_idx)` (`ipc_pairEqual`).
#[inline]
fn pair_equal(a: &FlexPair, b: &FlexPair) -> bool {
    if a.pair_type != b.pair_type || a.g != b.g {
        return false;
    }
    canon_idx(a) == canon_idx(b)
}

// ------------------------------ Age, multiplier update & active-set merge ------------------------------

/// Minimum per-vertex contact age over `con`'s vertices, or `0` if empty (`ipc_conAge`).
fn con_age(con: &IpcCon, age: &[i32], pt2vg: &[i32]) -> i32 {
    let mut vv = [0_i32; 4];
    let nvv = pair_verts(&mut vv, &con.pair);
    let mut a = i32::MAX;
    for &vi in &vv[..nvv] {
        let g = age[idx(pt2vg[idx(vi)])];
        if g < a {
            a = g;
        }
    }
    if a == i32::MAX { 0 } else { a }
}

/// Advance per-vertex contact ages one outer step (`ipc_ageStep`).
fn age_step(age: &mut [i32], aset: &[IpcCon], pt2vg: &[i32], npt: usize, loaded: &mut [bool]) {
    loaded[..npt].fill(false);
    for con in aset {
        if con.lam <= 0.0 {
            continue;
        }
        let mut vv = [0_i32; 4];
        let nvv = pair_verts(&mut vv, &con.pair);
        for &vi in &vv[..nvv] {
            loaded[idx(vi)] = true;
        }
    }
    for i in 0..npt {
        let g = idx(pt2vg[i]);
        if loaded[i] {
            age[g] = if age[g] == 0 || age[g] > 5 { 0 } else { -1 };
        } else {
            age[g] += if age[g] >= 0 { 1 } else { -1 };
        }
    }
}

/// Update `AL` multipliers and counters at iterate `x`, sinking loads into `pal` (`ipc_flexLamUpdate`).
#[allow(clippy::float_cmp)]
fn flex_lam_update(
    data: &mut MjData,
    x: &[Real],
    xfree: &[Real],
    cand: &mut [IpcCon],
    pt2vg: &[i32],
    npt: usize,
    adh_fmax: Option<&[Real]>,
    adh_da: Option<&[Real]>,
    gcnt_buf: &mut Vec<i32>,
) {
    let ncand = cand.len();
    let mut has_dup = false;
    for c in 0..ncand {
        let con = &mut cand[c];
        if con.dup_rep >= 0 {
            con.lam = 0.0;
            has_dup = true;
            continue;
        }
        let lam0 = con.lam;
        let mut craw = con.ld0 - con.delta;
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let v = idx(liv[p]);
            for k in 0..3 {
                craw += con.lcw[p] * con.ln[k] * (x[3 * v + k] - xfree[3 * v + k]);
            }
        }
        if lam0 == 0.0 && craw > 0.0 {
            if let (Some(fmax), Some(da)) = (adh_fmax, adh_da)
                && fmax[c] > 0.0
                && craw < da[c]
            {
                con.cnt = 0;
            } else {
                con.cnt += if con.cnt >= 0 { 1 } else { -1 };
            }
            continue;
        }
        let mu = con.mu;
        let wall = if lam0 == 0.0 { 0.0 } else { lam0 / mu };
        if craw - wall > 0.0 {
            con.lam = 0.0;
            con.cnt += if con.cnt >= 0 { 1 } else { -1 };
        } else {
            con.lam = lam0 - craw * mu;
            con.cnt = if con.cnt == 0 || con.cnt > 5 { 0 } else { -1 };
        }
    }

    for &vg in &pt2vg[..npt] {
        data.flexvert_lambda[idx(vg)] = 0.0;
    }
    for con in cand.iter() {
        if con.lam <= 0.0 {
            continue;
        }
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let vg = idx(pt2vg[idx(liv[p])]);
            data.flexvert_lambda[vg] += con.lam * con.lcw[p].abs();
        }
    }

    if let (Some(fmax_arr), Some(da_arr)) = (adh_fmax, adh_da) {
        for c in 0..ncand {
            let fmax_c = fmax_arr[c];
            let da_c = da_arr[c];
            if fmax_c <= 0.0 || da_c <= 0.0 {
                continue;
            }
            let con = &cand[c];
            if con.dup_rep >= 0 || con.lam > 0.0 {
                continue;
            }
            let mut s = con.ld0 - con.delta;
            let lniv = idx(con.lniv);
            let liv = con_verts(con);
            for p in 0..lniv {
                let v = idx(liv[p]);
                for k in 0..3 {
                    s += con.lcw[p] * con.ln[k] * (x[3 * v + k] - xfree[3 * v + k]);
                }
            }
            if s >= da_c {
                continue;
            }
            let dp = IPC_ADH_PEAK * da_c;
            if dp <= MJ_MINVAL || da_c - dp <= MJ_MINVAL {
                continue;
            }
            let fadh = if s <= 0.0 {
                MJ_MINVAL
            } else if s <= dp {
                fmax_c * (s / dp)
            } else {
                fmax_c * (da_c - s) / (da_c - dp)
            };
            if fadh <= 0.0 {
                continue;
            }
            for p in 0..lniv {
                let vg = idx(pt2vg[idx(liv[p])]);
                if data.flexvert_lambda[vg] <= 0.0 {
                    data.flexvert_lambda[vg] -= fadh * con.lcw[p].abs();
                }
            }
        }
    }

    if has_dup {
        let mark = data.arena.mark_stack();
        stack_alloc_typed::<i32>(&mut data.arena, ncand);
        reuse_fill(gcnt_buf, ncand, 1_i32);
        let gcnt = gcnt_buf.as_mut_slice();
        for con in cand.iter() {
            if con.dup_rep >= 0 {
                gcnt[idx(con.dup_rep)] += 1;
            }
        }
        for c in 0..ncand {
            if gcnt[c] > 1 && cand[c].lam > 0.0 {
                cand[c].lam /= i32_to_real(gcnt[c]);
            }
        }
        for c in 0..ncand {
            let r = cand[c].dup_rep;
            if r >= 0 {
                let ru = idx(r);
                let rep_lam = cand[ru].lam;
                let rep_cnt = cand[ru].cnt;
                cand[c].lam = if rep_lam > 0.0 { rep_lam } else { 0.0 };
                cand[c].cnt = rep_cnt;
                cand[c].dup_rep = -1;
            }
        }
        let _ = data.arena.free_stack(mark);
    }
}

/// Merge admitted candidates `cand` into persistent active set `aset`, accounting for `sizeof(ipcCon)`
/// bytes on `data.arena` and raising [`WarningType::ContactFull`] on arena exhaustion (`ipc_mergeActiveSet`).
fn merge_active_set(
    data: &mut MjData,
    aset: &mut Vec<IpcCon>,
    cand: &[FlexPair],
    cadmit: &mut [i32],
    pal: &[Real],
    conage: &[i32],
    pt2vg: &[i32],
    npt: usize,
    sc: &mut MergeActiveSetScratch,
) {
    let mut bound = aset.len();
    for &adm in cadmit.iter().take(cand.len()) {
        if adm != 0 {
            bound += 1;
        }
    }

    if bound > 0
        && data
            .arena
            .alloc_arena(bound * size_of::<IpcCon>(), align_of::<IpcCon>())
            .is_err()
    {
        let mut nm = 0_usize;
        for c in 0..aset.len() {
            if (aset[c].lam <= 0.0 && aset[c].cnt < -IPC_EVICT) || aset[c].cnt > IPC_ASET_AGE {
                continue;
            }
            aset[nm] = aset[c];
            nm += 1;
        }
        aset.truncate(nm);
        warning(data, WarningType::ContactFull, to_i32(bound));
        return;
    }

    let mut cap = 1_usize;
    while cap < 2 * bound + 16 {
        cap <<= 1;
    }
    let mark = data.arena.mark_stack();
    stack_alloc_typed::<u64>(&mut data.arena, cap);
    stack_alloc_typed::<i32>(&mut data.arena, cap);
    stack_alloc_typed::<Real>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, npt.max(1));

    reuse_zero(&mut sc.mkey, cap);
    reuse_zero(&mut sc.mtab, cap);
    reuse_zero(&mut sc.rem, npt.max(1));
    reuse_zero(&mut sc.nnew, npt.max(1));
    let mkey = &mut sc.mkey;
    let mtab = &mut sc.mtab;
    let rem = &mut sc.rem;
    let nnew = &mut sc.nnew;
    for v in 0..npt {
        let lv = pal[idx(pt2vg[v])];
        rem[v] = if lv > 0.0 { lv } else { 0.0 };
    }
    let mask = cap - 1;
    reuse_cap(&mut sc.amerge, bound);
    let amerge = &mut sc.amerge;

    // 1) Keep existing pairs that have not aged out.
    for (c, old_c) in aset.iter().enumerate() {
        let evict = (old_c.lam <= 0.0 && old_c.cnt < -IPC_EVICT) || old_c.cnt > IPC_ASET_AGE;
        let key = pair_hash(&old_c.pair);
        #[allow(clippy::cast_possible_truncation)]
        let mut h = (key as usize) & mask;
        while mtab[h] != 0 {
            let p = if mtab[h] > 0 {
                &amerge[idx(mtab[h] - 1)].pair
            } else {
                &aset[idx(-mtab[h] - 1)].pair
            };
            if mkey[h] == key && pair_equal(p, &old_c.pair) {
                break;
            }
            h = (h + 1) & mask;
        }
        if mtab[h] > 0 {
            continue;
        }
        if evict {
            if mtab[h] == 0 {
                mkey[h] = key;
                mtab[h] = -(to_i32(c) + 1);
            }
            continue;
        }
        mkey[h] = key;
        amerge.push(*old_c);
        mtab[h] = to_i32(amerge.len());
        if old_c.lam > 0.0 {
            let lniv = idx(old_c.lniv);
            let liv = con_verts(old_c);
            for p in 0..lniv {
                let v = idx(liv[p]);
                rem[v] = mju_max(0.0, rem[v] - old_c.lam * old_c.lcw[p].abs());
            }
        }
    }

    let nkeep = amerge.len();

    // 2) Add newly admitted broad-phase candidates not already present.
    for (c, cand_c) in cand.iter().enumerate() {
        if cadmit[c] == 0 {
            continue;
        }
        let key = pair_hash(cand_c);
        #[allow(clippy::cast_possible_truncation)]
        let mut h = (key as usize) & mask;
        while mtab[h] != 0 {
            let p = if mtab[h] > 0 {
                &amerge[idx(mtab[h] - 1)].pair
            } else {
                &aset[idx(-mtab[h] - 1)].pair
            };
            if mkey[h] == key && pair_equal(p, cand_c) {
                break;
            }
            h = (h + 1) & mask;
        }
        if mtab[h] > 0 {
            continue;
        }
        let was_evicted = mtab[h] < 0;
        let mut con = IpcCon::from_pair(*cand_c);
        let mut vv = [0_i32; 4];
        let nvv = pair_verts(&mut vv, &con.pair);
        for &vi in &vv[..nvv] {
            nnew[idx(vi)] += 1;
        }
        con.cnt = con_age(&con, conage, pt2vg);
        mkey[h] = key;
        amerge.push(con);
        mtab[h] = to_i32(amerge.len());
        if !was_evicted {
            cadmit[c] |= 4;
        }
    }

    for con in &mut amerge[nkeep..] {
        let mut vv = [0_i32; 4];
        let nvv = pair_verts(&mut vv, &con.pair);
        let mut s: Real = 0.0;
        for &vi in &vv[..nvv] {
            let v = idx(vi);
            let sv = if nnew[v] > 0 {
                rem[v] / i32_to_real(nnew[v])
            } else {
                0.0
            };
            if sv > s {
                s = sv;
            }
        }
        con.lam = s;
    }

    core::mem::swap(aset, amerge);
    let _ = data.arena.free_stack(mark);
}

/// Count distinct canonical contact pairs across `cand` and an optional `old` active set,
/// allocating the merged `ipcCon` table on `data.arena` (`mj_ipcCountDistinct`).
///
/// Mirrors C's arena and scratch-stack byte accounting: if `data.arena` lacks capacity for the
/// merged table, [`WarningType::ContactFull`] is recorded and the unmerged `old` pair count is
/// returned.
pub fn ipc_count_distinct(data: &mut MjData, cand: &[FlexPair], old: Option<&[FlexPair]>) -> usize {
    let old_slice = old.unwrap_or(&[]);
    let mut npt = 1_usize;
    for pair in cand {
        let mut vv = [0_i32; 4];
        let nvv = pair_verts(&mut vv, pair);
        for &vi in &vv[..nvv] {
            if vi >= 0 && idx(vi) >= npt {
                npt = idx(vi) + 1;
            }
        }
    }
    for pair in old_slice {
        let mut vv = [0_i32; 4];
        let nvv = pair_verts(&mut vv, pair);
        for &vi in &vv[..nvv] {
            if vi >= 0 && idx(vi) >= npt {
                npt = idx(vi) + 1;
            }
        }
    }

    let ncand = cand.len();
    let nold = old_slice.len();
    with_slot::<IpcScratch, _>(data, SLOT_IPC, |data, sc| {
        let mark = data.arena.mark_stack();
        stack_alloc_typed::<i32>(&mut data.arena, ncand);
        stack_alloc_typed::<Real>(&mut data.arena, npt);
        stack_alloc_typed::<i32>(&mut data.arena, npt);
        stack_alloc_typed::<i32>(&mut data.arena, npt);

        let cd = &mut sc.count_distinct;
        reuse_fill(&mut cd.cadmit, ncand, 1_i32);
        reuse_zero(&mut cd.pal, npt);
        reuse_zero(&mut cd.conage, npt);
        reuse_zero(&mut cd.pt2vg, npt);
        for (p, slot) in cd.pt2vg.iter_mut().enumerate() {
            *slot = to_i32(p);
        }

        reuse_cap(&mut sc.aset, nold);
        if old.is_some() && nold > 0 {
            stack_alloc_typed::<IpcCon>(&mut data.arena, nold);
            for &old_pair in old_slice {
                sc.aset.push(IpcCon::from_pair(old_pair));
            }
        }

        merge_active_set(
            data,
            &mut sc.aset,
            cand,
            &mut cd.cadmit,
            &cd.pal,
            &cd.conage,
            &cd.pt2vg,
            npt,
            &mut sc.merge,
        );
        let _ = data.arena.free_stack(mark);
        sc.aset.len()
    })
}

// ------------------------------ Merit terms & seam deduplication ------------------------------

/// Gauss kinetic/metric cost `0.5 * h^2 * (a - a*)' * M_eff * (a - a*)` (`ipc_gaussCost`).
fn gauss_cost(
    model: &MjModel,
    data: &mut MjData,
    qacc: &[Real],
    h: Real,
    da: &mut Vec<Real>,
    mda: &mut Vec<Real>,
) -> Real {
    let nv = mjsize_usize(model.nv);
    let mark = data.arena.mark_stack();
    stack_alloc_typed::<Real>(&mut data.arena, nv);
    stack_alloc_typed::<Real>(&mut data.arena, nv);
    reuse_zero(da, nv);
    reuse_zero(mda, nv);
    sub(da, &qacc[..nv], &data.qacc_smooth[..nv]);
    mul_m(model, data, mda, da);
    eff_mul_add(model, data, mda, da, true);
    let e_val = h * h * dot(da, mda) / 2.0;
    let _ = data.arena.free_stack(mark);
    e_val
}

/// One-sided augmented-Lagrangian contact cost of `acon` at `x` (`ipc_contactCost`).
#[allow(clippy::float_cmp)]
fn contact_cost(x: &[Real], xfree: &[Real], acon: &[IpcCon]) -> Real {
    let mut e_val: Real = 0.0;
    for con in acon {
        if con.dup_rep >= 0 {
            continue;
        }
        let mut craw = con.ld0 - con.delta;
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let v = idx(liv[p]);
            for k in 0..3 {
                craw += con.lcw[p] * con.ln[k] * (x[3 * v + k] - xfree[3 * v + k]);
            }
        }
        if con.lam == 0.0 && craw >= 0.0 {
            continue;
        }
        let mu = con.mu;
        let dd = flex_contact_residual(mu, craw, 0.0, con.lam);
        if dd < 0.0 {
            let cexp = cnt_exp(con.cnt);
            let mut scale = mu;
            for _ in 0..cexp {
                scale *= IPC_DECAY;
            }
            e_val += scale * dd * dd / 2.0;
        }
    }
    e_val
}

/// Linearized displacement residual `gap_lin(x) - delta - lam / mu` of `con` at `x` (`ipc_pairResidual`).
#[allow(clippy::float_cmp)]
fn pair_residual(con: &IpcCon, x: &[Real], xfree: &[Real]) -> Real {
    let mut r = con.ld0 - con.delta;
    if con.lam != 0.0 {
        r -= con.lam / con.mu;
    }
    let lniv = idx(con.lniv);
    let liv = con_verts(con);
    for p in 0..lniv {
        let v = idx(liv[p]);
        for k in 0..3 {
            r += con.lcw[p] * con.ln[k] * (x[3 * v + k] - xfree[3 * v + k]);
        }
    }
    r
}

/// Map end-velocity tangent `w` to QP acceleration `qacc` (`(w - qvel) / h` on `own`, `qacc_smooth` elsewhere; `ipc_tangentQacc`).
fn tangent_qacc(
    model: &MjModel,
    data: &MjData,
    w: &[Real],
    own: &[bool],
    h: Real,
    qacc: &mut [Real],
) {
    let nv = mjsize_usize(model.nv);
    copy(&mut qacc[..nv], &data.qacc_smooth[..nv]);
    for i in 0..nv {
        if own[i] {
            qacc[i] = (w[i] - data.qvel[i]) / h;
        }
    }
}

/// Insertion-sort parallel `(col_idx, val)` slices ascending by `col_idx` (`ipc_sortColVal`).
fn sort_col_val(col_idx: &mut [i32], val: &mut [Real], n: usize) {
    for i in 1..n {
        let ci = col_idx[i];
        let vi = val[i];
        let mut j = i;
        while j > 0 && col_idx[j - 1] > ci {
            col_idx[j] = col_idx[j - 1];
            val[j] = val[j - 1];
            j -= 1;
        }
        col_idx[j] = ci;
        val[j] = vi;
    }
}

/// Suppress coincident-support same-type seam duplicates after gap linearization (`ipc_seamDedup`).
fn seam_dedup(data: &mut MjData, aset: &mut [IpcCon], sc: &mut SeamDedupScratch) {
    let naset = aset.len();
    let mut nnonvg = 0_usize;
    for con in aset.iter_mut() {
        con.dup_rep = -1;
        if con.pair.pair_type != FlexPairType::FlexVertGeom {
            nnonvg += 1;
        }
    }
    if nnonvg <= 1 {
        return;
    }

    let mark = data.arena.mark_stack();
    stack_alloc_typed::<i32>(&mut data.arena, 4 * naset);
    stack_alloc_typed::<Real>(&mut data.arena, 4 * naset);
    stack_alloc_typed::<i32>(&mut data.arena, naset);
    stack_alloc_typed::<i32>(&mut data.arena, naset);
    stack_alloc_typed::<i32>(&mut data.arena, naset);
    stack_alloc_typed::<Real>(&mut data.arena, naset);

    let mut cap = 16_usize;
    while cap < 2 * nnonvg {
        cap <<= 1;
    }
    let mask = cap - 1;
    stack_alloc_typed::<i32>(&mut data.arena, cap);
    stack_alloc_typed::<i32>(&mut data.arena, naset);

    reuse_zero(&mut sc.key_v, 4 * naset);
    reuse_zero(&mut sc.key_w, 4 * naset);
    reuse_zero(&mut sc.key_n, naset);
    reuse_zero(&mut sc.key_g, naset);
    reuse_zero(&mut sc.key_f, naset);
    reuse_zero(&mut sc.key_sgn, naset);
    reuse_fill(&mut sc.htab, cap, -1_i32);
    reuse_fill(&mut sc.next, naset, -1_i32);
    let key_v = &mut sc.key_v;
    let key_w = &mut sc.key_w;
    let key_n = &mut sc.key_n;
    let key_g = &mut sc.key_g;
    let key_f = &mut sc.key_f;
    let key_sgn = &mut sc.key_sgn;
    let htab = &mut sc.htab;
    let next = &mut sc.next;

    for c in 0..naset {
        if aset[c].pair.pair_type == FlexPairType::FlexVertGeom {
            continue;
        }
        let mut kn = 0_usize;
        {
            let con = &aset[c];
            let lniv = idx(con.lniv);
            let liv = con_verts(con);
            let kv = &mut key_v[4 * c..4 * c + 4];
            let kw = &mut key_w[4 * c..4 * c + 4];
            for p in 0..lniv {
                if con.lcw[p].abs() > f64_to_real(1e-6) {
                    kv[kn] = liv[p];
                    kw[kn] = con.lcw[p];
                    kn += 1;
                }
            }
        }
        if kn == 0 {
            continue;
        }
        sort_col_val(
            &mut key_v[4 * c..4 * c + 4],
            &mut key_w[4 * c..4 * c + 4],
            kn,
        );
        let sgn: Real = if key_w[4 * c] >= 0.0 { 1.0 } else { -1.0 };
        if sgn < 0.0 {
            for kw_i in &mut key_w[4 * c..4 * c + kn] {
                *kw_i = -*kw_i;
            }
        }
        let ptype_i = aset[c].pair.pair_type as i32;
        key_n[c] = to_i32(kn);
        key_sgn[c] = sgn;
        if ptype_i <= (FlexPairType::FlexEdgeEdge as i32) {
            key_g[c] = -ptype_i - 1;
            key_f[c] = -1;
        } else {
            key_g[c] = (aset[c].pair.g << 3) | ptype_i;
            key_f[c] = aset[c].pair.idx[0];
        }

        let mut h = i32_as_u32(key_n[c]).wrapping_mul(2_654_435_761_u32)
            ^ i32_as_u32(key_g[c]).wrapping_mul(2_246_822_519_u32)
            ^ i32_as_u32(key_f[c]).wrapping_mul(3_266_489_917_u32);
        for i in 0..kn {
            h = h
                .wrapping_mul(31_u32)
                .wrapping_add(i32_as_u32(key_v[4 * c + i]));
        }
        let slot = (h as usize) & mask;

        let con_ld0 = aset[c].ld0;
        let con_ln = aset[c].ln;
        let mut found: Option<usize> = None;
        let mut cur_i = htab[slot];
        while cur_i >= 0 {
            let cur = idx(cur_i);
            if key_n[cur] == to_i32(kn) && key_g[cur] == key_g[c] && key_f[cur] == key_f[c] {
                let mut eq = true;
                for i in 0..kn {
                    if key_v[4 * cur + i] != key_v[4 * c + i]
                        || (key_w[4 * cur + i] - key_w[4 * c + i]).abs() > f64_to_real(1e-5)
                    {
                        eq = false;
                        break;
                    }
                }
                if eq {
                    let gtol = f64_to_real(1e-6) * mju_max(1.0, aset[cur].ld0.abs());
                    if (aset[cur].ld0 - con_ld0).abs() <= gtol {
                        let dot_val = dot3(&aset[cur].ln, &con_ln) * (key_sgn[cur] * sgn);
                        if dot_val >= f64_to_real(0.999) {
                            found = Some(cur);
                            break;
                        }
                    }
                }
            }
            cur_i = next[cur];
        }

        if let Some(fnd) = found {
            let ec = cnt_exp(aset[c].cnt);
            let ef = cnt_exp(aset[fnd].cnt);
            let muc = aset[c].mu;
            let muf = aset[fnd].mu;
            let promote = ec < ef
                || (ec == ef
                    && (muc > muf * (1.0 + f64_to_real(1e-6))
                        || ((muc - muf).abs() <= f64_to_real(1e-6) * muf
                            && aset[c].lam > aset[fnd].lam)));
            if promote {
                aset[c].lam += aset[fnd].lam;
                aset[fnd].lam = 0.0;
                aset[fnd].dup_rep = to_i32(c);
                if htab[slot] == to_i32(fnd) {
                    htab[slot] = to_i32(c);
                } else {
                    let mut p_i = htab[slot];
                    while p_i >= 0 {
                        let p = idx(p_i);
                        if next[p] == to_i32(fnd) {
                            next[p] = to_i32(c);
                            break;
                        }
                        p_i = next[p];
                    }
                }
                next[c] = next[fnd];
            } else {
                aset[fnd].lam += aset[c].lam;
                aset[c].lam = 0.0;
                aset[c].dup_rep = to_i32(fnd);
            }
        } else {
            next[c] = htab[slot];
            htab[slot] = to_i32(c);
        }
    }

    for c in 0..naset {
        let mut r = aset[c].dup_rep;
        if r >= 0 {
            while aset[idx(r)].dup_rep >= 0 {
                r = aset[idx(r)].dup_rep;
            }
            aset[c].dup_rep = r;
        }
    }

    let _ = data.arena.free_stack(mark);
}

// ------------------------------ Interpolated flex descriptors & elastic mass ------------------------------

/// Per-step lattice-node descriptors for interpolated `IPC` flexes (`ipcInterp`).
#[derive(Default)]
struct IpcInterp {
    nfd: usize,
    maxw: usize,
    fnadr: Vec<i32>,
    nxold: Vec<Real>,
    nbody: Vec<i32>,
    ndofadr: Vec<i32>,
    npjnv: Vec<i32>,
    npjadr: Vec<i32>,
    npjdof: Vec<i32>,
    npjac: Vec<Real>,
    nmass: Vec<Real>,
    narea: Vec<Real>,
    varea: Vec<Real>,
    fareadone: Vec<bool>,
    vxdof: Vec<i32>,
    nxbuf: Vec<Real>,
}

/// Timestep- and solver-independent elastic stiffness floor in mass units for every node of
/// interpolated flex `fi` (`ipc_flexNodeElasticMass`).
#[allow(clippy::float_cmp)]
fn flex_node_elastic_mass(
    model: &MjModel,
    data: &mut MjData,
    fi: usize,
    emass: &mut [Real],
    sc: &mut ElasticMassScratch,
) {
    let nn = idx(model.flex_nodenum[fi]);
    emass[..nn].fill(0.0);
    if model_disabled(model, DisableFlags::SPRING) {
        return;
    }

    let scale = IPC_ELASTIC_MU_SCALE / (3.0 * MJ_FLEXCONTACT_OMEGA2);
    let order = model.flex_interp[fi];

    if order < 0 {
        let nce = flex_cage_elem_num(model, fi);
        let ncg = flex_cage_edge_num(model, fi);
        let has_stretch = model.flex_edgeequality[fi] != 3 && flex_has_stiffness(model, fi);
        let has_bend = model.flex_bendingadr[fi] >= 0;
        if has_stretch || has_bend {
            let mark = data.arena.mark_stack();
            // Account for mj_flexCageTopoStack scratch on data.arena.
            stack_alloc_typed::<i32>(&mut data.arena, 3 * nce);
            stack_alloc_typed::<i32>(&mut data.arena, 3 * nce);
            stack_alloc_typed::<i32>(&mut data.arena, 2 * ncg);
            if has_bend {
                stack_alloc_typed::<i32>(&mut data.arena, 2 * ncg);
            }
            {
                let topo_mark = data.arena.mark_stack();
                stack_alloc_typed::<i32>(&mut data.arena, 17 * nn);
                let _ = data.arena.free_stack(topo_mark);
            }
            flex_cage_topo_model_into(model, fi, true, &mut sc.cage_topo);
            let topo = &sc.cage_topo.topo;
            let node0_off = 3 * adr_or_zero(model.flex_nodeadr[fi]);

            if has_stretch {
                stack_alloc_typed::<Real>(&mut data.arena, ncg);
                stack_alloc_typed::<Real>(&mut data.arena, 6 * nn);
                stack_alloc_typed::<Real>(&mut data.arena, 9 * ncg);
                reuse_zero(&mut sc.rest, ncg);
                reuse_zero(&mut sc.diag, 6 * nn);
                reuse_zero(&mut sc.off, 9 * ncg);
                flex_cage_edge_len0(model, fi, &topo.edge, ncg, &mut sc.rest);
                // C passes d == NULL to ignore plastic strain at rest state; temporarily swap out
                // data.plastic so flex_cage_hessian evaluates pure rest stiffness with zero copy.
                let saved_plastic = core::mem::take(&mut data.plastic);
                flex_cage_hessian(
                    model,
                    data,
                    fi,
                    &model.flex_node0[node0_off..],
                    topo,
                    &sc.rest,
                    &mut sc.diag,
                    &mut sc.off,
                );
                data.plastic = saved_plastic;
                for ln in 0..nn {
                    let tr = sc.diag[6 * ln] + sc.diag[6 * ln + 3] + sc.diag[6 * ln + 5];
                    if tr > 0.0 {
                        emass[ln] += scale * tr;
                    }
                }
            }

            if has_bend {
                let m_base_off = idx(model.flex_bendingadr[fi]) + ncg;
                let xpos0 = &model.flex_node0[node0_off..];
                stack_alloc_typed::<Real>(&mut data.arena, 12 * ncg);
                stack_alloc_typed::<u8>(&mut data.arena, ncg);
                reuse_zero(&mut sc.grads, 12 * ncg);
                reuse_zero(&mut sc.valid, ncg);
                let grads = &mut sc.grads;
                let valid = &mut sc.valid;
                for e in 0..ncg {
                    if topo.edgeflap[2 * e + 1] == -1 {
                        continue;
                    }
                    let x0 = slice3(xpos0, 3 * idx(topo.edge[2 * e]));
                    let x1 = slice3(xpos0, 3 * idx(topo.edge[2 * e + 1]));
                    let x2 = slice3(xpos0, 3 * idx(topo.edgeflap[2 * e]));
                    let x3 = slice3(xpos0, 3 * idx(topo.edgeflap[2 * e + 1]));
                    let mut grad = [[0.0 as Real; 3]; 4];
                    if dihedral_angle_grad(&x0, &x1, &x2, &x3, &mut grad).is_none() {
                        continue;
                    }
                    valid[e] = true;
                    for a in 0..4 {
                        grads[12 * e + 3 * a..12 * e + 3 * a + 3].copy_from_slice(&grad[a]);
                    }
                }
                for t in 0..nce {
                    let mt = &model.flex_bending[m_base_off + MJ_SHELL_BEND_SIZE * t
                        ..m_base_off + MJ_SHELL_BEND_SIZE * (t + 1)];
                    if is_zero(mt) {
                        continue;
                    }
                    let elem_t = [topo.elem[3 * t], topo.elem[3 * t + 1], topo.elem[3 * t + 2]];
                    let eedge_t = [
                        topo.elemedge[3 * t],
                        topo.elemedge[3 * t + 1],
                        topo.elemedge[3 * t + 2],
                    ];
                    let mut patch = [0_i32; 6];
                    let np = shell_bend_patch(&elem_t, &eedge_t, &topo.edgeflap, &mut patch);
                    let mut g_mat = [[[0.0 as Real; 3]; 6]; 3];
                    for k in 0..3 {
                        let ei = idx(eedge_t[k]);
                        if !valid[ei] {
                            continue;
                        }
                        if topo.edgeflap[2 * ei] != elem_t[k]
                            && topo.edgeflap[2 * ei + 1] != elem_t[k]
                        {
                            continue;
                        }
                        let ev = [
                            topo.edge[2 * ei],
                            topo.edge[2 * ei + 1],
                            topo.edgeflap[2 * ei],
                            topo.edgeflap[2 * ei + 1],
                        ];
                        let g_edge = &grads[12 * ei..12 * ei + 12];
                        for a in 0..4 {
                            for p in 0..np {
                                if patch[p] == ev[a] {
                                    let ga = [g_edge[3 * a], g_edge[3 * a + 1], g_edge[3 * a + 2]];
                                    add_to3(&mut g_mat[k][p], &ga);
                                    break;
                                }
                            }
                        }
                    }
                    for p in 0..np {
                        let mut tr: Real = 0.0;
                        for c in 0..3 {
                            let g0 = g_mat[0][p][c];
                            let g1 = g_mat[1][p][c];
                            let g2 = g_mat[2][p][c];
                            tr += g0 * (mt[0] * g0 + mt[1] * g1 + mt[2] * g2)
                                + g1 * (mt[1] * g0 + mt[3] * g1 + mt[4] * g2)
                                + g2 * (mt[2] * g0 + mt[4] * g1 + mt[5] * g2);
                        }
                        if tr > 0.0 {
                            emass[idx(patch[p])] += scale * tr;
                        }
                    }
                }
            }
            let _ = data.arena.free_stack(mark);
        }
        return;
    }

    if !flex_interp_processed(model, fi) {
        return;
    }

    let ord = idx(order);
    let cx = idx(model.flex_cellnum[3 * fi]);
    let cy = idx(model.flex_cellnum[3 * fi + 1]);
    let cz = idx(model.flex_cellnum[3 * fi + 2]);
    let ny_g = cy * ord + 1;
    let nz_g = cz * ord + 1;
    let npe = (ord + 1) * (ord + 1) * (ord + 1);
    let nelem = cx * cy * cz;
    let dim_e = 3 * npe;
    let k_base = &model.flex_stiffness[adr_or_zero(model.flex_stiffnessadr[fi])..];

    let mut gindices = [0_usize; MJ_MAX_FLEX_INTERP_W];
    for fe in 0..nelem {
        let k_elem = &k_base[fe * dim_e * dim_e..];
        if k_elem[0] == 0.0 {
            continue;
        }
        let ci = fe / (cy * cz);
        let cj = (fe / cz) % cy;
        let ck = fe % cz;
        let mut local = 0_usize;
        for li in 0..=ord {
            let gi_off = (ci * ord + li) * ny_g * nz_g;
            for lj in 0..=ord {
                let gj_off = gi_off + (cj * ord + lj) * nz_g + ck * ord;
                for lk in 0..=ord {
                    gindices[local] = gj_off + lk;
                    local += 1;
                }
            }
        }
        for a in 0..npe {
            let i0 = 3 * a;
            let tr = -(k_elem[i0 * dim_e + i0]
                + k_elem[(i0 + 1) * dim_e + (i0 + 1)]
                + k_elem[(i0 + 2) * dim_e + (i0 + 2)]);
            if tr > 0.0 {
                emass[gindices[a]] += scale * tr;
            }
        }
    }
}

/// Compute rest boundary dual area per vertex of a `dim == 2` or `dim == 3` flex (`ipc_flexVertArea`).
fn flex_vert_area(model: &MjModel, fk: usize, varea: &mut [Real], physical: bool) {
    let nv = idx(model.flex_vertnum[fk]);
    let v0 = adr_or_zero(model.flex_vertadr[fk]);
    varea[..nv].fill(0.0);

    let (ntri, tri): (usize, &[i32]) = if model.flex_dim[fk] == 2 {
        (
            idx(model.flex_elemnum[fk]),
            &model.flex_elem[adr_or_zero(model.flex_elemdataadr[fk])..],
        )
    } else if model.flex_dim[fk] == 3
        && model.flex_shellnum[fk] > 0
        && model.flex_shelldataadr[fk] >= 0
    {
        (
            idx(model.flex_shellnum[fk]),
            &model.flex_shell[idx(model.flex_shelldataadr[fk])..],
        )
    } else {
        (0, &[])
    };

    let fsize = slice3(&model.flex_size, 3 * fk);
    let one_sixth = (1.0 as Real) / (6.0 as Real);
    for t in 0..ntri {
        let a = idx(tri[3 * t]);
        let b = idx(tri[3 * t + 1]);
        let c = idx(tri[3 * t + 2]);
        let xa = slice3(&model.flex_vert0, 3 * (v0 + a));
        let xb = slice3(&model.flex_vert0, 3 * (v0 + b));
        let xc = slice3(&model.flex_vert0, 3 * (v0 + c));
        let mut ab = sub3(&xb, &xa);
        let mut ac = sub3(&xc, &xa);
        if physical {
            for k in 0..3 {
                let s = 2.0 * fsize[k];
                ab[k] *= s;
                ac[k] *= s;
            }
        }
        let cr = cross(&ab, &ac);
        let a3 = one_sixth * norm3(&cr);
        varea[a] += a3;
        varea[b] += a3;
        varea[c] += a3;
    }
}

/// Cap effective interpolated vertex mass relative to maximum incident dynamic node mass (`ipc_capInterpMass`).
#[inline]
fn cap_interp_mass(numer: Real, denom: Real, m_dyn_max: Real) -> Real {
    let mv = numer / denom;
    let mcap = f64_to_real(10_000.0) * m_dyn_max;
    if mv < mcap { mv } else { mcap }
}

/// Lazily populate `mass[v]`, rest dual areas `varea`, and `vxdof[v]` for interpolated flex
/// vertices touched by `aset` (`ipc_ensureInterpVerts`).
#[allow(clippy::float_cmp)]
fn ensure_interp_verts(
    model: &MjModel,
    inp: Option<&mut IpcInterp>,
    aset: &[IpcCon],
    flist: &[i32],
    fxadr: &[i32],
    pt2flex: &[i32],
    pt2vg: &[i32],
    mass: &mut [Real],
) {
    let Some(inp) = inp else {
        return;
    };
    if aset.is_empty() {
        return;
    }
    for con in aset {
        let mut vv = [0_i32; 4];
        let nvv = pair_verts(&mut vv, &con.pair);
        for &vi in &vv[..nvv] {
            let v = idx(vi);
            if inp.vxdof[v] >= 0 {
                continue;
            }
            let k = idx(pt2flex[v]);
            let n0_i = inp.fnadr[k];
            if n0_i < 0 {
                inp.vxdof[v] = 0;
                continue;
            }
            let n0 = idx(n0_i);
            let fk = idx(flist[k]);
            if !inp.fareadone[k] {
                inp.fareadone[k] = true;
                let off_k = idx(fxadr[k]);
                let nv_k = idx(model.flex_vertnum[fk]);
                flex_vert_area(model, fk, &mut inp.varea[off_k..off_k + nv_k], false);
            }
            let mut cnode = [0_i32; MJ_MAX_FLEX_INTERP_W];
            let mut cweight = [0.0 as Real; MJ_MAX_FLEX_INTERP_W];
            let local_v = idx(pt2vg[v] - model.flex_vertadr[fk]);
            let nn = flex_vert_weights(model, fk, local_v, &mut cnode, &mut cweight);
            let mut inv_m: Real = 0.0;
            let mut m_dyn_max: Real = 0.0;
            let mut nd = 0_i32;
            for q in 0..nn {
                let wq = cweight[q];
                if wq == 0.0 {
                    continue;
                }
                let ni = n0 + idx(cnode[q]);
                if inp.ndofadr[ni] >= 0 {
                    nd += 3;
                } else if inp.npjnv[ni] > 0 {
                    nd += inp.npjnv[ni];
                } else {
                    continue;
                }
                if inp.nmass[ni] > 0.0 {
                    inv_m += (wq * wq) / inp.nmass[ni];
                    if inp.nmass[ni] > m_dyn_max {
                        m_dyn_max = inp.nmass[ni];
                    }
                }
            }
            inp.vxdof[v] = nd;
            mass[v] = if inv_m > 0.0 {
                cap_interp_mass(1.0, inv_m, m_dyn_max)
            } else {
                0.0
            };
        }
    }
}

/// Recompute active-patch effective vertex masses and refresh `aset[*].mu` for interpolated flexes
/// (`ipc_updateActiveAreaMass`).
#[allow(clippy::float_cmp)]
fn update_active_area_mass(
    model: &MjModel,
    data: &mut MjData,
    inp: Option<&mut IpcInterp>,
    aset: &mut [IpcCon],
    flist: &[i32],
    pt2flex: &[i32],
    pt2vg: &[i32],
    npt: usize,
    nfn: usize,
    mass: &mut [Real],
    sc: &mut AreaMassScratch,
) {
    let Some(inp) = inp else {
        return;
    };
    if aset.is_empty() {
        return;
    }

    let mark = data.arena.mark_stack();
    stack_alloc_typed::<u8>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<u8>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, npt.max(1));

    reuse_zero(&mut sc.vact, npt.max(1));
    reuse_zero(&mut sc.vseen, npt.max(1));
    reuse_cap(&mut sc.seenlist, npt.max(1));
    let vact = &mut sc.vact;
    let vseen = &mut sc.vseen;
    let seenlist = &mut sc.seenlist;
    inp.narea[..nfn].fill(0.0);

    for con in aset.iter() {
        if con.dup_rep >= 0 {
            continue;
        }
        let mut vv = [0_i32; 4];
        let nvv = pair_verts(&mut vv, &con.pair);
        for &vi in &vv[..nvv] {
            let v = idx(vi);
            if inp.fnadr[idx(pt2flex[v])] < 0 {
                continue;
            }
            if !vseen[v] {
                vseen[v] = true;
                seenlist.push(v);
            }
        }
        let delta = con.delta;
        if con.lam > 0.0 || con.ld0 - delta <= 3.0 * delta {
            let lniv = idx(con.lniv);
            let liv = con_verts(con);
            for p in 0..lniv {
                if con.lcw[p].abs() <= f64_to_real(1e-6) {
                    continue;
                }
                let v = idx(liv[p]);
                if inp.fnadr[idx(pt2flex[v])] < 0 {
                    continue;
                }
                vact[v] = true;
            }
        }
    }

    let nseen = seenlist.len();
    if nseen == 0 {
        let _ = data.arena.free_stack(mark);
        return;
    }

    let maxw = inp.maxw;
    stack_alloc_typed::<i32>(&mut data.arena, nseen);
    stack_alloc_typed::<i32>(&mut data.arena, nseen * maxw);
    stack_alloc_typed::<Real>(&mut data.arena, nseen * maxw);

    reuse_zero(&mut sc.wnn, nseen);
    reuse_zero(&mut sc.wnode, nseen * maxw);
    reuse_zero(&mut sc.wval, nseen * maxw);
    let wnn = &mut sc.wnn;
    let wnode = &mut sc.wnode;
    let wval = &mut sc.wval;

    for (i, &v) in seenlist.iter().enumerate() {
        let k = idx(pt2flex[v]);
        let fk = idx(flist[k]);
        let n0 = idx(inp.fnadr[k]);
        let cn = &mut wnode[i * maxw..(i + 1) * maxw];
        let cw = &mut wval[i * maxw..(i + 1) * maxw];
        let local_v = idx(pt2vg[v] - model.flex_vertadr[fk]);
        let nn = flex_vert_weights(model, fk, local_v, cn, cw);
        wnn[i] = nn;
        if vact[v] && inp.varea[v] > 0.0 {
            let av = inp.varea[v];
            for q in 0..nn {
                inp.narea[n0 + idx(cn[q])] += cw[q].abs() * av;
            }
        }
    }

    for (i, &v) in seenlist.iter().enumerate() {
        let k = idx(pt2flex[v]);
        let n0 = idx(inp.fnadr[k]);
        let nn = wnn[i];
        let cn = &wnode[i * maxw..(i + 1) * maxw];
        let cw = &wval[i * maxw..(i + 1) * maxw];
        let mut inv_m: Real = 0.0;
        let mut inv_m_act: Real = 0.0;
        let mut m_dyn_max: Real = 0.0;
        for q in 0..nn {
            let wq = cw[q];
            if wq == 0.0 {
                continue;
            }
            let ni = n0 + idx(cn[q]);
            if inp.ndofadr[ni] < 0 && inp.npjnv[ni] <= 0 {
                continue;
            }
            if inp.nmass[ni] > 0.0 {
                inv_m += (wq * wq) / inp.nmass[ni];
                if inp.nmass[ni] > m_dyn_max {
                    m_dyn_max = inp.nmass[ni];
                }
                if vact[v] && inp.narea[ni] > 0.0 {
                    inv_m_act += wq.abs() * inp.narea[ni] / inp.nmass[ni];
                }
            }
        }
        mass[v] = if vact[v] && inv_m_act > 0.0 && inp.varea[v] > 0.0 {
            cap_interp_mass(inp.varea[v], inv_m_act, m_dyn_max)
        } else if inv_m > 0.0 {
            cap_interp_mass(1.0, inv_m, m_dyn_max)
        } else {
            0.0
        };
    }

    for con in aset.iter_mut() {
        con.mu = mu_pair(con, mass);
    }
    let _ = data.arena.free_stack(mark);
}

// ------------------------------ Tangent world points & tree poses ------------------------------

/// World positions of pinned points riding articulated bodies (`pjnv[v] > 0`; `ipc_pinnedPos`).
fn pinned_pos(
    model: &MjModel,
    data: &MjData,
    npt: usize,
    pjnv: &[i32],
    pt2vg: &[i32],
    x: &mut [Real],
) {
    for v in 0..npt {
        if pjnv[v] <= 0 {
            continue;
        }
        let vg = idx(pt2vg[v]);
        let b = idx(model.flex_vertbodyid[vg]);
        let xmat = slice9(&data.xmat, 9 * b);
        let vert = slice3(&model.flex_vert, 3 * vg);
        let mut pos = mul_mat_vec3(&xmat, &vert);
        let xpos = slice3(&data.xpos, 3 * b);
        add_to3(&mut pos, &xpos);
        x[3 * v..3 * v + 3].copy_from_slice(&pos);
    }
}

/// Integrate articulated tree `DoFs` to `q_n (+) h * w` and evaluate kinematics (`ipc_treePose`).
fn tree_pose(
    model: &MjModel,
    data: &mut MjData,
    w: &[Real],
    qn: &[Real],
    h: Real,
    own: &[bool],
    isflexdof: &[bool],
    tmp: &mut [Real],
) {
    let nv = mjsize_usize(model.nv);
    let nq = mjsize_usize(model.nq);
    for i in 0..nv {
        tmp[i] = if own[i] && !isflexdof[i] { w[i] } else { 0.0 };
    }
    copy(&mut data.qpos[..nq], &qn[..nq]);
    integrate_pos(model, &mut data.qpos[..nq], &tmp[..nv], h);
    kinematics(model, data);
}

/// Compute world-space point positions `x` corresponding to end-velocity tangent `w` (`ipc_points`).
fn points(
    model: &MjModel,
    data: &mut MjData,
    w: &[Real],
    xold: &[Real],
    qn: &[Real],
    h: Real,
    npt: usize,
    dofadr: &[i32],
    pbody: &[i32],
    pjnv: &[i32],
    pt2vg: &[i32],
    npa: usize,
    own: &[bool],
    isflexdof: &[bool],
    tmp: &mut [Real],
    flist: &[i32],
    fxadr: &[i32],
    inp: Option<&mut IpcInterp>,
    x: &mut [Real],
) {
    for v in 0..npt {
        let da_i = dofadr[v];
        if da_i >= 0 {
            let da = idx(da_i);
            let rot = slice9(&data.xmat, 9 * idx(pbody[v]));
            let dw = mul_mat_vec3(&rot, &slice3(w, da));
            for c in 0..3 {
                x[3 * v + c] = xold[3 * v + c] + h * dw[c];
            }
        } else {
            x[3 * v..3 * v + 3].copy_from_slice(&xold[3 * v..3 * v + 3]);
        }
    }
    if npa > 0 {
        tree_pose(model, data, w, qn, h, own, isflexdof, tmp);
        pinned_pos(model, data, npt, pjnv, pt2vg, x);
    }
    if let Some(inp) = inp {
        for k in 0..inp.nfd {
            let n0_i = inp.fnadr[k];
            if n0_i < 0 {
                continue;
            }
            let n0 = idx(n0_i);
            let fk = idx(flist[k]);
            let nn = idx(model.flex_nodenum[fk]);
            for ln in 0..nn {
                let ni = n0 + ln;
                let da_i = inp.ndofadr[ni];
                if da_i >= 0 {
                    let rot = slice9(&data.xmat, 9 * idx(inp.nbody[ni]));
                    let dw = mul_mat_vec3(&rot, &slice3(w, idx(da_i)));
                    for c in 0..3 {
                        inp.nxbuf[3 * ln + c] = inp.nxold[3 * ni + c] + h * dw[c];
                    }
                } else if inp.npjnv[ni] > 0 {
                    let nv_c = idx(inp.npjnv[ni]);
                    let a0 = idx(inp.npjadr[ni]);
                    for c in 0..3 {
                        let mut s: Real = 0.0;
                        for j in 0..nv_c {
                            s += inp.npjac[3 * a0 + c * nv_c + j] * w[idx(inp.npjdof[a0 + j])];
                        }
                        inp.nxbuf[3 * ln + c] = inp.nxold[3 * ni + c] + h * s;
                    }
                } else {
                    inp.nxbuf[3 * ln..3 * ln + 3].copy_from_slice(&inp.nxold[3 * ni..3 * ni + 3]);
                }
            }
            flex_interp_nodes(model, fk, &mut inp.nxbuf[..3 * nn]);
            let off_k = 3 * idx(fxadr[k]);
            let nv_k = 3 * idx(model.flex_vertnum[fk]);
            let _ = flex_interp_vert(model, fk, &inp.nxbuf[..3 * nn], &mut x[off_k..off_k + nv_k]);
        }
    }
}

// ------------------------------ Temporary efc row publishing ------------------------------

/// Saved native `efc` counts swapped out around each inner primal solve (`ipcEfcRows`).
#[derive(Clone, Copy)]
struct SavedEfcMeta {
    nefc: i32,
    n_j: i32,
}

/// Append `npair` active `IPC` rows as frictionless `efc` rows on `data`, swapping native buffers
/// into `buf` and returning saved row counts (`ipc_efcPublish`).
fn efc_publish(
    model: &MjModel,
    data: &mut MjData,
    npair: usize,
    esnpt: &[i32],
    esbase: &[i32],
    esw: &[Real],
    es_d: &[Real],
    esref: &[Real],
    esxadr: &[i32],
    esxnum: &[i32],
    esxdof: &[i32],
    esxval: &[Real],
    buf: &mut EfcPublishScratch,
) -> SavedEfcMeta {
    let nv = mjsize_usize(model.nv);
    let sparse = is_sparse(model);
    let nefc0 = idx(data.nefc);
    let n_j0 = idx(data.nJ);
    let max_num = max_num_elems();

    let nefc1_u64 = (nefc0 as u64) + (npair as u64);
    assert!(
        nefc1_u64 <= max_num,
        "IPC constraint row count overflow ({nefc1_u64} rows)"
    );
    let mut n_j1_u64 = if sparse {
        n_j0 as u64
    } else {
        nefc1_u64.saturating_mul(nv as u64)
    };
    if sparse {
        for c in 0..npair {
            let add = (3 * idx(esnpt[c]) + idx(esxnum[c])) as u64;
            assert!(
                add <= max_num - n_j1_u64,
                "IPC constraint Jacobian nnz overflow"
            );
            n_j1_u64 += add;
        }
    } else {
        assert!(
            n_j1_u64 <= max_num,
            "IPC dense constraint Jacobian overflow ({n_j1_u64} entries)"
        );
    }

    let nefc1 = usize::try_from(nefc1_u64).expect("validated nefc1");
    let n_j1 = usize::try_from(n_j1_u64).expect("validated nJ1");
    let n1 = nefc1.max(1);
    let n_ja = n_j1.max(1);

    // Account for C's 14 stack allocations on data.arena in exact C order.
    stack_alloc_typed::<i32>(&mut data.arena, n1);
    stack_alloc_typed::<i32>(&mut data.arena, n1);
    stack_alloc_typed::<i32>(&mut data.arena, n1);
    stack_alloc_typed::<i32>(&mut data.arena, n1);
    stack_alloc_typed::<i32>(&mut data.arena, n1);
    stack_alloc_typed::<i32>(&mut data.arena, if sparse { n_ja } else { 1 });
    stack_alloc_typed::<i32>(&mut data.arena, n1);
    stack_alloc_typed::<Real>(&mut data.arena, n_ja);
    stack_alloc_typed::<Real>(&mut data.arena, n1);
    stack_alloc_typed::<Real>(&mut data.arena, n1);
    stack_alloc_typed::<Real>(&mut data.arena, n1);
    stack_alloc_typed::<Real>(&mut data.arena, n1);
    stack_alloc_typed::<Real>(&mut data.arena, n1);
    stack_alloc_typed::<Real>(&mut data.arena, n1);

    reuse_zero(&mut buf.efc_type, n1);
    reuse_zero(&mut buf.efc_id, n1);
    reuse_zero(&mut buf.rownnz, n1);
    reuse_zero(&mut buf.rowadr, n1);
    reuse_zero(&mut buf.rowsuper, n1);
    reuse_zero(&mut buf.colind, if sparse { n_ja } else { 1 });
    reuse_zero(&mut buf.state, n1);
    reuse_zero(&mut buf.j_mat, n_ja);
    reuse_zero(&mut buf.d_arr, n1);
    reuse_zero(&mut buf.r_arr, n1);
    reuse_zero(&mut buf.floss, n1);
    reuse_zero(&mut buf.aref, n1);
    reuse_zero(&mut buf.force, n1);
    reuse_zero(&mut buf.b_arr, n1);
    let c_type = &mut buf.efc_type;
    let c_id = &mut buf.efc_id;
    let rownnz = &mut buf.rownnz;
    let rowadr = &mut buf.rowadr;
    let rowsuper = &mut buf.rowsuper;
    let colind = &mut buf.colind;
    let state = &mut buf.state;
    let j_mat = &mut buf.j_mat;
    let d_arr = &mut buf.d_arr;
    let r_arr = &mut buf.r_arr;
    let floss = &mut buf.floss;
    let aref = &mut buf.aref;
    let force = &mut buf.force;

    if nefc0 > 0 {
        c_type[..nefc0].copy_from_slice(&data.efc_type[..nefc0]);
        c_id[..nefc0].copy_from_slice(&data.efc_id[..nefc0]);
        state[..nefc0].copy_from_slice(&data.efc_state[..nefc0]);
        d_arr[..nefc0].copy_from_slice(&data.efc_D[..nefc0]);
        r_arr[..nefc0].copy_from_slice(&data.efc_R[..nefc0]);
        floss[..nefc0].copy_from_slice(&data.efc_frictionloss[..nefc0]);
        aref[..nefc0].copy_from_slice(&data.efc_aref[..nefc0]);
        force[..nefc0].copy_from_slice(&data.efc_force[..nefc0]);
        if sparse {
            rownnz[..nefc0].copy_from_slice(&data.efc_J_rownnz[..nefc0]);
            rowadr[..nefc0].copy_from_slice(&data.efc_J_rowadr[..nefc0]);
            rowsuper[..nefc0].copy_from_slice(&data.efc_J_rowsuper[..nefc0]);
            if n_j0 > 0 {
                colind[..n_j0].copy_from_slice(&data.efc_J_colind[..n_j0]);
                j_mat[..n_j0].copy_from_slice(&data.efc_J[..n_j0]);
            }
        } else {
            let dense_len = nefc0 * nv;
            j_mat[..dense_len].copy_from_slice(&data.efc_J[..dense_len]);
        }
    }

    let mut adr = n_j0;
    for c in 0..npair {
        let r = nefc0 + c;
        let n_pt = idx(esnpt[c]);
        let n_x = idx(esxnum[c]);
        let n = 3 * n_pt + n_x;
        c_type[r] = ConstraintType::ContactFrictionless as i32;
        c_id[r] = -1;
        state[r] = ConstraintState::Satisfied as i32;
        force[r] = 0.0;
        d_arr[r] = es_d[c];
        r_arr[r] = 1.0 / es_d[c];
        floss[r] = 0.0;
        aref[r] = esref[c];
        if sparse {
            rowadr[r] = to_i32(adr);
            rowsuper[r] = 0;
            for q in 0..n_pt {
                for k in 0..3 {
                    colind[adr + 3 * q + k] = esbase[IPC_NPT * c + q] + to_i32(k);
                    j_mat[adr + 3 * q + k] = esw[3 * IPC_NPT * c + 3 * q + k];
                }
            }
            let xadr = idx(esxadr[c]);
            for i in 0..n_x {
                colind[adr + 3 * n_pt + i] = esxdof[xadr + i];
                j_mat[adr + 3 * n_pt + i] = esxval[xadr + i];
            }
            sort_col_val(&mut colind[adr..adr + n], &mut j_mat[adr..adr + n], n);
            let mut w = 0_usize;
            for i in 0..n {
                if w > 0 && colind[adr + w - 1] == colind[adr + i] {
                    j_mat[adr + w - 1] += j_mat[adr + i];
                } else {
                    colind[adr + w] = colind[adr + i];
                    j_mat[adr + w] = j_mat[adr + i];
                    w += 1;
                }
            }
            rownnz[r] = to_i32(w);
            adr += w;
        } else {
            let jr = &mut j_mat[r * nv..(r + 1) * nv];
            zero(jr);
            for q in 0..n_pt {
                let base_dof = idx(esbase[IPC_NPT * c + q]);
                for k in 0..3 {
                    jr[base_dof + k] = esw[3 * IPC_NPT * c + 3 * q + k];
                }
            }
            let xadr = idx(esxadr[c]);
            for i in 0..n_x {
                jr[idx(esxdof[xadr + i])] += esxval[xadr + i];
            }
        }
    }

    let saved = SavedEfcMeta {
        nefc: data.nefc,
        n_j: data.nJ,
    };
    core::mem::swap(&mut data.efc_type, &mut buf.efc_type);
    core::mem::swap(&mut data.efc_id, &mut buf.efc_id);
    core::mem::swap(&mut data.efc_J_rownnz, &mut buf.rownnz);
    core::mem::swap(&mut data.efc_J_rowadr, &mut buf.rowadr);
    core::mem::swap(&mut data.efc_J_rowsuper, &mut buf.rowsuper);
    core::mem::swap(&mut data.efc_J_colind, &mut buf.colind);
    core::mem::swap(&mut data.efc_state, &mut buf.state);
    core::mem::swap(&mut data.efc_J, &mut buf.j_mat);
    core::mem::swap(&mut data.efc_D, &mut buf.d_arr);
    core::mem::swap(&mut data.efc_R, &mut buf.r_arr);
    core::mem::swap(&mut data.efc_frictionloss, &mut buf.floss);
    core::mem::swap(&mut data.efc_aref, &mut buf.aref);
    core::mem::swap(&mut data.efc_force, &mut buf.force);
    core::mem::swap(&mut data.efc_b, &mut buf.b_arr);
    data.nefc = to_i32(nefc1);
    data.nJ = to_i32(if sparse { adr } else { n_j1 });
    saved
}

/// Accumulate generalized force `J^T * f` over published rows `nefc0..data.nefc` (`ipc_efcRowForce`).
#[allow(clippy::float_cmp)]
fn efc_row_force(model: &MjModel, data: &MjData, nefc0: usize, res: &mut [Real]) {
    let nv = mjsize_usize(model.nv);
    let nefc = idx(data.nefc);
    zero(&mut res[..nv]);
    if is_sparse(model) {
        for r in nefc0..nefc {
            let f = data.efc_force[r];
            if f == 0.0 {
                continue;
            }
            let adr = idx(data.efc_J_rowadr[r]);
            let nnz = idx(data.efc_J_rownnz[r]);
            for a in 0..nnz {
                res[idx(data.efc_J_colind[adr + a])] += data.efc_J[adr + a] * f;
            }
        }
    } else {
        for r in nefc0..nefc {
            let f = data.efc_force[r];
            if f != 0.0 {
                add_to_scl(&mut res[..nv], &data.efc_J[r * nv..(r + 1) * nv], f);
            }
        }
    }
}

/// Restore native `efc_*` arrays swapped into `buf` by [`efc_publish`] (`ipc_efcRestore`).
fn efc_restore(data: &mut MjData, saved: SavedEfcMeta, buf: &mut EfcPublishScratch) {
    core::mem::swap(&mut data.efc_type, &mut buf.efc_type);
    core::mem::swap(&mut data.efc_id, &mut buf.efc_id);
    core::mem::swap(&mut data.efc_J_rownnz, &mut buf.rownnz);
    core::mem::swap(&mut data.efc_J_rowadr, &mut buf.rowadr);
    core::mem::swap(&mut data.efc_J_rowsuper, &mut buf.rowsuper);
    core::mem::swap(&mut data.efc_J_colind, &mut buf.colind);
    core::mem::swap(&mut data.efc_state, &mut buf.state);
    core::mem::swap(&mut data.efc_J, &mut buf.j_mat);
    core::mem::swap(&mut data.efc_D, &mut buf.d_arr);
    core::mem::swap(&mut data.efc_R, &mut buf.r_arr);
    core::mem::swap(&mut data.efc_frictionloss, &mut buf.floss);
    core::mem::swap(&mut data.efc_aref, &mut buf.aref);
    core::mem::swap(&mut data.efc_force, &mut buf.force);
    core::mem::swap(&mut data.efc_b, &mut buf.b_arr);
    data.nefc = saved.nefc;
    data.nJ = saved.n_j;
}

/// Merit cost of native `efc` rows `0..nefc_qp` in position units (`ipc_efcCost`).
fn efc_cost(
    model: &MjModel,
    data: &mut MjData,
    qacc: &[Real],
    h: Real,
    nefc_qp: usize,
    jar: &mut Vec<Real>,
) -> Real {
    if nefc_qp == 0 {
        return 0.0;
    }
    let mark = data.arena.mark_stack();
    stack_alloc_typed::<Real>(&mut data.arena, nefc_qp);
    reuse_zero(jar, nefc_qp);
    let saved_nefc = data.nefc;
    data.nefc = to_i32(nefc_qp);
    mul_jac_vec(model, data, jar, qacc);
    sub_from(jar, &data.efc_aref[..nefc_qp]);
    let mut cost: Real = 0.0;
    constraint_update(model, data, jar, Some(&mut cost));
    data.nefc = saved_nefc;
    let _ = data.arena.free_stack(mark);
    h * h * cost
}

// ------------------------------ Adhesion ------------------------------

/// Per-step adhesion state (`ipcAdh`).
#[derive(Default)]
struct IpcAdh {
    nfd: usize,
    npt: usize,
    has1d: bool,
    ghat: Real,
    da_flex: Vec<Real>,
    da_geom_max: Real,
    varea: Vec<Real>,
    vnrm: Vec<Real>,
}

/// Validate an adhesive detachment range `gap` (defaulting to `2 * ghat` when `gap <= 0`; `ipc_adhValidRange`).
#[inline]
fn adh_valid_range(gap: Real, ghat: Real) -> Real {
    let da = if gap.is_finite() && gap > 0.0 {
        gap
    } else {
        2.0 * ghat
    };
    if !da.is_finite()
        || da <= MJ_MINVAL
        || IPC_ADH_PEAK * da <= MJ_MINVAL
        || (1.0 - IPC_ADH_PEAK) * da <= MJ_MINVAL
    {
        return 0.0;
    }
    da
}

/// Return `true` when `pair` is bonded via `pal` (`flexvert_lambda != 0`) or physically touching (`ipc_adhPairBonded`).
#[inline]
#[allow(clippy::float_cmp)]
fn adh_pair_bonded(
    pair: &FlexPair,
    lam: Real,
    s0: Real,
    delta: Real,
    pt2vg: &[i32],
    pal: &[Real],
) -> bool {
    if lam > 0.0 || s0 <= f64_to_real(1e-6) * delta {
        return true;
    }
    if pair.pair_type == FlexPairType::FlexVertGeom {
        return pal[idx(pt2vg[idx(pair.idx[0])])] != 0.0;
    }
    if pair.pair_type == FlexPairType::FlexVertTri {
        if pal[idx(pt2vg[idx(pair.idx[0])])] == 0.0 {
            return false;
        }
        return pal[idx(pt2vg[idx(pair.idx[1])])] != 0.0
            || pal[idx(pt2vg[idx(pair.idx[2])])] != 0.0
            || pal[idx(pt2vg[idx(pair.idx[3])])] != 0.0;
    }
    false
}

/// Refresh per-vertex candidate radii and broad-phase reach from bonded vertices (`ipc_adhUpdateReach`).
#[allow(clippy::float_cmp)]
fn adh_update_reach(
    model: &MjModel,
    adh: &IpcAdh,
    flist: &[i32],
    fxadr: &[i32],
    rad: &[Real],
    pal: &[Real],
    crad: &mut [Real],
    cand_ghat: &mut Real,
    thresh: &mut Real,
    thresh_geom: &mut Real,
) {
    let ghat = adh.ghat;
    let mut max_reach: Real = 0.0;
    for k in 0..adh.nfd {
        let fi = idx(flist[k]);
        let nv_k = idx(model.flex_vertnum[fi]);
        let off = idx(fxadr[k]);
        let va_k = adr_or_zero(model.flex_vertadr[fi]);
        let da_f = adh.da_flex[k];
        let da_v = if da_f > adh.da_geom_max {
            da_f
        } else {
            adh.da_geom_max
        };
        let mut any_bonded = false;
        for lv in 0..nv_k {
            let bonded = da_v > 0.0 && pal[va_k + lv] != 0.0;
            crad[off + lv] = rad[off + lv] + if bonded { da_v } else { 0.0 };
            if bonded {
                any_bonded = true;
            }
        }
        if any_bonded {
            if da_f > 0.0 {
                let (ntri, tri): (usize, &[i32]) = if model.flex_dim[fi] == 2 {
                    (
                        idx(model.flex_elemnum[fi]),
                        &model.flex_elem[adr_or_zero(model.flex_elemdataadr[fi])..],
                    )
                } else if model.flex_dim[fi] == 3
                    && model.flex_shellnum[fi] > 0
                    && model.flex_shelldataadr[fi] >= 0
                {
                    (
                        idx(model.flex_shellnum[fi]),
                        &model.flex_shell[idx(model.flex_shelldataadr[fi])..],
                    )
                } else {
                    (0, &[])
                };
                for t in 0..ntri {
                    let a = idx(tri[3 * t]);
                    let b = idx(tri[3 * t + 1]);
                    let c = idx(tri[3 * t + 2]);
                    if pal[va_k + a] != 0.0 || pal[va_k + b] != 0.0 || pal[va_k + c] != 0.0 {
                        if rad[off + a] + da_f > crad[off + a] {
                            crad[off + a] = rad[off + a] + da_f;
                        }
                        if rad[off + b] + da_f > crad[off + b] {
                            crad[off + b] = rad[off + b] + da_f;
                        }
                        if rad[off + c] + da_f > crad[off + c] {
                            crad[off + c] = rad[off + c] + da_f;
                        }
                    }
                }
            }
            let st = if model.flex_dim[fi] == 1 {
                model.flex_radius[fi]
            } else {
                standoff(model.flex_radius[fi], IPC_DELTACAP)
            };
            if st + da_v > max_reach {
                max_reach = st + da_v;
            }
        }
    }
    *cand_ghat = if max_reach > ghat { max_reach } else { ghat };
    *thresh = if max_reach > 3.0 * ghat {
        max_reach
    } else {
        3.0 * ghat
    };
    *thresh_geom = if max_reach > ghat { max_reach } else { ghat };
}

/// `C^1` piecewise-quadratic `RCC` adhesive potential (`ipc_adhesionEnergy`).
#[inline]
fn adhesion_energy(s: Real, fmax: Real, da: Real) -> Real {
    if s <= 0.0 || fmax <= 0.0 || da <= MJ_MINVAL {
        return 0.0;
    }
    if s >= da {
        return 0.5 * fmax * da;
    }
    let dp = IPC_ADH_PEAK * da;
    if dp <= MJ_MINVAL || da - dp <= MJ_MINVAL {
        return 0.0;
    }
    if s <= dp {
        return 0.5 * (fmax / dp) * s * s;
    }
    let rem = da - s;
    0.5 * fmax * da - 0.5 * (fmax / (da - dp)) * rem * rem
}

/// Nonlinear `RCC` adhesive energy over `acon` evaluated at linearized gaps (`ipc_adhesionCost`).
fn adhesion_cost(
    x: &[Real],
    xfree: &[Real],
    acon: &[IpcCon],
    adh_fmax: Option<&[Real]>,
    adh_da: Option<&[Real]>,
) -> Real {
    let (Some(fmax_arr), Some(da_arr)) = (adh_fmax, adh_da) else {
        return 0.0;
    };
    let mut e_val: Real = 0.0;
    for (c, con) in acon.iter().enumerate() {
        if fmax_arr[c] <= 0.0 || con.dup_rep >= 0 {
            continue;
        }
        let mut s = con.ld0 - con.delta;
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let v = idx(liv[p]);
            for k in 0..3 {
                s += con.lcw[p] * con.ln[k] * (x[3 * v + k] - xfree[3 * v + k]);
            }
        }
        e_val += adhesion_energy(s, fmax_arr[c], da_arr[c]);
    }
    e_val
}

/// Compute area-weighted unit vertex normals at `x` for sticky `dim == 2` `IPC` flexes (`ipc_vertNormals`).
fn vert_normals(model: &MjModel, adh: &mut IpcAdh, flist: &[i32], fxadr: &[i32], x: &[Real]) {
    adh.vnrm[..3 * adh.npt].fill(0.0);
    for k in 0..adh.nfd {
        let fk = idx(flist[k]);
        if model.flex_dim[fk] != 2 || model.flex_adhesion[fk] <= 0.0 {
            continue;
        }
        let off = idx(fxadr[k]);
        let ntri = idx(model.flex_elemnum[fk]);
        let tri = &model.flex_elem[adr_or_zero(model.flex_elemdataadr[fk])..];
        for t in 0..ntri {
            let a = off + idx(tri[3 * t]);
            let b = off + idx(tri[3 * t + 1]);
            let c = off + idx(tri[3 * t + 2]);
            let xa = slice3(x, 3 * a);
            let xb = slice3(x, 3 * b);
            let xc = slice3(x, 3 * c);
            let ab = sub3(&xb, &xa);
            let ac = sub3(&xc, &xa);
            let cr = cross(&ab, &ac);
            for vert in [a, b, c] {
                let mut cur = slice3(&adh.vnrm, 3 * vert);
                add_to3(&mut cur, &cr);
                adh.vnrm[3 * vert..3 * vert + 3].copy_from_slice(&cur);
            }
        }
        let nv = idx(model.flex_vertnum[fk]);
        for lv in 0..nv {
            let base = 3 * (off + lv);
            let mut nrm = slice3(&adh.vnrm, base);
            let _ = normalize3(&mut nrm);
            adh.vnrm[base..base + 3].copy_from_slice(&nrm);
        }
    }
}

/// Populate per-pair adhesive peak force `adh_fmax` and detachment range `adh_da` at `xfree` (`ipc_buildAdhParams`).
#[allow(clippy::float_cmp)]
fn build_adh_params(
    model: &MjModel,
    data: &mut MjData,
    adh: &mut IpcAdh,
    flist: &[i32],
    fxadr: &[i32],
    pt2flex: &[i32],
    pt2vg: &[i32],
    rad: &[Real],
    aset: &[IpcCon],
    xfree: &[Real],
    adh_fmax: &mut [Real],
    adh_da: &mut [Real],
    best_c_buf: &mut Vec<i32>,
) {
    let naset = aset.len();
    if naset == 0 {
        return;
    }
    vert_normals(model, adh, flist, fxadr, xfree);
    adh_fmax[..naset].fill(0.0);
    adh_da[..naset].fill(0.0);

    let flist1d = adh.has1d.then_some(flist);
    let use_2d = adh.nfd > 0 && adh.npt <= 65_536 / adh.nfd;
    let nbest = if use_2d { adh.npt * adh.nfd } else { adh.npt };
    let mark = data.arena.mark_stack();
    stack_alloc_typed::<i32>(&mut data.arena, nbest.max(1));
    reuse_fill(best_c_buf, nbest.max(1), -1_i32);
    let best_c = best_c_buf.as_mut_slice();
    let ngeom = mjsize_usize(model.ngeom);

    for (c, con) in aset.iter().enumerate() {
        if con.dup_rep >= 0 || dot3(&con.ln, &con.ln) < 0.25 {
            continue;
        }

        if con.pair.pair_type == FlexPairType::FlexVertGeom {
            let v = idx(con.pair.idx[0]);
            let k = idx(pt2flex[v]);
            let f = idx(flist[k]);
            let Ok(g) = usize::try_from(con.pair.g) else {
                continue;
            };
            if g >= ngeom {
                continue;
            }
            let p_f = model.flex_priority[f];
            let p_g = model.geom_priority[g];

            let delta = pair_standoff(model, pt2flex, flist1d, &con.pair, rad, adh.ghat);
            let s0 = con.ld0 - delta;

            let mut f_flex: Real = 0.0;
            let da_f = adh.da_flex[k];
            let sigma = model.flex_adhesion[f];
            if p_f >= p_g && sigma.is_finite() && sigma > 0.0 && da_f > MJ_MINVAL {
                let area = adh.varea[v];
                if area > 0.0 {
                    let side = model.flex_adhesionside[f];
                    let mut side_ok = true;
                    if side != 0 && model.flex_dim[f] == 2 {
                        let sgn: Real = if side == 1 { 1.0 } else { -1.0 };
                        let dot_val = -dot3(&con.ln, &slice3(&adh.vnrm, 3 * v));
                        if sgn * dot_val <= IPC_ADH_SIDE_COS {
                            side_ok = false;
                        }
                    }
                    if side_ok {
                        f_flex = sigma * area;
                    }
                }
            }

            let mut f_geom: Real = 0.0;
            let mut da_g: Real = 0.0;
            let g_adh = model.geom_adhesion[g];
            if p_g >= p_f && g_adh.is_finite() && g_adh > 0.0 {
                da_g = adh_valid_range(model.geom_gap[g], adh.ghat);
                if da_g > MJ_MINVAL {
                    f_geom = g_adh;
                }
            }

            let (fmax, da) = match p_g.cmp(&p_f) {
                Ordering::Greater => (f_geom, da_g),
                Ordering::Less => (f_flex, da_f),
                Ordering::Equal => {
                    let mut d_mix: Real = 0.0;
                    if f_flex > 0.0 && da_f > d_mix {
                        d_mix = da_f;
                    }
                    if f_geom > 0.0 && da_g > d_mix {
                        d_mix = da_g;
                    }
                    (f_flex + f_geom, d_mix)
                }
            };
            if !fmax.is_finite() || fmax <= 0.0 || da <= MJ_MINVAL || s0 >= da {
                continue;
            }
            if !adh_pair_bonded(&con.pair, con.lam, s0, delta, pt2vg, &data.flexvert_lambda) {
                continue;
            }
            let dp = IPC_ADH_PEAK * da;
            let k_hard = fmax / dp;
            let k_soft = fmax / (da - dp);
            if dp <= MJ_MINVAL
                || da - dp <= MJ_MINVAL
                || !k_hard.is_finite()
                || k_hard <= MJ_MINVAL
                || !k_soft.is_finite()
            {
                continue;
            }
            adh_fmax[c] = fmax;
            adh_da[c] = da;
        } else if con.pair.pair_type == FlexPairType::FlexVertTri {
            let v = idx(con.pair.idx[0]);
            let tri_a = idx(con.pair.idx[1]);
            let tri_b = idx(con.pair.idx[2]);
            let tri_c = idx(con.pair.idx[3]);
            let k1 = idx(pt2flex[v]);
            let f1 = idx(flist[k1]);
            let k2 = idx(pt2flex[tri_a]);
            let f2 = idx(flist[k2]);
            let p1 = model.flex_priority[f1];
            let p2 = model.flex_priority[f2];
            let mut s1 =
                if p1 >= p2 && model.flex_adhesion[f1].is_finite() && adh.da_flex[k1] > MJ_MINVAL {
                    model.flex_adhesion[f1]
                } else {
                    0.0
                };
            let mut s2 =
                if p2 >= p1 && model.flex_adhesion[f2].is_finite() && adh.da_flex[k2] > MJ_MINVAL {
                    model.flex_adhesion[f2]
                } else {
                    0.0
                };
            if s1 <= 0.0 && s2 <= 0.0 {
                continue;
            }
            let delta = pair_standoff(model, pt2flex, flist1d, &con.pair, rad, adh.ghat);
            let s0 = con.ld0 - delta;
            let mut da_max: Real = 0.0;
            if s1 > 0.0 && adh.da_flex[k1] > da_max {
                da_max = adh.da_flex[k1];
            }
            if s2 > 0.0 && adh.da_flex[k2] > da_max {
                da_max = adh.da_flex[k2];
            }
            if da_max <= MJ_MINVAL
                || s0 >= da_max
                || !adh_pair_bonded(&con.pair, con.lam, s0, delta, pt2vg, &data.flexvert_lambda)
            {
                continue;
            }

            let xa = slice3(xfree, 3 * tri_a);
            let xb = slice3(xfree, 3 * tri_b);
            let xc = slice3(xfree, 3 * tri_c);
            let ab = sub3(&xb, &xa);
            let ac = sub3(&xc, &xa);
            let mut nt = cross(&ab, &ac);
            let nnorm = normalize3(&mut nt);
            if nnorm < MJ_MINVAL {
                continue;
            }
            let area = mju_min(0.5 * adh.varea[v], 0.5 * nnorm);
            if area <= 0.0 {
                continue;
            }

            let vnrm_v = slice3(&adh.vnrm, 3 * v);
            if f1 == f2
                && model.flex_dim[f1] == 2
                && (dot3(&con.ln, &nt).abs() <= IPC_ADH_SELF_COS
                    || dot3(&con.ln, &vnrm_v).abs() <= IPC_ADH_SELF_COS)
            {
                continue;
            }

            if s1 > 0.0 && model.flex_adhesionside[f1] != 0 && model.flex_dim[f1] == 2 {
                let sgn1: Real = if model.flex_adhesionside[f1] == 1 {
                    1.0
                } else {
                    -1.0
                };
                let dot1 = -dot3(&con.ln, &vnrm_v);
                if sgn1 * dot1 <= IPC_ADH_SIDE_COS {
                    s1 = 0.0;
                }
            }
            if s2 > 0.0 && model.flex_adhesionside[f2] != 0 && model.flex_dim[f2] == 2 {
                let sgn2: Real = if model.flex_adhesionside[f2] == 1 {
                    1.0
                } else {
                    -1.0
                };
                let dot2 = dot3(&con.ln, &nt);
                if sgn2 * dot2 <= IPC_ADH_SIDE_COS {
                    s2 = 0.0;
                }
            }

            let (sigma, da) = if s1 > s2 || (s1 == s2 && adh.da_flex[k1] >= adh.da_flex[k2]) {
                (s1, adh.da_flex[k1])
            } else {
                (s2, adh.da_flex[k2])
            };
            if !sigma.is_finite() || sigma <= 0.0 || da <= MJ_MINVAL || s0 >= da {
                continue;
            }
            let fmax = sigma * area;
            let dp = IPC_ADH_PEAK * da;
            let k_hard = fmax / dp;
            let k_soft = fmax / (da - dp);
            if !fmax.is_finite()
                || fmax <= 0.0
                || dp <= MJ_MINVAL
                || da - dp <= MJ_MINVAL
                || !k_hard.is_finite()
                || k_hard <= MJ_MINVAL
                || !k_soft.is_finite()
            {
                continue;
            }

            let slot = if use_2d { v * adh.nfd + k2 } else { v };
            let prev = best_c[slot];
            if prev >= 0 {
                let pu = idx(prev);
                if con.ld0 < aset[pu].ld0 {
                    adh_fmax[pu] = 0.0;
                    adh_da[pu] = 0.0;
                    best_c[slot] = to_i32(c);
                    adh_fmax[c] = fmax;
                    adh_da[c] = da;
                }
            } else {
                best_c[slot] = to_i32(c);
                adh_fmax[c] = fmax;
                adh_da[c] = da;
            }
        }
    }

    let _ = data.arena.free_stack(mark);
}

/// Detachment range of candidate `pair` if currently bonded and adhesive, `0` otherwise (`ipc_candAdhRange`).
#[inline]
#[allow(clippy::float_cmp)]
fn cand_adh_range(
    model: &MjModel,
    adh: Option<&IpcAdh>,
    flist: &[i32],
    pt2flex: &[i32],
    pt2vg: &[i32],
    pal: &[Real],
    pair: &FlexPair,
) -> Real {
    let Some(adh) = adh else {
        return 0.0;
    };
    if pair.pair_type == FlexPairType::FlexVertGeom {
        let v = idx(pair.idx[0]);
        let k = idx(pt2flex[v]);
        let f = idx(flist[k]);
        let Ok(g) = usize::try_from(pair.g) else {
            return 0.0;
        };
        if pal[idx(pt2vg[v])] == 0.0 || g >= mjsize_usize(model.ngeom) {
            return 0.0;
        }
        let p_f = model.flex_priority[f];
        let p_g = model.geom_priority[g];
        let da_f =
            if p_f >= p_g && model.flex_adhesion[f].is_finite() && model.flex_adhesion[f] > 0.0 {
                adh.da_flex[k]
            } else {
                0.0
            };
        let da_g =
            if p_g >= p_f && model.geom_adhesion[g].is_finite() && model.geom_adhesion[g] > 0.0 {
                adh_valid_range(model.geom_gap[g], adh.ghat)
            } else {
                0.0
            };
        return if da_f > da_g { da_f } else { da_g };
    }
    if pair.pair_type == FlexPairType::FlexVertTri {
        let v = idx(pair.idx[0]);
        if pal[idx(pt2vg[v])] == 0.0 {
            return 0.0;
        }
        if pal[idx(pt2vg[idx(pair.idx[1])])] == 0.0
            && pal[idx(pt2vg[idx(pair.idx[2])])] == 0.0
            && pal[idx(pt2vg[idx(pair.idx[3])])] == 0.0
        {
            return 0.0;
        }
        let k1 = idx(pt2flex[v]);
        let f1 = idx(flist[k1]);
        let k2 = idx(pt2flex[idx(pair.idx[1])]);
        let f2 = idx(flist[k2]);
        let p1 = model.flex_priority[f1];
        let p2 = model.flex_priority[f2];
        let mut da: Real = 0.0;
        if p1 >= p2
            && model.flex_adhesion[f1].is_finite()
            && model.flex_adhesion[f1] > 0.0
            && adh.da_flex[k1] > da
        {
            da = adh.da_flex[k1];
        }
        if p2 >= p1
            && model.flex_adhesion[f2].is_finite()
            && model.flex_adhesion[f2] > 0.0
            && adh.da_flex[k2] > da
        {
            da = adh.da_flex[k2];
        }
        return da;
    }
    0.0
}

/// Evaluate total merit objective at trial state `(wt, xt)` (`ipc_merit`).
fn merit(
    model: &MjModel,
    data: &mut MjData,
    xt: &[Real],
    wt: &[Real],
    own: &[bool],
    xfree: &[Real],
    h: Real,
    nefc_qp: usize,
    acon: &[IpcCon],
    adh_fmax: Option<&[Real]>,
    adh_da: Option<&[Real]>,
    sc: &mut MeritScratch,
) -> Real {
    let nv = mjsize_usize(model.nv);
    let mark = data.arena.mark_stack();
    stack_alloc_typed::<Real>(&mut data.arena, nv);
    reuse_zero(&mut sc.qacc, nv);
    tangent_qacc(model, data, wt, own, h, &mut sc.qacc);
    let g_cost = gauss_cost(model, data, &sc.qacc, h, &mut sc.da, &mut sc.mda);
    let e_cost = efc_cost(model, data, &sc.qacc, h, nefc_qp, &mut sc.jar);
    let c_cost = contact_cost(xt, xfree, acon);
    let a_cost = adhesion_cost(xt, xfree, acon, adh_fmax, adh_da);
    let total = g_cost + e_cost + c_cost + a_cost;
    let _ = data.arena.free_stack(mark);
    total
}

// ------------------------------ Friction, sparse rows & warm-start seeding ------------------------------

/// Surface-mixed Coulomb sliding friction coefficient of `con` (`ipc_pairFriction`).
fn pair_friction(model: &MjModel, con: &IpcCon, pt2flex: &[i32], flist: &[i32]) -> Real {
    let mut vv = [0_i32; 4];
    let nvv = pair_verts(&mut vv, &con.pair);
    let f1 = flist[idx(pt2flex[idx(vv[0])])];
    let f2 = flist[idx(pt2flex[idx(vv[nvv - 1])])];
    let mut condim = 0_i32;
    let mut solref = [0.0 as Real; MJ_NREF];
    let mut solimp = [0.0 as Real; MJ_NIMP];
    let mut fric = [0.0 as Real; 5];
    let mut adhesion: Real = 0.0;
    if matches!(
        con.pair.pair_type,
        FlexPairType::FlexVertTri | FlexPairType::FlexEdgeEdge
    ) {
        contact_param(
            model,
            &mut condim,
            &mut solref,
            &mut solimp,
            &mut fric,
            &mut adhesion,
            -1,
            -1,
            f1,
            f2,
        );
    } else {
        contact_param(
            model,
            &mut condim,
            &mut solref,
            &mut solimp,
            &mut fric,
            &mut adhesion,
            con.pair.g,
            -1,
            -1,
            f1,
        );
    }
    if condim >= 3 { fric[0] } else { 0.0 }
}

/// Insert or accumulate `x` at sorted unique column `c` of `(colind[..n], val[..n])` (`ipc_rowAdd`).
#[inline]
fn row_add(colind: &mut [i32], val: &mut [Real], n: usize, c: i32, x: Real) -> usize {
    let mut i = 0_usize;
    while i < n && colind[i] < c {
        i += 1;
    }
    if i < n && colind[i] == c {
        val[i] += x;
        return n;
    }
    let mut j = n;
    while j > i {
        colind[j] = colind[j - 1];
        val[j] = val[j - 1];
        j -= 1;
    }
    colind[i] = c;
    val[i] = x;
    n + 1
}

/// Find the `1D` chain element of flex `f` matching local vertices `(la, lb)` (`ipc_rodEdgeElem`).
fn rod_edge_elem(model: &MjModel, f: usize, la: i32, lb: i32) -> Option<usize> {
    let elem = &model.flex_elem[adr_or_zero(model.flex_elemdataadr[f])..];
    let elemnum = idx(model.flex_elemnum[f]);
    let tries = [rod_vert_elem(model, f, la), rod_vert_elem(model, f, lb)];
    for e_opt in tries.into_iter().flatten() {
        if e_opt < elemnum {
            let v0 = elem[2 * e_opt];
            let v1 = elem[2 * e_opt + 1];
            if (v0 == la && v1 == lb) || (v0 == lb && v1 == la) {
                return Some(e_opt);
            }
        }
    }
    None
}

/// Add the `DER` axial-twist lever-arm entry of `elem` on circular `1D` flex `f` (`ipc_addRodTwist`).
#[allow(clippy::float_cmp)]
fn add_rod_twist(
    model: &MjModel,
    data: &MjData,
    f: usize,
    elem: Option<usize>,
    nrm: &[Real; 3],
    t: &[Real; 3],
    colind: &mut [i32],
    val: &mut [Real],
    n: usize,
) -> usize {
    let Some(elem) = elem else {
        return n;
    };
    let (Some(jnt), sgn_chain) = rod_edge_twist_jnt(model, f, elem) else {
        return n;
    };
    let ebase = adr_or_zero(model.flex_elemdataadr[f]) + 2 * elem;
    let edata = &model.flex_elem[ebase..ebase + 2];
    let va = adr_or_zero(model.flex_vertadr[f]);
    let x1 = slice3(&data.flexvert_xpos, 3 * (va + idx(edata[1])));
    let x0 = slice3(&data.flexvert_xpos, 3 * (va + idx(edata[0])));
    let mut evec = sub3(&x1, &x0);
    if normalize3(&mut evec) < MJ_MINVAL {
        return n;
    }
    let e_cross_n = cross(&evec, nrm);
    let w = -i32_to_real(sgn_chain) * model.flex_radius[f] * dot3(&e_cross_n, t);
    if w == 0.0 {
        return n;
    }
    row_add(colind, val, n, model.jnt_dofadr[jnt], w)
}

/// Scatter interpolated-flex lattice node weights along `dir` into sorted unique sparse `DoF` row
/// `(colind, val)` (`ipc_addInterpRow`).
#[allow(clippy::float_cmp)]
fn add_interp_row(
    model: &MjModel,
    data: &MjData,
    con: &IpcCon,
    dir: &[Real; 3],
    scale: Real,
    flist: &[i32],
    pt2flex: &[i32],
    pt2vg: &[i32],
    inp: &IpcInterp,
    colind: &mut [i32],
    val: &mut [Real],
    mut n: usize,
) -> usize {
    let mut pnode = [0_i32; 4 * MJ_MAX_FLEX_INTERP_W];
    let mut pnw = [0.0 as Real; 4 * MJ_MAX_FLEX_INTERP_W];
    let mut npn = 0_usize;
    let lniv = idx(con.lniv);
    let liv = con_verts(con);
    for p in 0..lniv {
        let v = idx(liv[p]);
        let k = idx(pt2flex[v]);
        let n0_i = inp.fnadr[k];
        if n0_i < 0 {
            continue;
        }
        let n0 = idx(n0_i);
        let fk = idx(flist[k]);
        let mut cnode = [0_i32; MJ_MAX_FLEX_INTERP_W];
        let mut cweight = [0.0 as Real; MJ_MAX_FLEX_INTERP_W];
        let local_v = idx(pt2vg[v] - model.flex_vertadr[fk]);
        let nn = flex_vert_weights(model, fk, local_v, &mut cnode, &mut cweight);
        let lcw = con.lcw[p];
        for q in 0..nn {
            let w = lcw * cweight[q];
            if w == 0.0 {
                continue;
            }
            let ni = n0 + idx(cnode[q]);
            if inp.ndofadr[ni] < 0 && inp.npjnv[ni] <= 0 {
                continue;
            }
            npn = row_add(&mut pnode, &mut pnw, npn, to_i32(ni), w);
        }
    }
    for i in 0..npn {
        let w = pnw[i] * scale;
        if w == 0.0 {
            continue;
        }
        let ni = idx(pnode[i]);
        if inp.ndofadr[ni] >= 0 {
            let rot = slice9(&data.xmat, 9 * idx(inp.nbody[ni]));
            let rtd = mul_mat_t_vec3(&rot, dir);
            for (c, &rtd_c) in rtd.iter().enumerate() {
                n = row_add(colind, val, n, inp.ndofadr[ni] + to_i32(c), w * rtd_c);
            }
        } else if inp.npjnv[ni] > 0 {
            let nv_c = idx(inp.npjnv[ni]);
            let a0 = idx(inp.npjadr[ni]);
            for j in 0..nv_c {
                let mut dj: Real = 0.0;
                for c in 0..3 {
                    dj += dir[c] * inp.npjac[3 * a0 + c * nv_c + j];
                }
                n = row_add(colind, val, n, inp.npjdof[a0 + j], w * dj);
            }
        }
    }
    n
}

/// Assemble one sparse `DoF` row of `con` along world direction `t` (`ipc_tangentRow`).
fn tangent_row(
    model: &MjModel,
    data: &MjData,
    con: &IpcCon,
    t: &[Real; 3],
    dofadr: &[i32],
    pbody: &[i32],
    pjnv: &[i32],
    pjadr: &[i32],
    pjdof: &[i32],
    pjac: &[Real],
    flist: &[i32],
    pt2flex: &[i32],
    flist1d: Option<&[i32]>,
    pt2vg: &[i32],
    inp: Option<&IpcInterp>,
    colind: &mut [i32],
    val: &mut [Real],
) -> usize {
    let mut n = 0_usize;
    let lniv = idx(con.lniv);
    let liv = con_verts(con);
    for p in 0..lniv {
        let v = idx(liv[p]);
        if dofadr[v] >= 0 {
            let rot = slice9(&data.xmat, 9 * idx(pbody[v]));
            let rtt = mul_mat_t_vec3(&rot, t);
            for (k, &rtt_k) in rtt.iter().enumerate() {
                n = row_add(colind, val, n, dofadr[v] + to_i32(k), con.lcw[p] * rtt_k);
            }
        } else if pjnv[v] > 0 {
            let nv_c = idx(pjnv[v]);
            let a0 = idx(pjadr[v]);
            for j in 0..nv_c {
                let mut tj: Real = 0.0;
                for k in 0..3 {
                    tj += t[k] * pjac[3 * a0 + k * nv_c + j];
                }
                n = row_add(colind, val, n, pjdof[a0 + j], con.lcw[p] * tj);
            }
        }
    }
    if let Some(inp) = inp {
        n = add_interp_row(
            model, data, con, t, 1.0, flist, pt2flex, pt2vg, inp, colind, val, n,
        );
    }
    if let Some(flist1d) = flist1d {
        match con.pair.pair_type {
            FlexPairType::FlexVertTri | FlexPairType::FlexVertGeom => {
                let v = idx(con.pair.idx[0]);
                let f = idx(flist1d[idx(pt2flex[v])]);
                if model.flex_dim[f] == 1 && rod_has_twist(model, f) {
                    let elem = rod_vert_elem(model, f, pt2vg[v] - model.flex_vertadr[f]);
                    n = add_rod_twist(model, data, f, elem, &con.ln, t, colind, val, n);
                }
            }
            FlexPairType::FlexEdgeEdge => {
                for s in 0..2 {
                    let a = idx(con.pair.idx[2 * s]);
                    let b = idx(con.pair.idx[2 * s + 1]);
                    let f = idx(flist1d[idx(pt2flex[a])]);
                    if model.flex_dim[f] == 1 && rod_has_twist(model, f) {
                        let va = model.flex_vertadr[f];
                        let elem = rod_edge_elem(model, f, pt2vg[a] - va, pt2vg[b] - va);
                        n = add_rod_twist(model, data, f, elem, &con.ln, t, colind, val, n);
                    }
                }
            }
            FlexPairType::GeomEdgeEdge | FlexPairType::GeomCornerEdge => {
                let a = idx(con.pair.idx[1]);
                let b = idx(con.pair.idx[2]);
                let f = idx(flist1d[idx(pt2flex[a])]);
                if model.flex_dim[f] == 1 && rod_has_twist(model, f) {
                    let va = model.flex_vertadr[f];
                    let elem = rod_edge_elem(model, f, pt2vg[a] - va, pt2vg[b] - va);
                    n = add_rod_twist(model, data, f, elem, &con.ln, t, colind, val, n);
                }
            }
            FlexPairType::GeomCornerTri => {}
        }
    }
    n
}

/// Partition per-vertex normal load `data.flexvert_lambda` across resting pairs (`ipc_seedLambda`).
fn seed_lambda(
    data: &mut MjData,
    aset: &mut [IpcCon],
    pt2vg: &[i32],
    npt: usize,
    sc: &mut SeedLambdaScratch,
) {
    let naset = aset.len();
    if naset == 0 || npt == 0 {
        return;
    }
    let mark = data.arena.mark_stack();
    stack_alloc_typed::<u8>(&mut data.arena, naset);
    stack_alloc_typed::<Real>(&mut data.arena, npt);
    stack_alloc_typed::<Real>(&mut data.arena, npt);

    reuse_zero(&mut sc.eng, naset);
    reuse_zero(&mut sc.rem, npt);
    reuse_zero(&mut sc.wsum, npt);
    let eng = &mut sc.eng;
    let rem = &mut sc.rem;
    let wsum = &mut sc.wsum;
    for v in 0..npt {
        let lv = data.flexvert_lambda[idx(pt2vg[v])];
        rem[v] = if lv > 0.0 { lv } else { 0.0 };
    }

    for (c, con) in aset.iter_mut().enumerate() {
        con.lam = 0.0;
        if con.dup_rep >= 0 || dot3(&con.ln, &con.ln) < 0.25 {
            continue;
        }
        let mut smax: Real = 0.0;
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let lv = rem[idx(liv[p])];
            if lv > smax {
                smax = lv;
            }
        }
        if smax <= 0.0 {
            continue;
        }
        let delta = con.delta;
        if con.ld0 - delta > mju_max(f64_to_real(1e-3) * delta, smax / con.mu) {
            continue;
        }
        eng[c] = true;
        if matches!(
            con.pair.pair_type,
            FlexPairType::FlexVertTri | FlexPairType::FlexEdgeEdge
        ) {
            for p in 0..lniv {
                wsum[idx(liv[p])] += con.lcw[p].abs();
            }
        }
    }

    for (c, con) in aset.iter_mut().enumerate() {
        if !eng[c]
            || !matches!(
                con.pair.pair_type,
                FlexPairType::FlexVertTri | FlexPairType::FlexEdgeEdge
            )
        {
            continue;
        }
        let mut fpos: Real = 0.0;
        let mut fneg: Real = 0.0;
        let mut all_pos = true;
        let mut all_neg = true;
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let v = idx(liv[p]);
            let w = con.lcw[p];
            if w > f64_to_real(1e-6) {
                if rem[v] <= 0.0 {
                    all_pos = false;
                }
                if wsum[v] > 0.0 {
                    fpos += rem[v] * (w / wsum[v]);
                }
            } else if w < -f64_to_real(1e-6) {
                if rem[v] <= 0.0 {
                    all_neg = false;
                }
                if wsum[v] > 0.0 {
                    fneg += rem[v] * (-w / wsum[v]);
                }
            }
        }
        con.lam = if all_pos && all_neg {
            mju_min(fpos, fneg)
        } else if all_pos {
            fpos
        } else if all_neg {
            fneg
        } else {
            mju_max(fpos, fneg)
        };
    }

    for (c, con) in aset.iter().enumerate() {
        if !eng[c]
            || con.lam <= 0.0
            || !matches!(
                con.pair.pair_type,
                FlexPairType::FlexVertTri | FlexPairType::FlexEdgeEdge
            )
        {
            continue;
        }
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let v = idx(liv[p]);
            rem[v] = mju_max(0.0, rem[v] - con.lam * con.lcw[p].abs());
        }
    }

    wsum.fill(0.0);
    for (c, con) in aset.iter().enumerate() {
        if !eng[c]
            || matches!(
                con.pair.pair_type,
                FlexPairType::FlexVertTri | FlexPairType::FlexEdgeEdge
            )
        {
            continue;
        }
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            wsum[idx(liv[p])] += con.lcw[p].abs();
        }
    }

    for (c, con) in aset.iter_mut().enumerate() {
        if !eng[c]
            || matches!(
                con.pair.pair_type,
                FlexPairType::FlexVertTri | FlexPairType::FlexEdgeEdge
            )
        {
            continue;
        }
        let mut fn_val: Real = 0.0;
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let v = idx(liv[p]);
            let w = con.lcw[p].abs();
            if w > 0.0 && wsum[v] > 0.0 {
                fn_val += rem[v] * (w / wsum[v]);
            }
        }
        con.lam = fn_val;
    }

    let _ = data.arena.free_stack(mark);
}

/// Publish lagged Coulomb friction tangent rows into `data.efm_con_ind` / `data.efm_con_val` and
/// shift `data.efm_c`, returning the number of published rows (`ipc_friction`).
fn friction(
    model: &MjModel,
    data: &mut MjData,
    aset: &[IpcCon],
    dofadr: &[i32],
    pbody: &[i32],
    pjnv: &[i32],
    pjadr: &[i32],
    pjdof: &[i32],
    pjac: &[Real],
    pt2flex: &[i32],
    flist: &[i32],
    flist1d: Option<&[i32]>,
    pt2vg: &[i32],
    inp: Option<&IpcInterp>,
    adh_fmax: Option<&[Real]>,
    adh_da: Option<&[Real]>,
    sc: &mut FrictionScratch,
) -> usize {
    let h = model.opt.timestep;
    let nv = mjsize_usize(model.nv);
    let naset = aset.len();
    data.nefmcon = 0;
    data.nefmconK = 0;
    data.efm_conK.clear();
    if naset == 0 || data.efm_active == 0 {
        return 0;
    }

    stack_alloc_typed::<u8>(&mut data.arena, naset);
    stack_alloc_typed::<Real>(&mut data.arena, naset);
    let use_fn_eff = adh_fmax.is_some();
    if use_fn_eff {
        stack_alloc_typed::<Real>(&mut data.arena, naset);
        reuse_zero(&mut sc.fn_eff, naset);
    }

    reuse_zero(&mut sc.rest, naset);
    reuse_zero(&mut sc.mu, naset);
    let rest = &mut sc.rest;
    let mu = &mut sc.mu;
    let fn_eff = &mut sc.fn_eff;
    let mut len = 0_usize;

    for (c, con) in aset.iter().enumerate() {
        if con.dup_rep >= 0 || dot3(&con.ln, &con.ln) < 0.25 {
            continue;
        }
        let delta = con.delta;
        let s0 = con.ld0 - delta;
        let mut fn_val = if con.lam > 0.0 && s0 <= IPC_FRIC_REST * delta {
            con.lam
        } else {
            0.0
        };
        if let (Some(fmax_arr), Some(da_arr)) = (adh_fmax, adh_da)
            && fmax_arr[c] > 0.0
            && da_arr[c] > MJ_MINVAL
            && s0 < da_arr[c]
        {
            let dp = IPC_ADH_PEAK * da_arr[c];
            if dp > MJ_MINVAL && da_arr[c] - dp > MJ_MINVAL {
                let wadh = if s0 <= dp {
                    1.0
                } else {
                    (da_arr[c] - s0) / (da_arr[c] - dp)
                };
                fn_val += fmax_arr[c] * wadh;
            }
        }
        if fn_val <= 0.0 {
            continue;
        }
        mu[c] = pair_friction(model, con, pt2flex, flist);
        if mu[c] <= 0.0 {
            continue;
        }
        rest[c] = true;
        if use_fn_eff {
            fn_eff[c] = fn_val;
        }
        let mut n = 0_usize;
        let lniv = idx(con.lniv);
        let liv = con_verts(con);
        for p in 0..lniv {
            let v = idx(liv[p]);
            n += if dofadr[v] >= 0 {
                3
            } else if pjnv[v] > 0 {
                idx(pjnv[v])
            } else if let Some(ip) = inp {
                usize::try_from(ip.vxdof[v]).unwrap_or(0)
            } else {
                0
            };
        }
        if flist1d.is_some() {
            n += 2;
        }
        if n > nv {
            n = nv;
        }
        len += 2 * (2 + n);
    }

    if len == 0 {
        return 0;
    }

    stack_alloc_typed::<i32>(&mut data.arena, len);
    stack_alloc_typed::<Real>(&mut data.arena, len);
    let mut ind = core::mem::take(&mut data.efm_con_ind);
    let mut val = core::mem::take(&mut data.efm_con_val);
    reuse_zero(&mut ind, len);
    reuse_zero(&mut val, len);

    let mut adr = 0_usize;
    let mut nrow = 0_usize;
    for (c, con) in aset.iter().enumerate() {
        if !rest[c] {
            continue;
        }
        let fn_val = if use_fn_eff { fn_eff[c] } else { con.lam };
        let mut frame: [Real; 9] = [
            con.ln[0], con.ln[1], con.ln[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let _ = try_make_frame(&mut frame);

        let mut radr = [0_usize; 2];
        let mut rn = [0_usize; 2];
        let mut vt = [0.0 as Real; 2];
        for r in 0..2 {
            radr[r] = adr;
            let t_dir = slice3(&frame, 3 * (r + 1));
            rn[r] = tangent_row(
                model,
                data,
                con,
                &t_dir,
                dofadr,
                pbody,
                pjnv,
                pjadr,
                pjdof,
                pjac,
                flist,
                pt2flex,
                flist1d,
                pt2vg,
                inp,
                &mut ind[adr + 2..],
                &mut val[adr + 2..],
            );
            for a in 0..rn[r] {
                vt[r] += val[adr + 2 + a] * data.qvel[idx(ind[adr + 2 + a])];
            }
            if rn[r] > 0 {
                adr += 2 + rn[r];
            }
        }
        let cf = flex_contact_friction(
            mu[c],
            fn_val,
            (vt[0] * vt[0] + vt[1] * vt[1]).sqrt(),
            h * con.mu,
        );
        for r in 0..2 {
            if rn[r] == 0 {
                continue;
            }
            ind[radr[r]] = to_i32(rn[r]);
            ind[radr[r] + 1] = -1;
            val[radr[r]] = h * cf;
            val[radr[r] + 1] = 0.0;
            for a in 0..rn[r] {
                let col = idx(ind[radr[r] + 2 + a]);
                data.efm_c[col] -= cf * vt[r] * val[radr[r] + 2 + a];
            }
            nrow += 1;
        }
    }

    ind.truncate(adr);
    val.truncate(adr);
    data.efm_con_ind = ind;
    data.efm_con_val = val;
    data.nefmcon = to_i32(adr);
    if nrow > 0 {
        eff_con_k_reserve_stack(model, data);
    }
    nrow
}

// ------------------------------ Gap evaluation loops ------------------------------

/// Linearize all active-set pairs (`ld0`, `ln`, `lcw`, `lniv`) at configuration `x` (`ipc_gapLoop`).
fn gap_loop_active(
    model: &MjModel,
    data: &MjData,
    aset: &mut [IpcCon],
    x: &[Real],
    gv: &[Real],
    ge: &[Real],
    rad: &[Real],
) {
    let mut idv = [0_i32; 4];
    for w in aset.iter_mut() {
        let (gap, ni) = pair_gap(
            &w.pair,
            model,
            data,
            x,
            gv,
            ge,
            rad,
            &mut w.ln,
            &mut idv,
            &mut w.lcw,
            PAIR_GAP_INF,
        );
        w.ld0 = gap;
        w.lniv = to_i32(ni);
    }
}

/// Evaluate initial midsurface gaps `gap[c]` for candidate pairs `cand` at `x` (`ipc_gapLoop`).
fn gap_loop_cand(
    model: &MjModel,
    data: &MjData,
    cand: &[FlexPair],
    gap: &mut [Real],
    x: &[Real],
    gv: &[Real],
    ge: &[Real],
    rad: &[Real],
) {
    let mut nn = [0.0 as Real; 3];
    let mut cw = [0.0 as Real; 4];
    let mut idv = [0_i32; 4];
    for (c, pair) in cand.iter().enumerate() {
        let (g, _) = pair_gap(
            pair,
            model,
            data,
            x,
            gv,
            ge,
            rad,
            &mut nn,
            &mut idv,
            &mut cw,
            PAIR_GAP_INF,
        );
        gap[c] = g;
    }
}

// ------------------------------ Top-level IPC step ------------------------------

/// Advance `data` one discrete timestep using MuJoCo 4.1.1's barrier-free augmented-Lagrangian
/// `IPC` deformable contact solver (`mj_ipc`).
///
/// Owns the full position-level step for `IPC`-eligible flexes (`dim == 1` circular `DER` rods,
/// `dim == 2` shells, and interpolated `dim == 2`/`3` flexes) together with any appended
/// articulated kinematic trees, committing the verified intersection-free endpoint via
/// [`crate::forward::commit`].
///
/// # Panics
/// Panics if an `IPC` flex has free vertices parented under an articulated body, if an `IPC` flex
/// vertex or lattice node is attached to a moving kinematic chain containing non-slide joints, or
/// if `data.arena` cannot hold the initial active set (matching C `mjERROR`).
#[allow(clippy::float_cmp)]
pub fn ipc(model: &MjModel, data: &mut MjData) {
    with_slot::<IpcScratch, _>(data, SLOT_IPC, |data, sc| {
        ipc_inner(model, data, sc);
    });
}

#[allow(clippy::float_cmp)]
fn ipc_inner(model: &MjModel, data: &mut MjData, sc: &mut IpcScratch) {
    let con_num = data.timer[TimerType::Constraint as usize].number;
    let h = model.opt.timestep;
    let nflex = mjsize_usize(model.nflex);
    let nbody = mjsize_usize(model.nbody);
    let ntree = mjsize_usize(model.ntree);
    let ngeom = mjsize_usize(model.ngeom);
    let nv = mjsize_usize(model.nv);
    let nq = mjsize_usize(model.nq);

    let mut nfd = 0_usize;
    let mut has_interp = false;
    for i in 0..nflex {
        if ipc_owns_flex_flex(model, i, i) {
            nfd += 1;
            if model.flex_interp[i] != 0 {
                has_interp = true;
            }
        }
    }

    let outer_mark = data.arena.mark_stack();
    stack_alloc_typed::<i32>(&mut data.arena, nfd.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, nfd.max(1));
    if has_interp {
        stack_alloc_typed::<i32>(&mut data.arena, nfd);
    }

    reuse_zero(&mut sc.flist, nfd.max(1));
    reuse_zero(&mut sc.fxadr, nfd.max(1));
    if has_interp {
        reuse_fill(&mut sc.interp.fnadr, nfd, -1_i32);
    }
    let mut nfv = 0_usize;
    let mut nfn = 0_usize;
    let mut maxnode = 0_usize;
    let mut has1d = false;
    {
        let mut k = 0_usize;
        for i in 0..nflex {
            if ipc_owns_flex_flex(model, i, i) {
                sc.flist[k] = to_i32(i);
                sc.fxadr[k] = to_i32(nfv);
                nfv += idx(model.flex_vertnum[i]);
                if model.flex_dim[i] == 1 {
                    has1d = true;
                }
                if has_interp {
                    if model.flex_interp[i] != 0 {
                        sc.interp.fnadr[k] = to_i32(nfn);
                        let nn_i = idx(model.flex_nodenum[i]);
                        nfn += nn_i;
                        if nn_i > maxnode {
                            maxnode = nn_i;
                        }
                    } else {
                        sc.interp.fnadr[k] = -1;
                    }
                }
                k += 1;
            }
        }
    }
    let flist1d: Option<&[i32]> = has1d.then_some(&sc.flist[..nfd]);
    let ghat = IPC_GHAT;

    stack_alloc_typed::<i32>(&mut data.arena, nfv.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, nfv.max(1));
    reuse_zero(&mut sc.pt2vg, nfv.max(1));
    reuse_zero(&mut sc.pt2flex, nfv.max(1));
    for k in 0..nfd {
        let fi = idx(sc.flist[k]);
        let va_k = model.flex_vertadr[fi];
        let nv_k = idx(model.flex_vertnum[fi]);
        let off_k = idx(sc.fxadr[k]);
        for lv in 0..nv_k {
            sc.pt2vg[off_k + lv] = va_k + to_i32(lv);
            sc.pt2flex[off_k + lv] = to_i32(k);
        }
    }

    stack_alloc_typed::<u8>(&mut data.arena, nbody.max(1));
    reuse_zero(&mut sc.isflexvert, nbody.max(1));
    let npt = nfv;
    stack_alloc_typed::<i32>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<Real>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<Real>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, nbody.max(1));

    reuse_fill(&mut sc.dofadr, npt.max(1), -1_i32);
    reuse_fill(&mut sc.fidx, npt.max(1), -1_i32);
    reuse_zero(&mut sc.mass, npt.max(1));
    reuse_zero(&mut sc.rad, npt.max(1));
    reuse_fill(&mut sc.pbody, npt.max(1), -1_i32);
    reuse_zero(&mut sc.nvertbody, nbody.max(1));
    for f in 0..nflex {
        if model.flex_interp[f] != 0 {
            continue;
        }
        let va = adr_or_zero(model.flex_vertadr[f]);
        let nv_f = idx(model.flex_vertnum[f]);
        for lv in 0..nv_f {
            let vb = model.flex_vertbodyid[va + lv];
            if vb >= 0 {
                sc.nvertbody[idx(model.body_weldid[idx(vb)])] += 1;
            }
        }
    }

    if has_interp {
        stack_alloc_typed::<i32>(&mut data.arena, nbody.max(1));
        reuse_zero(&mut sc.nnodebody, nbody.max(1));
        if !model.flex_nodebodyid.is_empty() {
            for f in 0..nflex {
                if model.flex_interp[f] == 0 {
                    continue;
                }
                let na = adr_or_zero(model.flex_nodeadr[f]);
                let nn = idx(model.flex_nodenum[f]);
                for ln in 0..nn {
                    let nb = model.flex_nodebodyid[na + ln];
                    if nb >= 0 {
                        sc.nnodebody[idx(model.body_weldid[idx(nb)])] += 1;
                    }
                }
            }
        }
        let nfn_a = nfn.max(1);
        stack_alloc_typed::<Real>(&mut data.arena, 3 * nfn_a);
        stack_alloc_typed::<i32>(&mut data.arena, nfn_a);
        stack_alloc_typed::<i32>(&mut data.arena, nfn_a);
        stack_alloc_typed::<Real>(&mut data.arena, nfn_a);
        stack_alloc_typed::<Real>(&mut data.arena, nfn_a);
        stack_alloc_typed::<i32>(&mut data.arena, npt.max(1));

        reuse_zero(&mut sc.interp.nxold, 3 * nfn_a);
        reuse_zero(&mut sc.interp.nbody, nfn_a);
        reuse_fill(&mut sc.interp.ndofadr, nfn_a, -1_i32);
        reuse_zero(&mut sc.interp.nmass, nfn_a);
        reuse_zero(&mut sc.nemass, nfn_a);
        reuse_zero(&mut sc.interp.vxdof, npt.max(1));
    }

    let mut nfree = 0_i32;
    for k in 0..nfd {
        let fi = idx(sc.flist[k]);
        let rk = model.flex_radius[fi];
        let va_k = adr_or_zero(model.flex_vertadr[fi]);
        let nv_k = idx(model.flex_vertnum[fi]);
        let off_k = idx(sc.fxadr[k]);
        if model.flex_interp[fi] != 0 {
            for lv in 0..nv_k {
                let v = off_k + lv;
                sc.dofadr[v] = -1;
                sc.fidx[v] = -1;
                sc.mass[v] = 0.0;
                sc.rad[v] = rk;
                sc.pbody[v] = -1;
            }
            let na_k = adr_or_zero(model.flex_nodeadr[fi]);
            let nn_k = idx(model.flex_nodenum[fi]);
            let n0 = idx(sc.interp.fnadr[k]);
            flex_node_elastic_mass(
                model,
                data,
                fi,
                &mut sc.nemass[n0..n0 + nn_k],
                &mut sc.elastic_mass,
            );
            for ln in 0..nn_k {
                let ni = n0 + ln;
                let ng = na_k + ln;
                let nbid_i = model.flex_nodebodyid[ng];
                let nbid = idx(nbid_i);
                sc.interp.nbody[ni] = nbid_i;
                sc.interp.ndofadr[ni] = -1;
                sc.interp.nmass[ni] = 0.0;
                let npos = flex_node_pos(model, data, fi, ng);
                sc.interp.nxold[3 * ni..3 * ni + 3].copy_from_slice(&npos);
                let off_node = slice3(&model.flex_node, 3 * ng);
                let t = model.body_treeid[nbid];
                let slides = flex_body_simple(model, nbid)
                    && model.body_weldid[nbid] == nbid_i
                    && t >= 0
                    && model.tree_dofnum[idx(t)] == 3
                    && sc.nnodebody[nbid] == 1
                    && sc.nvertbody[nbid] == 0
                    && (model.flex_centered[fi]
                        || (off_node[0] == 0.0 && off_node[1] == 0.0 && off_node[2] == 0.0));
                if slides {
                    let da = model.body_dofadr[nbid];
                    let dau = idx(da);
                    sc.interp.ndofadr[ni] = da;
                    let m_diag_idx = idx(model.M_rowadr[dau]) + idx(model.M_rownnz[dau]) - 1;
                    sc.interp.nmass[ni] = data.M[m_diag_idx] + sc.nemass[ni];
                    sc.isflexvert[nbid] = true;
                }
            }
            continue;
        }
        for lv in 0..nv_k {
            let v = off_k + lv;
            let bid_i = model.flex_vertbodyid[va_k + lv];
            let bid = idx(bid_i);
            sc.dofadr[v] = -1;
            sc.fidx[v] = -1;
            sc.mass[v] = 0.0;
            sc.rad[v] = rk;
            sc.pbody[v] = bid_i;
            let ja_i = model.body_jntadr[bid];
            let lp = slice3(&model.flex_vert, 3 * (va_k + lv));
            let slides = model.body_jntnum[bid] == 3
                && ja_i >= 0
                && model.jnt_type[idx(ja_i)] == (JointType::Slide as i32)
                && model.jnt_type[idx(ja_i) + 1] == (JointType::Slide as i32)
                && model.jnt_type[idx(ja_i) + 2] == (JointType::Slide as i32)
                && sc.nvertbody[bid] == 1
                && (!has_interp || sc.nnodebody[bid] == 0)
                && lp[0] == 0.0
                && lp[1] == 0.0
                && lp[2] == 0.0;
            if slides {
                sc.dofadr[v] = model.body_dofadr[bid];
                sc.fidx[v] = nfree;
                nfree += 1;
                sc.mass[v] = flex_vert_mass(model, data, va_k + lv);
                sc.isflexvert[bid] = true;
            }
        }
    }

    stack_alloc_typed::<u8>(&mut data.arena, ntree.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, ntree.max(1));
    reuse_zero(&mut sc.isartictree, ntree.max(1));
    for b in 1..nbody {
        if model.body_dofnum[b] == 0 || sc.isflexvert[b] {
            continue;
        }
        let tid = idx(model.dof_treeid[idx(model.body_dofadr[b])]);
        sc.isartictree[tid] = true;
    }
    reuse_cap(&mut sc.atid, ntree.max(1));
    for t in 0..ntree {
        if sc.isartictree[t] {
            sc.atid.push(t);
        }
    }
    let na_artic = sc.atid.len();

    let nvv = nv.max(1);
    stack_alloc_typed::<u8>(&mut data.arena, nvv);
    stack_alloc_typed::<u8>(&mut data.arena, nvv);
    reuse_zero(&mut sc.own, nvv);
    reuse_zero(&mut sc.isflexdof, nvv);
    for v in 0..npt {
        if sc.dofadr[v] >= 0 {
            let da = idx(sc.dofadr[v]);
            for c in 0..3 {
                sc.own[da + c] = true;
                sc.isflexdof[da + c] = true;
            }
        }
    }
    if has_interp {
        for ni in 0..nfn {
            if sc.interp.ndofadr[ni] >= 0 {
                let da = idx(sc.interp.ndofadr[ni]);
                for c in 0..3 {
                    sc.own[da + c] = true;
                    sc.isflexdof[da + c] = true;
                }
            }
        }
    }
    for &t in &sc.atid {
        let t_adr = idx(model.tree_dofadr[t]);
        let t_num = idx(model.tree_dofnum[t]);
        for i in 0..t_num {
            sc.own[t_adr + i] = true;
        }
    }
    let nown = sc.own[..nv].iter().filter(|&&flag| flag).count();
    let nstate = nfv;

    stack_alloc_typed::<i32>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, npt.max(1));
    stack_alloc_typed::<u8>(&mut data.arena, ntree.max(1));
    stack_alloc_typed::<i32>(&mut data.arena, nvv);

    reuse_zero(&mut sc.pjnv, npt.max(1));
    reuse_fill(&mut sc.pjadr, npt.max(1), -1_i32);
    reuse_zero(&mut sc.apinned, ntree.max(1));
    reuse_zero(&mut sc.chain, nvv);
    let mut npj = 0_usize;
    let mut npa = 0_usize;
    let mut pjmax = 0_usize;
    for v in 0..npt {
        if has_interp && sc.interp.fnadr[idx(sc.pt2flex[v])] >= 0 {
            continue;
        }
        let pb = idx(sc.pbody[v]);
        let t_i = model.body_treeid[pb];
        if sc.dofadr[v] >= 0 {
            if t_i >= 0 && sc.isartictree[idx(t_i)] {
                let flex_id = idx(sc.flist[idx(sc.pt2flex[v])]);
                let fn_name = model.id2name(ObjType::Flex, flex_id).unwrap_or("");
                let _ = data.arena.free_stack(outer_mark);
                panic!(
                    "IPC mode: flex '{fn_name}' has free vertices under a jointed body; pin them or attach the flex to a static body"
                );
            }
            continue;
        }
        if t_i < 0 || !sc.isartictree[idx(t_i)] {
            continue;
        }
        let chain_len = body_chain(model, pb, &mut sc.chain);
        sc.pjnv[v] = to_i32(chain_len);
        if chain_len == 0 {
            continue;
        }
        for &dof_j in &sc.chain[..chain_len] {
            let jid = idx(model.dof_jntid[idx(dof_j)]);
            if model.jnt_type[jid] != (JointType::Slide as i32) {
                let flex_id = idx(sc.flist[idx(sc.pt2flex[v])]);
                let jn = model.id2name(ObjType::Joint, jid).unwrap_or("");
                let fn_name = model.id2name(ObjType::Flex, flex_id).unwrap_or("");
                let bn = model.id2name(ObjType::Body, pb).unwrap_or("");
                let _ = data.arena.free_stack(outer_mark);
                panic!(
                    "IPC mode: flex '{fn_name}' is pinned to body '{bn}', whose chain moves on joint '{jn}' (id {jid}), not a slide; pin flexes to static bodies or to bodies on slide joints only"
                );
            }
        }
        sc.apinned[idx(t_i)] = true;
        npj += chain_len;
        npa += 1;
        if chain_len > pjmax {
            pjmax = chain_len;
        }
    }

    let mut nnpj = 0_usize;
    let mut nnpa = 0_usize;
    if has_interp {
        let nfn_a = nfn.max(1);
        stack_alloc_typed::<i32>(&mut data.arena, nfn_a);
        stack_alloc_typed::<i32>(&mut data.arena, nfn_a);
        reuse_zero(&mut sc.interp.npjnv, nfn_a);
        reuse_fill(&mut sc.interp.npjadr, nfn_a, -1_i32);
        for k in 0..nfd {
            if sc.interp.fnadr[k] < 0 {
                continue;
            }
            let fi = idx(sc.flist[k]);
            let nn_k = idx(model.flex_nodenum[fi]);
            let n0 = idx(sc.interp.fnadr[k]);
            for ln in 0..nn_k {
                let ni = n0 + ln;
                if sc.interp.ndofadr[ni] >= 0 {
                    continue;
                }
                let nbid = idx(sc.interp.nbody[ni]);
                let t_i = model.body_treeid[nbid];
                if t_i < 0 || !sc.isartictree[idx(t_i)] {
                    continue;
                }
                let chain_len = body_chain(model, nbid, &mut sc.chain);
                sc.interp.npjnv[ni] = to_i32(chain_len);
                if chain_len == 0 {
                    continue;
                }
                for &dof_j in &sc.chain[..chain_len] {
                    let jid = idx(model.dof_jntid[idx(dof_j)]);
                    if model.jnt_type[jid] != (JointType::Slide as i32) {
                        let jn = model.id2name(ObjType::Joint, jid).unwrap_or("");
                        let fn_name = model.id2name(ObjType::Flex, fi).unwrap_or("");
                        let bn = model.id2name(ObjType::Body, nbid).unwrap_or("");
                        let _ = data.arena.free_stack(outer_mark);
                        panic!(
                            "IPC mode: flex '{fn_name}' has node on body '{bn}', whose chain moves on joint '{jn}' (id {jid}), not a slide; attach interpolated flexes to static bodies or to bodies on slide joints only"
                        );
                    }
                }
                sc.apinned[idx(t_i)] = true;
                nnpj += chain_len;
                nnpa += 1;
            }
        }
    }

    if npa > 0 || nnpa > 0 {
        stack_alloc_typed::<i32>(&mut data.arena, nbody);
        reuse_zero(&mut sc.npin, nbody.max(1));
        for v in 0..npt {
            if sc.pjnv[v] > 0 {
                sc.npin[idx(model.body_weldid[idx(sc.pbody[v])])] += 1;
            }
        }
        if has_interp {
            for ni in 0..nfn {
                if sc.interp.npjnv[ni] > 0 {
                    sc.npin[idx(model.body_weldid[idx(sc.interp.nbody[ni])])] += 1;
                }
            }
        }
        for v in 0..npt {
            if sc.pjnv[v] > 0 {
                let wb = idx(model.body_weldid[idx(sc.pbody[v])]);
                sc.mass[v] = model.body_subtreemass[wb] / i32_to_real(sc.npin[wb]);
            }
        }
        if has_interp {
            for ni in 0..nfn {
                if sc.interp.npjnv[ni] > 0 {
                    let nbid_i = sc.interp.nbody[ni];
                    let nbid = idx(nbid_i);
                    let wb_i = model.body_weldid[nbid];
                    let wb = idx(wb_i);
                    sc.interp.nmass[ni] = model.body_subtreemass[wb] / i32_to_real(sc.npin[wb]);
                    let ja_i = model.body_jntadr[nbid];
                    if wb_i == nbid_i
                        && model.body_dofnum[nbid] == 3
                        && model.body_jntnum[nbid] == 3
                        && ja_i >= 0
                        && model.jnt_type[idx(ja_i)] == (JointType::Slide as i32)
                        && model.jnt_type[idx(ja_i) + 1] == (JointType::Slide as i32)
                        && model.jnt_type[idx(ja_i) + 2] == (JointType::Slide as i32)
                        && sc.npin[wb] == 1
                    {
                        sc.interp.nmass[ni] += sc.nemass[ni];
                    }
                }
            }
        }
    }

    stack_alloc_typed::<i32>(&mut data.arena, npj.max(1));
    stack_alloc_typed::<Real>(&mut data.arena, if npj > 0 { 3 * npj } else { 1 });
    stack_alloc_typed::<Real>(&mut data.arena, if npt > 0 { 3 * npt } else { 1 });

    reuse_zero(&mut sc.pjdof, npj.max(1));
    reuse_zero(&mut sc.pjac, if npj > 0 { 3 * npj } else { 1 });
    reuse_zero(&mut sc.pvel, if npt > 0 { 3 * npt } else { 1 });
    {
        let mut adr = 0_usize;
        for v in 0..npt {
            if sc.pjnv[v] <= 0 {
                continue;
            }
            let pb = idx(sc.pbody[v]);
            let nv_c = body_chain(model, pb, &mut sc.chain);
            sc.pjadr[v] = to_i32(adr);
            sc.pjdof[adr..adr + nv_c].copy_from_slice(&sc.chain[..nv_c]);
            let pt = slice3(&data.flexvert_xpos, 3 * idx(sc.pt2vg[v]));
            jac_sparse(
                model,
                data,
                Some(&mut sc.pjac[3 * adr..3 * (adr + nv_c)]),
                None,
                &pt,
                pb,
                nv_c,
                &sc.chain[..nv_c],
                false,
            );
            for k in 0..3 {
                let mut s: Real = 0.0;
                for j in 0..nv_c {
                    s += sc.pjac[3 * adr + k * nv_c + j] * data.qvel[idx(sc.chain[j])];
                }
                sc.pvel[3 * v + k] = s;
            }
            adr += nv_c;
        }
    }

    if has_interp {
        stack_alloc_typed::<i32>(&mut data.arena, nnpj.max(1));
        stack_alloc_typed::<Real>(&mut data.arena, if nnpj > 0 { 3 * nnpj } else { 1 });
        stack_alloc_typed::<Real>(&mut data.arena, if maxnode > 0 { 3 * maxnode } else { 1 });
        stack_alloc_typed::<Real>(&mut data.arena, nfn.max(1));
        stack_alloc_typed::<Real>(&mut data.arena, npt.max(1));
        stack_alloc_typed::<u8>(&mut data.arena, nfd.max(1));

        reuse_zero(&mut sc.interp.npjdof, nnpj.max(1));
        reuse_zero(&mut sc.interp.npjac, if nnpj > 0 { 3 * nnpj } else { 1 });
        reuse_zero(
            &mut sc.interp.nxbuf,
            if maxnode > 0 { 3 * maxnode } else { 1 },
        );
        reuse_zero(&mut sc.interp.narea, nfn.max(1));
        reuse_zero(&mut sc.interp.varea, npt.max(1));
        reuse_zero(&mut sc.interp.fareadone, nfd.max(1));

        let mut adr = 0_usize;
        for ni in 0..nfn {
            if sc.interp.npjnv[ni] <= 0 {
                continue;
            }
            let nbid = idx(sc.interp.nbody[ni]);
            let nv_c = body_chain(model, nbid, &mut sc.chain);
            sc.interp.npjadr[ni] = to_i32(adr);
            sc.interp.npjdof[adr..adr + nv_c].copy_from_slice(&sc.chain[..nv_c]);
            let pt = slice3(&sc.interp.nxold, 3 * ni);
            jac_sparse(
                model,
                data,
                Some(&mut sc.interp.npjac[3 * adr..3 * (adr + nv_c)]),
                None,
                &pt,
                nbid,
                nv_c,
                &sc.chain[..nv_c],
                false,
            );
            adr += nv_c;
        }

        for k in 0..nfd {
            let n0_i = sc.interp.fnadr[k];
            if n0_i < 0 {
                continue;
            }
            let n0 = idx(n0_i);
            let fk = idx(sc.flist[k]);
            let nn_k = idx(model.flex_nodenum[fk]);
            for ln in 0..nn_k {
                let ni = n0 + ln;
                if sc.interp.ndofadr[ni] >= 0 {
                    let rot = slice9(&data.xmat, 9 * idx(sc.interp.nbody[ni]));
                    let qv = slice3(&data.qvel, idx(sc.interp.ndofadr[ni]));
                    let vel = mul_mat_vec3(&rot, &qv);
                    sc.interp.nxbuf[3 * ln..3 * ln + 3].copy_from_slice(&vel);
                } else if sc.interp.npjnv[ni] > 0 {
                    let nv_c = idx(sc.interp.npjnv[ni]);
                    let a0 = idx(sc.interp.npjadr[ni]);
                    for c in 0..3 {
                        let mut s: Real = 0.0;
                        for j in 0..nv_c {
                            s += sc.interp.npjac[3 * a0 + c * nv_c + j]
                                * data.qvel[idx(sc.interp.npjdof[a0 + j])];
                        }
                        sc.interp.nxbuf[3 * ln + c] = s;
                    }
                } else {
                    let mut z = [0.0 as Real; 3];
                    zero3(&mut z);
                    sc.interp.nxbuf[3 * ln..3 * ln + 3].copy_from_slice(&z);
                }
            }
            flex_interp_nodes(model, fk, &mut sc.interp.nxbuf[..3 * nn_k]);
            let off_k = 3 * idx(sc.fxadr[k]);
            let nv_k3 = 3 * idx(model.flex_vertnum[fk]);
            let _ = flex_interp_vert(
                model,
                fk,
                &sc.interp.nxbuf[..3 * nn_k],
                &mut sc.pvel[off_k..off_k + nv_k3],
            );

            let flex_dyn = (0..nn_k).any(|ln| {
                let ni = n0 + ln;
                sc.interp.ndofadr[ni] >= 0 || sc.interp.npjnv[ni] > 0
            });
            let nv_k = idx(model.flex_vertnum[fk]);
            let v_off = idx(sc.fxadr[k]);
            for lv in 0..nv_k {
                let v = v_off + lv;
                sc.interp.vxdof[v] = -1;
                if flex_dyn {
                    sc.fidx[v] = nfree;
                    nfree += 1;
                }
            }
        }

        let mut maxw = 8_usize;
        for k in 0..nfd {
            if sc.interp.fnadr[k] < 0 {
                continue;
            }
            let o = model.flex_interp[idx(sc.flist[k])];
            let w = if o < 0 {
                4
            } else {
                let ou = idx(o) + 1;
                ou * ou * ou
            };
            let w_capped = w.min(MJ_MAX_FLEX_INTERP_W);
            if w_capped > maxw {
                maxw = w_capped;
            }
        }

        sc.interp.nfd = nfd;
        sc.interp.maxw = maxw;
    }

    // Static-geom corner and edge sharp features.
    let mut gvcap = 1_usize;
    let mut gecap = 1_usize;
    for gi in 0..ngeom {
        if model.geom_contype[gi] == 0 && model.geom_conaffinity[gi] == 0 {
            continue;
        }
        if model.body_weldid[idx(model.geom_bodyid[gi])] != 0 {
            continue;
        }
        match GeomType::try_from(model.geom_type[gi]) {
            Ok(GeomType::Sphere) => {
                gvcap += 1;
            }
            Ok(GeomType::Capsule) => {
                gvcap += 2;
                gecap += 1;
            }
            Ok(GeomType::Box) => {
                gvcap += 8;
                gecap += 12;
            }
            Ok(GeomType::Mesh) => {
                let mid = idx(model.geom_dataid[gi]);
                gvcap += idx(model.mesh_vertnum[mid]);
                let pa = adr_or_zero(model.mesh_polyadr[mid]);
                let pn = idx(model.mesh_polynum[mid]);
                for p in 0..pn {
                    gecap += idx(model.mesh_polyvertnum[pa + p]);
                }
            }
            _ => {}
        }
    }

    stack_alloc_typed::<Real>(&mut data.arena, 3 * gvcap);
    stack_alloc_typed::<Real>(&mut data.arena, 6 * gecap);
    stack_alloc_typed::<i32>(&mut data.arena, gvcap);
    stack_alloc_typed::<i32>(&mut data.arena, gecap);

    let mut ngv = 0_usize;
    let mut nge = 0_usize;
    reuse_zero(&mut sc.gv, 3 * gvcap);
    reuse_zero(&mut sc.ge, 6 * gecap);
    reuse_zero(&mut sc.gvgeom, gvcap);
    reuse_zero(&mut sc.gegeom, gecap);
    for gi in 0..ngeom {
        if model.geom_contype[gi] == 0 && model.geom_conaffinity[gi] == 0 {
            continue;
        }
        if model.body_weldid[idx(model.geom_bodyid[gi])] != 0 {
            continue;
        }
        let nv0 = ngv;
        let ne0 = nge;
        let gpos = slice3(&data.geom_xpos, 3 * gi);
        let gmat = slice9(&data.geom_xmat, 9 * gi);
        ngv += geom_verts(model, gi, &gpos, &gmat, &mut sc.gv[3 * ngv..]);
        nge += geom_edges(model, gi, &gpos, &gmat, &mut sc.ge[6 * nge..]);
        sc.gvgeom[nv0..ngv].fill(to_i32(gi));
        sc.gegeom[ne0..nge].fill(to_i32(gi));
    }

    // End-velocity tangents over model DoFs and world point buffers.
    stack_alloc_typed::<Real>(&mut data.arena, nvv);
    stack_alloc_typed::<Real>(&mut data.arena, nvv);
    stack_alloc_typed::<Real>(&mut data.arena, nvv);
    stack_alloc_typed::<Real>(&mut data.arena, nvv);
    stack_alloc_typed::<Real>(&mut data.arena, nvv);
    stack_alloc_typed::<Real>(&mut data.arena, nvv);
    stack_alloc_typed::<Real>(&mut data.arena, nvv);
    stack_alloc_typed::<Real>(&mut data.arena, nq.max(1));

    reuse_zero(&mut sc.w, nvv);
    reuse_zero(&mut sc.wfree, nvv);
    reuse_zero(&mut sc.wtil, nvv);
    reuse_zero(&mut sc.wn, nvv);
    reuse_zero(&mut sc.wprop, nvv);
    reuse_zero(&mut sc.ddw, nvv);
    reuse_zero(&mut sc.wtmp, nvv);
    reuse_zero(&mut sc.qn_a, nq.max(1));
    copy(&mut sc.qn_a[..nq], &data.qpos[..nq]);
    for i in 0..nv {
        sc.wtil[i] = if sc.own[i] {
            data.qvel[i] + h * data.qacc_smooth[i]
        } else {
            0.0
        };
    }

    stack_alloc_typed::<Real>(&mut data.arena, 3 * nstate);
    stack_alloc_typed::<Real>(&mut data.arena, 3 * nstate);
    stack_alloc_typed::<Real>(&mut data.arena, 3 * nstate);
    stack_alloc_typed::<Real>(&mut data.arena, 3 * nstate);
    stack_alloc_typed::<Real>(&mut data.arena, 3 * nstate);
    stack_alloc_typed::<Real>(&mut data.arena, 3 * nstate);
    stack_alloc_typed::<Real>(&mut data.arena, 3 * nstate);
    stack_alloc_typed::<Real>(&mut data.arena, nv);

    reuse_zero(&mut sc.x, 3 * nstate);
    reuse_zero(&mut sc.xfree, 3 * nstate);
    reuse_zero(&mut sc.xtil, 3 * nstate);
    reuse_zero(&mut sc.xold, 3 * nstate);
    reuse_zero(&mut sc.xn, 3 * nstate);
    reuse_zero(&mut sc.xprop, 3 * nstate);
    reuse_zero(&mut sc.dxp, 3 * nstate);
    reuse_zero(&mut sc.qfrc_rows, nv);

    for v in 0..npt {
        let vg = idx(sc.pt2vg[v]);
        sc.xold[3 * v..3 * v + 3].copy_from_slice(&data.flexvert_xpos[3 * vg..3 * vg + 3]);
    }
    points(
        model,
        data,
        &sc.wtil,
        &sc.xold,
        &sc.qn_a,
        h,
        npt,
        &sc.dofadr,
        &sc.pbody,
        &sc.pjnv,
        &sc.pt2vg,
        npa,
        &sc.own,
        &sc.isflexdof,
        &mut sc.wtmp,
        &sc.flist,
        &sc.fxadr,
        has_interp.then_some(&mut sc.interp),
        &mut sc.xtil,
    );
    if npa == 0 {
        sc.x.copy_from_slice(&sc.xold);
    } else {
        points(
            model,
            data,
            &sc.w,
            &sc.xold,
            &sc.qn_a,
            h,
            npt,
            &sc.dofadr,
            &sc.pbody,
            &sc.pjnv,
            &sc.pt2vg,
            npa,
            &sc.own,
            &sc.isflexdof,
            &mut sc.wtmp,
            &sc.flist,
            &sc.fxadr,
            has_interp.then_some(&mut sc.interp),
            &mut sc.x,
        );
    }

    let ih2 = 1.0 / (h * h);
    stack_alloc_typed::<u8>(&mut data.arena, npt.max(1));
    reuse_zero(&mut sc.ageload, npt.max(1));

    // Per-step adhesion initialization.
    let mut has_adh = false;
    for k in 0..nfd {
        let sigma = model.flex_adhesion[idx(sc.flist[k])];
        if sigma.is_finite() && sigma > 0.0 {
            has_adh = true;
            break;
        }
    }
    let mut da_geom_max: Real = 0.0;
    let mut min_adh_da: Real = 0.0;
    if nfd > 0 && model.flg_adhesion {
        for gi in 0..ngeom {
            if model.geom_contype[gi] == 0 && model.geom_conaffinity[gi] == 0 {
                continue;
            }
            if model.body_weldid[idx(model.geom_bodyid[gi])] != 0 {
                continue;
            }
            let g_adh = model.geom_adhesion[gi];
            if g_adh.is_finite() && g_adh > 0.0 {
                let da_g = adh_valid_range(model.geom_gap[gi], ghat);
                if da_g > 0.0 {
                    has_adh = true;
                    if da_g > da_geom_max {
                        da_geom_max = da_g;
                    }
                    if min_adh_da == 0.0 || da_g < min_adh_da {
                        min_adh_da = da_g;
                    }
                }
            }
        }
    }

    let mut cand_ghat = ghat;
    let mut thresh = 3.0 * ghat;
    let mut thresh_geom = ghat;
    if has_adh {
        stack_alloc_typed::<Real>(&mut data.arena, nfd.max(1));
        stack_alloc_typed::<Real>(&mut data.arena, npt.max(1));
        stack_alloc_typed::<Real>(&mut data.arena, if npt > 0 { 3 * npt } else { 1 });
        stack_alloc_typed::<Real>(&mut data.arena, npt.max(1));

        reuse_zero(&mut sc.adh.da_flex, nfd.max(1));
        reuse_zero(&mut sc.adh.varea, npt.max(1));
        reuse_zero(&mut sc.adh.vnrm, if npt > 0 { 3 * npt } else { 1 });
        reuse_zero(&mut sc.crad_adh, npt.max(1));

        for k in 0..nfd {
            let fi = idx(sc.flist[k]);
            let nv_k = idx(model.flex_vertnum[fi]);
            let off = idx(sc.fxadr[k]);
            if model.flex_dim[fi] >= 2 {
                flex_vert_area(model, fi, &mut sc.adh.varea[off..off + nv_k], true);
            } else {
                sc.adh.varea[off..off + nv_k].fill(0.0);
            }
            let mut da: Real = 0.0;
            let sigma = model.flex_adhesion[fi];
            if sigma.is_finite() && sigma > 0.0 {
                da = adh_valid_range(model.flex_gap[fi], ghat);
                if da > 0.0 && (min_adh_da == 0.0 || da < min_adh_da) {
                    min_adh_da = da;
                }
            }
            sc.adh.da_flex[k] = da;
        }

        sc.adh.nfd = nfd;
        sc.adh.npt = npt;
        sc.adh.has1d = has1d;
        sc.adh.ghat = ghat;
        sc.adh.da_geom_max = da_geom_max;
        adh_update_reach(
            model,
            &sc.adh,
            &sc.flist,
            &sc.fxadr,
            &sc.rad,
            &data.flexvert_lambda,
            &mut sc.crad_adh,
            &mut cand_ghat,
            &mut thresh,
            &mut thresh_geom,
        );
    }

    // Initial broadphase query and persistent active-set arena reservation.
    let mut ctopo = cand_topo_init(
        model,
        data,
        nfv,
        &sc.fidx,
        Some(&sc.pjnv),
        &sc.flist,
        &sc.fxadr,
        nfd,
    );
    candidates_topo_into(
        model,
        data,
        &sc.x,
        &sc.gv,
        &sc.ge,
        &sc.gvgeom,
        &sc.gegeom,
        ngv,
        nge,
        if has_adh { &sc.crad_adh } else { &sc.rad },
        thresh,
        thresh_geom,
        &sc.xold,
        &sc.xtil,
        cand_ghat,
        nfv,
        npt,
        &sc.fidx,
        Some(&sc.pjnv),
        &sc.flist,
        &sc.fxadr,
        nfd,
        &sc.pt2flex,
        &mut ctopo,
        &mut sc.cand_pairs,
    );

    if sc.cand_pairs.is_empty() {
        for i in 0..nv {
            if sc.isflexdof[i] {
                sc.w[i] = sc.wtil[i];
            }
        }
        if na_artic == 0 {
            sc.x.copy_from_slice(&sc.xtil);
        } else {
            points(
                model,
                data,
                &sc.w,
                &sc.xold,
                &sc.qn_a,
                h,
                npt,
                &sc.dofadr,
                &sc.pbody,
                &sc.pjnv,
                &sc.pt2vg,
                npa,
                &sc.own,
                &sc.isflexdof,
                &mut sc.wtmp,
                &sc.flist,
                &sc.fxadr,
                has_interp.then_some(&mut sc.interp),
                &mut sc.x,
            );
        }
    }

    let init_naset = sc.cand_pairs.len();
    let Ok(aset_span) = data.arena.alloc_arena(
        init_naset.max(1) * size_of::<IpcCon>(),
        align_of::<IpcCon>(),
    ) else {
        let _ = data.arena.free_stack(outer_mark);
        panic!(
            "arena too small for the IPC active set ({init_naset} pairs): increase the model's memory"
        );
    };
    let aset_off = aset_span.offset();
    reuse_cap(&mut sc.aset, init_naset);
    for &pair in &sc.cand_pairs {
        let mut a0 = IpcCon::from_pair(pair);
        a0.cnt = con_age(&a0, &data.flexvert_conage, &sc.pt2vg);
        sc.aset.push(a0);
    }
    sc.xfree.copy_from_slice(&sc.xold);

    let mut has_saved_smooth = false;
    let mut has_adh0 = false;

    if !sc.aset.is_empty() {
        let naset0 = sc.aset.len();
        ensure_interp_verts(
            model,
            has_interp.then_some(&mut sc.interp),
            &sc.aset,
            &sc.flist,
            &sc.fxadr,
            &sc.pt2flex,
            &sc.pt2vg,
            &mut sc.mass,
        );
        init_pair_params(
            model,
            &mut sc.aset,
            &sc.mass,
            &sc.rad,
            ghat,
            &sc.pt2flex,
            flist1d,
        );
        gap_loop_active(
            model,
            data,
            &mut sc.aset,
            &sc.xfree,
            &sc.gv,
            &sc.ge,
            &sc.rad,
        );
        seam_dedup(data, &mut sc.aset, &mut sc.seam);
        update_active_area_mass(
            model,
            data,
            has_interp.then_some(&mut sc.interp),
            &mut sc.aset,
            &sc.flist,
            &sc.pt2flex,
            &sc.pt2vg,
            npt,
            nfn,
            &mut sc.mass,
            &mut sc.area_mass,
        );
        seed_lambda(data, &mut sc.aset, &sc.pt2vg, npt, &mut sc.seed_lam);
        if data.efm_active != 0 && nv > 0 {
            stack_alloc_typed::<Real>(&mut data.arena, nv);
            stack_alloc_typed::<Real>(&mut data.arena, nv);
            reuse_slice(&mut sc.efm_c_saved, &data.efm_c[..nv]);
            reuse_slice(&mut sc.qacc_smooth_saved, &data.qacc_smooth[..nv]);
            has_saved_smooth = true;
        }
        if has_adh {
            stack_alloc_typed::<Real>(&mut data.arena, naset0);
            stack_alloc_typed::<Real>(&mut data.arena, naset0);
            reuse_zero(&mut sc.adh_fmax, naset0);
            reuse_zero(&mut sc.adh_da, naset0);
            build_adh_params(
                model,
                data,
                &mut sc.adh,
                &sc.flist,
                &sc.fxadr,
                &sc.pt2flex,
                &sc.pt2vg,
                &sc.rad,
                &sc.aset,
                &sc.xfree,
                &mut sc.adh_fmax,
                &mut sc.adh_da,
                &mut sc.adh_best_c,
            );
            has_adh0 = true;
        }
        let nrow_fric = friction(
            model,
            data,
            &sc.aset,
            &sc.dofadr,
            &sc.pbody,
            &sc.pjnv,
            &sc.pjadr,
            &sc.pjdof,
            &sc.pjac,
            &sc.pt2flex,
            &sc.flist,
            flist1d,
            &sc.pt2vg,
            has_interp.then_some(&sc.interp),
            has_adh0.then_some(sc.adh_fmax.as_slice()),
            has_adh0.then_some(sc.adh_da.as_slice()),
            &mut sc.fric,
        );
        if nrow_fric > 0 {
            {
                let fric_mark = data.arena.mark_stack();
                stack_alloc_typed::<Real>(&mut data.arena, nv);
                reuse_zero(&mut sc.qfrc_eff, nv);
                add(&mut sc.qfrc_eff, &data.qfrc_smooth[..nv], &data.efm_c[..nv]);
                if data.efm_ca.len() >= nv {
                    add_to(&mut sc.qfrc_eff, &data.efm_ca[..nv]);
                }
                let mut qacc_smooth = core::mem::take(&mut data.qacc_smooth);
                eff_solve(model, data, &mut qacc_smooth[..nv], &sc.qfrc_eff);
                data.qacc_smooth = qacc_smooth;
                let _ = data.arena.free_stack(fric_mark);
            }
            for i in 0..nv {
                sc.wtil[i] = if sc.own[i] {
                    data.qvel[i] + h * data.qacc_smooth[i]
                } else {
                    0.0
                };
            }
            points(
                model,
                data,
                &sc.wtil,
                &sc.xold,
                &sc.qn_a,
                h,
                npt,
                &sc.dofadr,
                &sc.pbody,
                &sc.pjnv,
                &sc.pt2vg,
                npa,
                &sc.own,
                &sc.isflexdof,
                &mut sc.wtmp,
                &sc.flist,
                &sc.fxadr,
                has_interp.then_some(&mut sc.interp),
                &mut sc.xtil,
            );
            if npa == 0 {
                sc.x.copy_from_slice(&sc.xold);
            } else {
                points(
                    model,
                    data,
                    &sc.w,
                    &sc.xold,
                    &sc.qn_a,
                    h,
                    npt,
                    &sc.dofadr,
                    &sc.pbody,
                    &sc.pjnv,
                    &sc.pt2vg,
                    npa,
                    &sc.own,
                    &sc.isflexdof,
                    &mut sc.wtmp,
                    &sc.flist,
                    &sc.fxadr,
                    has_interp.then_some(&mut sc.interp),
                    &mut sc.x,
                );
            }
        } else {
            has_saved_smooth = false;
        }
    }

    if has_adh && nv > 0 {
        stack_alloc_typed::<Real>(&mut data.arena, nv);
        reuse_slice(&mut sc.qacc_smooth_base, &data.qacc_smooth[..nv]);
        if data.efm_active != 0 {
            stack_alloc_typed::<Real>(&mut data.arena, nv);
            reuse_slice(&mut sc.efm_c_base, &data.efm_c[..nv]);
        } else {
            stack_alloc_typed::<Real>(&mut data.arena, nv);
            reuse_slice(&mut sc.qfrc_smooth_base, &data.qfrc_smooth[..nv]);
        }
    }

    // Outer augmented-Lagrangian loop.
    let mut beta: Real = 0.0;
    let inner_cap = 1_usize;
    let outer_cap = 1024_usize;
    let mut stall = 0_i32;
    let mut hold_1d = 0_i32;
    let mut last_ls_alpha: Real = 1.0;
    let mut nefc_qp;

    for outer in 0..outer_cap {
        if nown == 0 {
            break;
        }
        if outer > 0 {
            gap_loop_active(
                model,
                data,
                &mut sc.aset,
                &sc.xfree,
                &sc.gv,
                &sc.ge,
                &sc.rad,
            );
            seam_dedup(data, &mut sc.aset, &mut sc.seam);
            update_active_area_mass(
                model,
                data,
                has_interp.then_some(&mut sc.interp),
                &mut sc.aset,
                &sc.flist,
                &sc.pt2flex,
                &sc.pt2vg,
                npt,
                nfn,
                &mut sc.mass,
                &mut sc.area_mass,
            );
        }

        let wncon = sc.aset.len();
        let mut has_active_adh = false;
        let adh_outer_mark = has_adh.then(|| data.arena.mark_stack());
        let mut has_adh_cur = false;
        let mut has_qfrc_soft = false;
        let mut nsoft = 0_usize;

        if has_adh && wncon > 0 {
            if outer == 0 && has_adh0 {
                has_adh0 = false;
                has_adh_cur = true;
            } else {
                stack_alloc_typed::<Real>(&mut data.arena, wncon);
                stack_alloc_typed::<Real>(&mut data.arena, wncon);
                reuse_zero(&mut sc.adh_fmax, wncon);
                reuse_zero(&mut sc.adh_da, wncon);
                build_adh_params(
                    model,
                    data,
                    &mut sc.adh,
                    &sc.flist,
                    &sc.fxadr,
                    &sc.pt2flex,
                    &sc.pt2vg,
                    &sc.rad,
                    &sc.aset,
                    &sc.xfree,
                    &mut sc.adh_fmax,
                    &mut sc.adh_da,
                    &mut sc.adh_best_c,
                );
                has_adh_cur = true;
            }

            let mut soft_mark = data.arena.mark_stack();
            stack_alloc_typed::<i32>(&mut data.arena, nvv);
            stack_alloc_typed::<Real>(&mut data.arena, nvv);
            reuse_zero(&mut sc.tcol, nvv);
            reuse_zero(&mut sc.tval, nvv);

            for (c, con) in sc.aset.iter().enumerate() {
                if sc.adh_fmax[c] <= 0.0 || sc.adh_da[c] <= MJ_MINVAL {
                    continue;
                }
                let delta = pair_standoff(model, &sc.pt2flex, flist1d, &con.pair, &sc.rad, ghat);
                let s0 = con.ld0 - delta;
                if s0 < sc.adh_da[c] {
                    has_active_adh = true;
                }
                let dp = IPC_ADH_PEAK * sc.adh_da[c];
                if dp > MJ_MINVAL && sc.adh_da[c] - dp > MJ_MINVAL && s0 > dp && s0 < sc.adh_da[c] {
                    if !has_qfrc_soft {
                        let _ = data.arena.free_stack(soft_mark);
                        stack_alloc_typed::<Real>(&mut data.arena, nvv);
                        reuse_zero(&mut sc.qfrc_soft, nvv);
                        has_qfrc_soft = true;
                        soft_mark = data.arena.mark_stack();
                        stack_alloc_typed::<i32>(&mut data.arena, nvv);
                        stack_alloc_typed::<Real>(&mut data.arena, nvv);
                    }
                    let f0 = sc.adh_fmax[c] * (sc.adh_da[c] - s0) / (sc.adh_da[c] - dp);
                    let rn = tangent_row(
                        model,
                        data,
                        con,
                        &con.ln,
                        &sc.dofadr,
                        &sc.pbody,
                        &sc.pjnv,
                        &sc.pjadr,
                        &sc.pjdof,
                        &sc.pjac,
                        &sc.flist,
                        &sc.pt2flex,
                        None,
                        &sc.pt2vg,
                        has_interp.then_some(&sc.interp),
                        &mut sc.tcol,
                        &mut sc.tval,
                    );
                    for a in 0..rn {
                        sc.qfrc_soft[idx(sc.tcol[a])] -= f0 * sc.tval[a];
                    }
                    nsoft += 1;
                }
            }
            let _ = data.arena.free_stack(soft_mark);
        }

        let mut newton_converged_out = false;
        for _it in 0..inner_cap {
            if nown == 0 {
                break;
            }
            let nacon = wncon;
            {
                let row_mult: usize = if has_adh { 2 } else { 1 };
                let max_num = max_num_elems();
                let max_cap = max_num / (3 * IPC_NPT as u64);
                assert!(
                    (nacon as u64) <= (max_cap - 1) / (row_mult as u64),
                    "IPC active set too large for inner solve ({nacon} pairs)"
                );
                let cap = row_mult * nacon + 1;
                let mut xcap_u64 = 1_u64;
                if pjmax > 0 || has_interp {
                    for con in &sc.aset[..nacon] {
                        let mut pn = 0_usize;
                        let lniv = idx(con.lniv);
                        let liv = con_verts(con);
                        for p in 0..lniv {
                            let v = idx(liv[p]);
                            let vx = if has_interp {
                                usize::try_from(sc.interp.vxdof[v]).unwrap_or(0)
                            } else {
                                0
                            };
                            pn += idx(sc.pjnv[v]) + vx;
                        }
                        if pn > nv {
                            pn = nv;
                        }
                        let add = (row_mult as u64) * (pn as u64);
                        assert!(
                            add <= max_num - xcap_u64,
                            "IPC extra Jacobian columns overflow"
                        );
                        xcap_u64 += add;
                    }
                }
                let xcap = usize::try_from(xcap_u64).expect("validated xcap");

                let inner_mark = data.arena.mark_stack();
                stack_alloc_typed::<i32>(&mut data.arena, cap);
                stack_alloc_typed::<i32>(&mut data.arena, IPC_NPT * cap);
                stack_alloc_typed::<Real>(&mut data.arena, 3 * IPC_NPT * cap);
                stack_alloc_typed::<Real>(&mut data.arena, cap);
                stack_alloc_typed::<Real>(&mut data.arena, cap);
                stack_alloc_typed::<i32>(&mut data.arena, cap);
                stack_alloc_typed::<i32>(&mut data.arena, cap);
                stack_alloc_typed::<i32>(&mut data.arena, xcap);
                stack_alloc_typed::<Real>(&mut data.arena, xcap);

                reuse_zero(&mut sc.esnpt, cap);
                reuse_zero(&mut sc.esbase, IPC_NPT * cap);
                reuse_zero(&mut sc.esw, 3 * IPC_NPT * cap);
                reuse_zero(&mut sc.es_d, cap);
                reuse_zero(&mut sc.esref, cap);
                reuse_zero(&mut sc.esxadr, cap);
                reuse_zero(&mut sc.esxnum, cap);
                reuse_zero(&mut sc.esxdof, xcap);
                reuse_zero(&mut sc.esxval, xcap);
                let h2 = 1.0 / ih2;

                if nsoft > 0 && nv > 0 && has_qfrc_soft {
                    if data.efm_active != 0 {
                        add_to(&mut data.efm_c[..nv], &sc.qfrc_soft[..nv]);
                        let eff_mark = data.arena.mark_stack();
                        stack_alloc_typed::<Real>(&mut data.arena, nv);
                        reuse_zero(&mut sc.qfrc_eff, nv);
                        add(&mut sc.qfrc_eff, &data.qfrc_smooth[..nv], &data.efm_c[..nv]);
                        if data.efm_ca.len() >= nv {
                            add_to(&mut sc.qfrc_eff, &data.efm_ca[..nv]);
                        }
                        let mut qacc_smooth = core::mem::take(&mut data.qacc_smooth);
                        eff_solve(model, data, &mut qacc_smooth[..nv], &sc.qfrc_eff);
                        data.qacc_smooth = qacc_smooth;
                        let _ = data.arena.free_stack(eff_mark);
                    } else {
                        add_to(&mut data.qfrc_smooth[..nv], &sc.qfrc_soft[..nv]);
                        let mut qacc_smooth = core::mem::take(&mut data.qacc_smooth);
                        solve_m(
                            model,
                            data,
                            &mut qacc_smooth[..nv],
                            &data.qfrc_smooth[..nv],
                            1,
                        );
                        data.qacc_smooth = qacc_smooth;
                    }
                }

                let x_at_xfree = outer == 0 && !sc.aset.is_empty() && npa == 0;
                stack_alloc_typed::<u8>(&mut data.arena, nacon + 1);
                if has_adh {
                    stack_alloc_typed::<u8>(&mut data.arena, nacon + 1);
                }
                reuse_zero(&mut sc.inws, nacon + 1);
                if has_adh {
                    reuse_zero(&mut sc.inws_adh, nacon + 1);
                }

                for (c, con) in sc.aset[..nacon].iter().enumerate() {
                    if con.dup_rep >= 0 {
                        continue;
                    }
                    let s0 = con.ld0 - con.delta;
                    let mut rbase = s0;
                    if con.lam != 0.0 {
                        rbase -= con.lam / con.mu;
                    }
                    let mut dtil: Real = 0.0;
                    let lniv = idx(con.lniv);
                    let liv = con_verts(con);
                    for p in 0..lniv {
                        let v = idx(liv[p]);
                        for k in 0..3 {
                            dtil +=
                                con.lcw[p] * con.ln[k] * (sc.xtil[3 * v + k] - sc.xfree[3 * v + k]);
                        }
                    }
                    let mut dx_cur: Real = 0.0;
                    if !x_at_xfree {
                        for p in 0..lniv {
                            let v = idx(liv[p]);
                            for k in 0..3 {
                                dx_cur += con.lcw[p]
                                    * con.ln[k]
                                    * (sc.x[3 * v + k] - sc.xfree[3 * v + k]);
                            }
                        }
                    }
                    sc.inws[c] = rbase + dtil < 0.0 || rbase + dx_cur < 0.0;
                    if has_adh && has_adh_cur && sc.adh_fmax[c] > 0.0 && sc.adh_da[c] > 0.0 {
                        let dp = IPC_ADH_PEAK * sc.adh_da[c];
                        if s0 <= dp && (s0 > 0.0 || s0 + dtil > 0.0 || s0 + dx_cur > 0.0) {
                            sc.inws_adh[c] = true;
                            has_active_adh = true;
                        }
                    }
                }

                stack_alloc_typed::<Real>(&mut data.arena, nv);
                reuse_slice(&mut sc.ws_entry, &data.qacc_warmstart[..nv]);
                let npass = if has_adh { 2 } else { 1 };

                loop {
                    let mut npair = 0_usize;
                    let mut nx = 0_usize;
                    for pass in 0..npass {
                        let sgn: Real = if pass == 0 { 1.0 } else { -1.0 };
                        for (c, con) in sc.aset[..nacon].iter().enumerate() {
                            let active_in_ws = if pass == 0 {
                                sc.inws[c]
                            } else {
                                sc.inws_adh[c]
                            };
                            if !active_in_ws {
                                continue;
                            }
                            let delta = con.delta;
                            let (d_val, mut refc) = if pass == 0 {
                                let mu = con.mu;
                                let cexp = cnt_exp(con.cnt);
                                let mut d_cur = mu;
                                for _ in 0..cexp {
                                    d_cur *= IPC_DECAY;
                                }
                                (
                                    d_cur,
                                    -flex_contact_residual(mu, con.ld0 - delta, 0.0, con.lam),
                                )
                            } else {
                                let fmax_c = if has_adh_cur { sc.adh_fmax[c] } else { 0.0 };
                                let da_c = if has_adh_cur { sc.adh_da[c] } else { 0.0 };
                                let dp = IPC_ADH_PEAK * da_c;
                                if dp <= MJ_MINVAL {
                                    continue;
                                }
                                let d_cur = fmax_c / dp;
                                let dih2 = d_cur * ih2;
                                if !dih2.is_finite() || dih2 <= MJ_MINVAL {
                                    continue;
                                }
                                (d_cur, con.ld0 - delta)
                            };

                            let mut np = 0_usize;
                            let mut nx_pair = 0_usize;
                            let mut has_interp_pair = false;
                            sc.esxadr[npair] = to_i32(nx);
                            let lniv = idx(con.lniv);
                            let liv = con_verts(con);
                            for p in 0..lniv {
                                let v = idx(liv[p]);
                                if sc.dofadr[v] < 0 {
                                    if sc.pjnv[v] > 0 {
                                        let nv_c = idx(sc.pjnv[v]);
                                        let a0 = idx(sc.pjadr[v]);
                                        for j in 0..nv_c {
                                            let mut nj: Real = 0.0;
                                            for k in 0..3 {
                                                nj += con.ln[k] * sc.pjac[3 * a0 + k * nv_c + j];
                                            }
                                            nx_pair = row_add(
                                                &mut sc.esxdof[nx..],
                                                &mut sc.esxval[nx..],
                                                nx_pair,
                                                sc.pjdof[a0 + j],
                                                sgn * con.lcw[p] * nj * h2,
                                            );
                                        }
                                        for k in 0..3 {
                                            refc -= sgn
                                                * con.lcw[p]
                                                * con.ln[k]
                                                * (sc.xold[3 * v + k] + h * sc.pvel[3 * v + k]
                                                    - sc.xfree[3 * v + k]);
                                        }
                                    } else if has_interp && sc.interp.fnadr[idx(sc.pt2flex[v])] >= 0
                                    {
                                        has_interp_pair = true;
                                        if sc.fidx[v] >= 0 {
                                            for k in 0..3 {
                                                refc -= sgn
                                                    * con.lcw[p]
                                                    * con.ln[k]
                                                    * (sc.xold[3 * v + k] + h * sc.pvel[3 * v + k]
                                                        - sc.xfree[3 * v + k]);
                                            }
                                        }
                                    }
                                    continue;
                                }
                                let rot = slice9(&data.xmat, 9 * idx(sc.pbody[v]));
                                let qv = slice3(&data.qvel, idx(sc.dofadr[v]));
                                let rtn = mul_mat_t_vec3(&rot, &con.ln);
                                let rqv = mul_mat_vec3(&rot, &qv);
                                sc.esbase[IPC_NPT * npair + np] = sc.dofadr[v];
                                for k in 0..3 {
                                    sc.esw[3 * IPC_NPT * npair + 3 * np + k] =
                                        sgn * con.lcw[p] * rtn[k] * h2;
                                    refc -= sgn
                                        * con.lcw[p]
                                        * con.ln[k]
                                        * (sc.xold[3 * v + k] + h * rqv[k] - sc.xfree[3 * v + k]);
                                }
                                np += 1;
                            }
                            if has_interp_pair && has_interp {
                                nx_pair = add_interp_row(
                                    model,
                                    data,
                                    con,
                                    &con.ln,
                                    sgn * h2,
                                    &sc.flist,
                                    &sc.pt2flex,
                                    &sc.pt2vg,
                                    &sc.interp,
                                    &mut sc.esxdof[nx..],
                                    &mut sc.esxval[nx..],
                                    nx_pair,
                                );
                            }
                            if np == 0 && nx_pair == 0 {
                                continue;
                            }
                            sc.esnpt[npair] = to_i32(np);
                            sc.es_d[npair] = d_val * ih2;
                            sc.esref[npair] = refc;
                            sc.esxnum[npair] = to_i32(nx_pair);
                            nx += nx_pair;
                            npair += 1;
                        }
                    }

                    let saved_nefc = data.nefc;
                    nefc_qp = idx(data.nefc);
                    let mut niter = [0_i32; MJ_NISLAND];
                    niter.copy_from_slice(&data.solver_niter[..MJ_NISLAND]);

                    let pub_mark = data.arena.mark_stack();
                    let saved_rows = efc_publish(
                        model,
                        data,
                        npair,
                        &sc.esnpt,
                        &sc.esbase,
                        &sc.esw,
                        &sc.es_d,
                        &sc.esref,
                        &sc.esxadr,
                        &sc.esxnum,
                        &sc.esxdof,
                        &sc.esxval,
                        &mut sc.efc_pub,
                    );
                    fwd_constraint(model, data);
                    efc_row_force(model, data, idx(saved_rows.nefc), &mut sc.qfrc_rows);
                    if nsoft > 0 && nv > 0 && has_qfrc_soft {
                        add_to(&mut sc.qfrc_rows[..nv], &sc.qfrc_soft[..nv]);
                    }
                    efc_restore(data, saved_rows, &mut sc.efc_pub);
                    let _ = data.arena.free_stack(pub_mark);

                    for i in 0..MJ_NISLAND {
                        data.solver_niter[i] += niter[i];
                    }
                    data.nefc = saved_nefc;

                    for i in 0..nv {
                        sc.wprop[i] = if sc.own[i] {
                            data.qvel[i] + h * data.qacc[i]
                        } else {
                            0.0
                        };
                    }
                    points(
                        model,
                        data,
                        &sc.wprop,
                        &sc.xold,
                        &sc.qn_a,
                        h,
                        npt,
                        &sc.dofadr,
                        &sc.pbody,
                        &sc.pjnv,
                        &sc.pt2vg,
                        npa,
                        &sc.own,
                        &sc.isflexdof,
                        &mut sc.wtmp,
                        &sc.flist,
                        &sc.fxadr,
                        has_interp.then_some(&mut sc.interp),
                        &mut sc.xprop,
                    );

                    let mut nadd = 0_usize;
                    for (c, con) in sc.aset[..nacon].iter().enumerate() {
                        if con.dup_rep >= 0 {
                            continue;
                        }
                        if !sc.inws[c] {
                            let r = pair_residual(con, &sc.xprop, &sc.xfree);
                            if r < -IPC_WS_TOL {
                                sc.inws[c] = true;
                                nadd += 1;
                            }
                        }
                        if has_adh
                            && has_adh_cur
                            && !sc.inws_adh[c]
                            && sc.adh_fmax[c] > 0.0
                            && sc.adh_da[c] > 0.0
                        {
                            let s0 = con.ld0 - con.delta;
                            let dp = IPC_ADH_PEAK * sc.adh_da[c];
                            if s0 <= dp {
                                let mut sprop = s0;
                                let lniv = idx(con.lniv);
                                let liv = con_verts(con);
                                for p in 0..lniv {
                                    let v = idx(liv[p]);
                                    for k in 0..3 {
                                        sprop += con.lcw[p]
                                            * con.ln[k]
                                            * (sc.xprop[3 * v + k] - sc.xfree[3 * v + k]);
                                    }
                                }
                                if sprop > IPC_WS_TOL {
                                    sc.inws_adh[c] = true;
                                    has_active_adh = true;
                                    nadd += 1;
                                }
                            }
                        }
                    }
                    if nadd == 0 {
                        break;
                    }
                    copy(&mut data.qacc_warmstart[..nv], &data.qacc[..nv]);
                }

                copy(&mut data.qacc_warmstart[..nv], &sc.ws_entry);
                if nsoft > 0 && nv > 0 {
                    if data.efm_active != 0 {
                        copy(&mut data.efm_c[..nv], &sc.efm_c_base);
                    } else {
                        copy(&mut data.qfrc_smooth[..nv], &sc.qfrc_smooth_base);
                    }
                    copy(&mut data.qacc_smooth[..nv], &sc.qacc_smooth_base);
                }
                for i in 0..nv {
                    sc.ddw[i] = if sc.own[i] {
                        sc.wprop[i] - sc.w[i]
                    } else {
                        0.0
                    };
                }
                let _ = data.arena.free_stack(inner_mark);
            }

            if na_artic > 0 {
                tree_pose(
                    model,
                    data,
                    &sc.w,
                    &sc.qn_a,
                    h,
                    &sc.own,
                    &sc.isflexdof,
                    &mut sc.wtmp,
                );
            }

            let newton_converged = {
                let mut maxf: Real = 0.0;
                let mut maxa: Real = 0.0;
                for i in 0..nv {
                    if !sc.own[i] {
                        continue;
                    }
                    let a = sc.ddw[i].abs();
                    if sc.isflexdof[i] {
                        if a > maxf {
                            maxf = a;
                        }
                    } else if a > maxa {
                        maxa = a;
                    }
                }
                let mut vel_tol_f = IPC_VEL_TOL;
                if has_active_adh && min_adh_da > 0.0 {
                    let mut t = f64_to_real(0.02) * min_adh_da / h;
                    if t < f64_to_real(1e-4) {
                        t = f64_to_real(1e-4);
                    }
                    if t < vel_tol_f {
                        vel_tol_f = t;
                    }
                }
                let flex_converged = maxf <= vel_tol_f;
                let artic_converged = maxa <= IPC_VEL_TOL;
                let conv = flex_converged && artic_converged;
                newton_converged_out = conv;
                conv
            };

            if newton_converged {
                copy(&mut sc.w[..nv], &sc.wprop[..nv]);
                sc.x.copy_from_slice(&sc.xprop);
                last_ls_alpha = 1.0;
            } else {
                let e0 = merit(
                    model,
                    data,
                    &sc.x,
                    &sc.w,
                    &sc.own,
                    &sc.xfree,
                    h,
                    nefc_qp,
                    &sc.aset,
                    has_adh_cur.then_some(sc.adh_fmax.as_slice()),
                    has_adh_cur.then_some(sc.adh_da.as_slice()),
                    &mut sc.merit,
                );
                let mut alpha: Real = 1.0;
                for ls in 0..8 {
                    if ls == 0 {
                        copy(&mut sc.wn[..nv], &sc.wprop[..nv]);
                        sc.xn.copy_from_slice(&sc.xprop);
                    } else {
                        for i in 0..nv {
                            sc.wn[i] = if sc.own[i] {
                                sc.w[i] + alpha * sc.ddw[i]
                            } else {
                                0.0
                            };
                        }
                        points(
                            model,
                            data,
                            &sc.wn,
                            &sc.xold,
                            &sc.qn_a,
                            h,
                            npt,
                            &sc.dofadr,
                            &sc.pbody,
                            &sc.pjnv,
                            &sc.pt2vg,
                            npa,
                            &sc.own,
                            &sc.isflexdof,
                            &mut sc.wtmp,
                            &sc.flist,
                            &sc.fxadr,
                            has_interp.then_some(&mut sc.interp),
                            &mut sc.xn,
                        );
                    }
                    let etr = merit(
                        model,
                        data,
                        &sc.xn,
                        &sc.wn,
                        &sc.own,
                        &sc.xfree,
                        h,
                        nefc_qp,
                        &sc.aset,
                        has_adh_cur.then_some(sc.adh_fmax.as_slice()),
                        has_adh_cur.then_some(sc.adh_da.as_slice()),
                        &mut sc.merit,
                    );
                    if etr <= e0 + f64_to_real(1e-12) {
                        break;
                    }
                    alpha /= 2.0;
                }
                copy(&mut sc.w[..nv], &sc.wn[..nv]);
                sc.x.copy_from_slice(&sc.xn);
                last_ls_alpha = alpha;
            }
        }

        flex_lam_update(
            data,
            &sc.x,
            &sc.xfree,
            &mut sc.aset,
            &sc.pt2vg,
            npt,
            has_adh_cur.then_some(sc.adh_fmax.as_slice()),
            has_adh_cur.then_some(sc.adh_da.as_slice()),
            &mut sc.lam_gcnt,
        );
        if let Some(mark) = adh_outer_mark {
            let _ = data.arena.free_stack(mark);
        }
        age_step(
            &mut data.flexvert_conage,
            &sc.aset,
            &sc.pt2vg,
            npt,
            &mut sc.ageload,
        );

        for v in 0..npt {
            if sc.fidx[v] >= 0 || sc.pjnv[v] > 0 {
                for c in 0..3 {
                    sc.dxp[3 * v + c] = sc.x[3 * v + c] - sc.xfree[3 * v + c];
                }
            } else {
                sc.dxp[3 * v..3 * v + 3].fill(0.0);
            }
        }

        if has_adh {
            adh_update_reach(
                model,
                &sc.adh,
                &sc.flist,
                &sc.fxadr,
                &sc.rad,
                &data.flexvert_lambda,
                &mut sc.crad_adh,
                &mut cand_ghat,
                &mut thresh,
                &mut thresh_geom,
            );
        }
        candidates_topo_into(
            model,
            data,
            &sc.xfree,
            &sc.gv,
            &sc.ge,
            &sc.gvgeom,
            &sc.gegeom,
            ngv,
            nge,
            if has_adh { &sc.crad_adh } else { &sc.rad },
            thresh,
            thresh,
            &sc.xfree,
            &sc.x,
            cand_ghat,
            nfv,
            npt,
            &sc.fidx,
            Some(&sc.pjnv),
            &sc.flist,
            &sc.fxadr,
            nfd,
            &sc.pt2flex,
            &mut ctopo,
            &mut sc.cand_pairs,
        );
        let ncand = sc.cand_pairs.len();

        let q_mark = data.arena.mark_stack();
        let nq_cand = ncand.max(1);
        stack_alloc_typed::<Real>(&mut data.arena, nq_cand);
        stack_alloc_typed::<Real>(&mut data.arena, nq_cand);
        stack_alloc_typed::<i32>(&mut data.arena, nq_cand);
        stack_alloc_typed::<i32>(&mut data.arena, nq_cand);

        reuse_zero(&mut sc.cgap, nq_cand);
        reuse_zero(&mut sc.toi, nq_cand);
        reuse_zero(&mut sc.appr, nq_cand);
        reuse_zero(&mut sc.actc, nq_cand);

        gap_loop_cand(
            model,
            data,
            &sc.cand_pairs,
            &mut sc.cgap[..ncand],
            &sc.xfree,
            &sc.gv,
            &sc.ge,
            &sc.rad,
        );
        let ac = advance(
            model,
            data,
            &sc.xfree,
            &sc.dxp,
            &sc.gv,
            &sc.ge,
            &sc.rad,
            nfv,
            &sc.cand_pairs,
            &sc.cgap[..ncand],
            &sc.pt2flex,
            Some(&mut sc.appr[..ncand]),
            Some(&mut sc.toi[..ncand]),
        );

        for c in 0..ncand {
            if !has1d && !has_adh {
                sc.actc[c] = i32::from(sc.appr[c] != 0 || sc.cgap[c] <= 0.0);
                continue;
            }
            let pair1d = has1d && pair_has_1d(model, &sc.pt2flex, &sc.flist, &sc.cand_pairs[c]);
            let mut act_lim = if pair1d {
                pair_standoff_1d(model, &sc.pt2flex, &sc.flist, &sc.cand_pairs[c], &sc.rad)
            } else {
                0.0
            };
            if has_adh {
                let da_c = cand_adh_range(
                    model,
                    Some(&sc.adh),
                    &sc.flist,
                    &sc.pt2flex,
                    &sc.pt2vg,
                    &data.flexvert_lambda,
                    &sc.cand_pairs[c],
                );
                if da_c > 0.0 {
                    let adh_lim = pair_standoff(
                        model,
                        &sc.pt2flex,
                        flist1d,
                        &sc.cand_pairs[c],
                        &sc.rad,
                        ghat,
                    ) + da_c;
                    if adh_lim > act_lim {
                        act_lim = adh_lim;
                    }
                }
            }
            if sc.appr[c] != 0 || sc.cgap[c] <= act_lim {
                sc.actc[c] = 1;
            } else if pair1d {
                let mut nn = [0.0 as Real; 3];
                let mut cw = [0.0 as Real; 4];
                let mut idv = [0_i32; 4];
                let (g, _) = pair_gap(
                    &sc.cand_pairs[c],
                    model,
                    data,
                    &sc.x,
                    &sc.gv,
                    &sc.ge,
                    &sc.rad,
                    &mut nn,
                    &mut idv,
                    &mut cw,
                    act_lim,
                );
                sc.actc[c] = if g <= act_lim { 2 } else { 0 };
            } else {
                sc.actc[c] = 0;
            }
        }

        stack_alloc_typed::<Real>(&mut data.arena, npt.max(1));
        reuse_fill(&mut sc.vmin, npt.max(1), 2.0 as Real);
        for c in 0..ncand {
            if sc.appr[c] == 0 {
                continue;
            }
            let mut vv = [0_i32; 4];
            let npv = pair_verts(&mut vv, &sc.cand_pairs[c]);
            for &vi in &vv[..npv] {
                let vu = idx(vi);
                if sc.toi[c] < sc.vmin[vu] {
                    sc.vmin[vu] = sc.toi[c];
                }
            }
        }
        for c in 0..ncand {
            if sc.appr[c] == 0 {
                continue;
            }
            let mut act_lim =
                if has1d && pair_has_1d(model, &sc.pt2flex, &sc.flist, &sc.cand_pairs[c]) {
                    pair_standoff_1d(model, &sc.pt2flex, &sc.flist, &sc.cand_pairs[c], &sc.rad)
                } else {
                    0.0
                };
            if has_adh {
                let da_c = cand_adh_range(
                    model,
                    Some(&sc.adh),
                    &sc.flist,
                    &sc.pt2flex,
                    &sc.pt2vg,
                    &data.flexvert_lambda,
                    &sc.cand_pairs[c],
                );
                if da_c > 0.0 {
                    let adh_lim = pair_standoff(
                        model,
                        &sc.pt2flex,
                        flist1d,
                        &sc.cand_pairs[c],
                        &sc.rad,
                        ghat,
                    ) + da_c;
                    if adh_lim > act_lim {
                        act_lim = adh_lim;
                    }
                }
            }
            if sc.cgap[c] <= act_lim {
                continue;
            }
            let mut vv = [0_i32; 4];
            let npv = pair_verts(&mut vv, &sc.cand_pairs[c]);
            let mut keep = false;
            for &vi in &vv[..npv] {
                if sc.toi[c] <= sc.vmin[idx(vi)] + f64_to_real(1e-12) {
                    keep = true;
                }
            }
            sc.actc[c] = i32::from(keep);
        }

        // Split borrows on flexvert_lambda / flexvert_conage without cloning.
        let pal = core::mem::take(&mut data.flexvert_lambda);
        let conage = core::mem::take(&mut data.flexvert_conage);
        merge_active_set(
            data,
            &mut sc.aset,
            &sc.cand_pairs,
            &mut sc.actc[..ncand],
            &pal,
            &conage,
            &sc.pt2vg,
            npt,
            &mut sc.merge,
        );
        data.flexvert_lambda = pal;
        data.flexvert_conage = conage;
        ensure_interp_verts(
            model,
            has_interp.then_some(&mut sc.interp),
            &sc.aset,
            &sc.flist,
            &sc.fxadr,
            &sc.pt2flex,
            &sc.pt2vg,
            &mut sc.mass,
        );
        init_pair_params(
            model,
            &mut sc.aset,
            &sc.mass,
            &sc.rad,
            ghat,
            &sc.pt2flex,
            flist1d,
        );

        let mut new_1d_viol = false;
        if has1d {
            for c in 0..ncand {
                if (sc.actc[c] & 4) == 0 {
                    continue;
                }
                if (sc.actc[c] & 2) != 0 {
                    new_1d_viol = true;
                    break;
                }
                if !pair_has_1d(model, &sc.pt2flex, &sc.flist, &sc.cand_pairs[c]) {
                    continue;
                }
                let mut nn = [0.0 as Real; 3];
                let mut cw = [0.0 as Real; 4];
                let mut idv = [0_i32; 4];
                let act_lim =
                    pair_standoff_1d(model, &sc.pt2flex, &sc.flist, &sc.cand_pairs[c], &sc.rad);
                let (g, _) = pair_gap(
                    &sc.cand_pairs[c],
                    model,
                    data,
                    &sc.x,
                    &sc.gv,
                    &sc.ge,
                    &sc.rad,
                    &mut nn,
                    &mut idv,
                    &mut cw,
                    act_lim,
                );
                if g <= act_lim {
                    new_1d_viol = true;
                    break;
                }
            }
        }
        if new_1d_viol {
            hold_1d += 1;
            if hold_1d > IPC_HOLD_MAX {
                new_1d_viol = false;
                hold_1d = 0;
            }
        } else {
            hold_1d = 0;
        }
        let _ = data.arena.free_stack(q_mark);

        // Compact arena cursor back to aset_off + naset * sizeof(ipcCon).
        data.arena
            .truncate_arena(aset_off + sc.aset.len() * size_of::<IpcCon>());

        if !new_1d_viol {
            let mut full_advance = true;
            for i in 0..nv {
                if !sc.own[i] {
                    continue;
                }
                if !sc.isflexdof[i] && !sc.apinned[idx(model.dof_treeid[i])] {
                    sc.wfree[i] = sc.w[i];
                } else if ac > IPC_ALPHA_LB {
                    if ac >= 1.0 {
                        sc.wfree[i] = sc.w[i];
                    } else {
                        sc.wfree[i] += ac * (sc.w[i] - sc.wfree[i]);
                        full_advance = false;
                    }
                } else {
                    full_advance = false;
                }
            }
            beta += (1.0 - beta) * ac;
            let step_done = if has_active_adh {
                newton_converged_out || outer + 1 >= IPC_ADH_OUTER_CAP
            } else {
                last_ls_alpha >= 1.0 - f64_to_real(1e-9) || newton_converged_out
            };
            if beta >= 1.0 - f64_to_real(1e-6) && step_done {
                break;
            }
            if full_advance {
                sc.xfree.copy_from_slice(&sc.x);
            } else {
                points(
                    model,
                    data,
                    &sc.wfree,
                    &sc.xold,
                    &sc.qn_a,
                    h,
                    npt,
                    &sc.dofadr,
                    &sc.pbody,
                    &sc.pjnv,
                    &sc.pt2vg,
                    npa,
                    &sc.own,
                    &sc.isflexdof,
                    &mut sc.wtmp,
                    &sc.flist,
                    &sc.fxadr,
                    has_interp.then_some(&mut sc.interp),
                    &mut sc.xfree,
                );
            }
        }

        if new_1d_viol {
            // Holding xfree to re-solve against newly admitted 1D pairs is not a CCD stall.
        } else if ac > IPC_ALPHA_LB {
            stall = 0;
        } else {
            stall += 1;
            if stall >= IPC_STALL_MAX {
                break;
            }
        }
    }

    // Restore position-dependent fields to pre-step q_n before endpoint commit.
    if na_artic > 0 {
        copy(&mut data.qpos[..nq], &sc.qn_a[..nq]);
        kinematics(model, data);
        com_pos(model, data);
    }

    stack_alloc_typed::<Real>(&mut data.arena, nq.max(1));
    stack_alloc_typed::<Real>(&mut data.arena, nv);
    stack_alloc_typed::<Real>(&mut data.arena, nv);

    reuse_zero(&mut sc.qend, nq.max(1));
    reuse_zero(&mut sc.vend, nv);
    reuse_zero(&mut sc.aeff, nv);
    copy(&mut sc.qend[..nq], &sc.qn_a[..nq]);
    copy(&mut sc.vend, &data.qvel[..nv]);
    copy(&mut sc.aeff, &data.qacc_smooth[..nv]);
    for i in 0..nv {
        if sc.own[i] {
            sc.vend[i] = sc.wfree[i];
            sc.aeff[i] = (sc.wfree[i] - data.qvel[i]) / h;
        } else {
            sc.wfree[i] = 0.0;
        }
    }
    integrate_pos(model, &mut sc.qend[..nq], &sc.wfree[..nv], h);

    let nefc_final = idx(data.nefc);
    if nefc_final > 0 {
        stack_alloc_typed::<Real>(&mut data.arena, nefc_final);
        reuse_zero(&mut sc.merit.jar, nefc_final);
        mul_jac_vec(model, data, &mut sc.merit.jar, &sc.aeff);
        sub_from(&mut sc.merit.jar, &data.efc_aref[..nefc_final]);
        constraint_update(model, data, &sc.merit.jar, None);
    } else {
        zero(&mut data.qfrc_constraint[..nv]);
    }
    add_to(&mut data.qfrc_constraint[..nv], &sc.qfrc_rows);

    let nefmcon = idx(data.nefmcon);
    let mut adr = 0_usize;
    while adr < nefmcon {
        let nnz = idx(data.efm_con_ind[adr]);
        let cf = data.efm_con_val[adr] / h;
        let colind = &data.efm_con_ind[adr + 2..adr + 2 + nnz];
        let val = &data.efm_con_val[adr + 2..adr + 2 + nnz];
        let mut vt: Real = 0.0;
        for a in 0..nnz {
            vt += val[a] * sc.vend[idx(colind[a])];
        }
        for a in 0..nnz {
            data.qfrc_constraint[idx(colind[a])] -= cf * vt * val[a];
        }
        adr += 2 + nnz;
    }

    if has_saved_smooth {
        copy(&mut data.efm_c[..nv], &sc.efm_c_saved);
        copy(&mut data.qacc_smooth[..nv], &sc.qacc_smooth_saved);
    }
    data.nefmcon = 0;
    data.efm_con_ind.clear();
    data.efm_con_val.clear();
    data.nefmconK = 0;
    data.efm_conK.clear();

    if nfd > 0 {
        copy(&mut data.qacc[..nv], &sc.aeff);
        data.flg_rnepost = false;
        sensor_acc(model, data);
    }

    reuse_slice(&mut sc.act_dot, &data.act_dot);
    commit(model, data, &sc.act_dot, &sc.qend[..nq], &sc.vend, &sc.aeff);
    let _ = data.arena.free_stack(outer_mark);

    data.timer[TimerType::Advance as usize].number += 1;
    data.timer[TimerType::Constraint as usize].number = con_num;
}

#[cfg(test)]
mod tests {
    use mujoco_types::MjModelSizes;

    use super::*;

    fn make_arena_data(narena: MjSize) -> MjData {
        let sizes = MjModelSizes {
            nbody: 1,
            narena,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("valid minimal model");
        model.body_mocapid[0] = -1;
        model.body_treeid[0] = -1;
        MjData::new(&model)
    }

    #[test]
    fn ipccon_c_abi_layout_matches_engine_ipc() {
        assert_eq!(size_of::<FlexPair>(), 24);
        if size_of::<Real>() == 8 {
            assert_eq!(size_of::<IpcCon>(), 128);
            assert_eq!(align_of::<IpcCon>(), 8);
        } else {
            assert_eq!(size_of::<IpcCon>(), 80);
            assert_eq!(align_of::<IpcCon>(), 4);
        }
    }

    #[test]
    fn ipc_count_distinct_deduplicates_all_canonical_pair_roles() {
        let mut data = make_arena_data(65_536);

        let cand = [
            // Vertex-triangle permutations of triangle (1, 2, 3) with vertex 0 -> 1 distinct pair.
            FlexPair {
                pair_type: FlexPairType::FlexVertTri,
                idx: [0, 3, 1, 2],
                g: -1,
            },
            FlexPair {
                pair_type: FlexPairType::FlexVertTri,
                idx: [0, 2, 3, 1],
                g: -1,
            },
            // Same index multiset {0, 1, 2, 3} with different lone vertex (1 vs {0, 2, 3}) -> distinct!
            FlexPair {
                pair_type: FlexPairType::FlexVertTri,
                idx: [1, 0, 2, 3],
                g: -1,
            },
            // Edge-edge: swapped edges and swapped endpoints -> 1 distinct pair.
            FlexPair {
                pair_type: FlexPairType::FlexEdgeEdge,
                idx: [5, 4, 7, 6],
                g: -1,
            },
            FlexPair {
                pair_type: FlexPairType::FlexEdgeEdge,
                idx: [6, 7, 4, 5],
                g: -1,
            },
            // FlexVertGeom: trailing idx[1..4] garbage ignored for same (vertex, geom) -> 1 distinct,
            // plus a second distinct geom id.
            FlexPair {
                pair_type: FlexPairType::FlexVertGeom,
                idx: [2, 99, 88, 77],
                g: 3,
            },
            FlexPair {
                pair_type: FlexPairType::FlexVertGeom,
                idx: [2, 0, 0, 0],
                g: 3,
            },
            FlexPair {
                pair_type: FlexPairType::FlexVertGeom,
                idx: [2, 0, 0, 0],
                g: 4,
            },
            // GeomCornerTri: triangle permutation with fixed geom corner idx[0] -> 1 distinct.
            FlexPair {
                pair_type: FlexPairType::GeomCornerTri,
                idx: [9, 3, 2, 1],
                g: 2,
            },
            FlexPair {
                pair_type: FlexPairType::GeomCornerTri,
                idx: [9, 1, 2, 3],
                g: 2,
            },
            // GeomEdgeEdge & GeomCornerEdge: flex edge idx[1..=2] unordered, idx[3] ignored -> 1 each.
            FlexPair {
                pair_type: FlexPairType::GeomEdgeEdge,
                idx: [5, 8, 7, 42],
                g: 1,
            },
            FlexPair {
                pair_type: FlexPairType::GeomEdgeEdge,
                idx: [5, 7, 8, 0],
                g: 1,
            },
            FlexPair {
                pair_type: FlexPairType::GeomCornerEdge,
                idx: [5, 8, 7, 11],
                g: 1,
            },
            FlexPair {
                pair_type: FlexPairType::GeomCornerEdge,
                idx: [5, 7, 8, 0],
                g: 1,
            },
        ];

        assert_eq!(data.arena.parena(), 0);
        let n_distinct = ipc_count_distinct(&mut data, &cand, None);
        // Expected: 2 FlexVertTri + 1 FlexEdgeEdge + 2 FlexVertGeom + 1 GeomCornerTri
        //         + 1 GeomEdgeEdge + 1 GeomCornerEdge = 8.
        assert_eq!(n_distinct, 8);
        assert_eq!(data.arena.parena(), cand.len() * size_of::<IpcCon>());
        assert_eq!(data.arena.pstack(), 0);
        assert_eq!(data.warning[WarningType::ContactFull as usize].number, 0);

        // Merging against an old set that already overlaps 1 pair and adds 1 fresh pair -> 9 total.
        let old = [
            FlexPair {
                pair_type: FlexPairType::FlexEdgeEdge,
                idx: [4, 5, 6, 7],
                g: -1,
            },
            FlexPair {
                pair_type: FlexPairType::FlexVertGeom,
                idx: [10, 0, 0, 0],
                g: 0,
            },
        ];
        let n_with_old = ipc_count_distinct(&mut data, &cand, Some(&old));
        assert_eq!(n_with_old, 9);
        assert_eq!(data.arena.pstack(), 0);
    }

    #[test]
    fn ipc_count_distinct_arena_overflow_warns_contact_full_and_keeps_old_set() {
        // Provide enough room for the downward scratch stack of `ipc_count_distinct` (1 old pair
        // + 4 candidates) while denying `bound * sizeof(IpcCon)` (`5 * 128 = 640` B in f64) on the
        // persistent upward arena.
        let mut data = make_arena_data(384);

        let old = [FlexPair {
            pair_type: FlexPairType::FlexVertGeom,
            idx: [0, 0, 0, 0],
            g: 0,
        }];
        let cand = [
            FlexPair {
                pair_type: FlexPairType::FlexVertGeom,
                idx: [1, 0, 0, 0],
                g: 0,
            },
            FlexPair {
                pair_type: FlexPairType::FlexVertGeom,
                idx: [2, 0, 0, 0],
                g: 0,
            },
            FlexPair {
                pair_type: FlexPairType::FlexVertGeom,
                idx: [3, 0, 0, 0],
                g: 0,
            },
            FlexPair {
                pair_type: FlexPairType::FlexVertGeom,
                idx: [4, 0, 0, 0],
                g: 0,
            },
        ];

        let kept = ipc_count_distinct(&mut data, &cand, Some(&old));
        assert_eq!(kept, 1);
        assert_eq!(data.warning[WarningType::ContactFull as usize].number, 1);
        assert_eq!(
            data.warning[WarningType::ContactFull as usize].lastinfo,
            to_i32(old.len() + cand.len())
        );
        assert_eq!(data.arena.parena(), 0);
        assert_eq!(data.arena.pstack(), 0);
    }

    #[test]
    fn seam_dedup_and_rcc_adhesion_energy_invariants() {
        // Decay exponent schedule: cnt >= 0 -> cnt; -6 <= cnt < 0 -> 0; cnt < -6 -> -cnt - 6.
        assert_eq!(cnt_exp(4), 4);
        assert_eq!(cnt_exp(0), 0);
        assert_eq!(cnt_exp(-1), 0);
        assert_eq!(cnt_exp(-6), 0);
        assert_eq!(cnt_exp(-9), 3);

        // C^1 continuity of RCC piecewise-quadratic adhesion energy at d_p = 0.25 * d_a and d_a.
        let fmax = f64_to_real(12.0);
        let da = f64_to_real(4e-3);
        let dp = IPC_ADH_PEAK * da;
        let eps = f64_to_real(1e-7);
        let e_dp_lo = adhesion_energy(dp - eps, fmax, da);
        let e_dp_hi = adhesion_energy(dp + eps, fmax, da);
        let slope_dp = (e_dp_hi - e_dp_lo) / (2.0 * eps);
        assert!((slope_dp - fmax).abs() <= f64_to_real(1e-2));
        let e_full = adhesion_energy(da, fmax, da);
        assert!((e_full - 0.5 * fmax * da).abs() <= f64_to_real(1e-12));

        // Coincident seam duplicate pairs sum multipliers onto the canonical representative.
        let mut data = make_arena_data(16_384);
        let mut c0 = IpcCon::from_pair(FlexPair {
            pair_type: FlexPairType::FlexVertTri,
            idx: [0, 1, 2, 3],
            g: -1,
        });
        c0.lam = f64_to_real(3.0);
        c0.mu = f64_to_real(1e5);
        c0.delta = f64_to_real(1e-3);
        c0.ld0 = f64_to_real(8e-4);
        c0.ln = [0.0, 0.0, 1.0];
        c0.lcw = [1.0, -0.5, -0.5, 0.0];
        c0.lniv = 4;

        let mut c1 = IpcCon::from_pair(FlexPair {
            pair_type: FlexPairType::FlexVertTri,
            idx: [0, 1, 2, 4],
            g: -1,
        });
        c1.lam = f64_to_real(5.0);
        c1.mu = f64_to_real(1e5);
        c1.delta = f64_to_real(1e-3);
        c1.ld0 = f64_to_real(8e-4);
        c1.ln = [0.0, 0.0, 1.0];
        c1.lcw = [1.0, -0.5, -0.5, 0.0];
        c1.lniv = 4;

        let mut aset = [c0, c1];
        seam_dedup(&mut data, &mut aset, &mut SeamDedupScratch::default());
        // c1 carries higher initial lam (5 > 3) with equal age and mu, so c1 becomes representative.
        assert_eq!(aset[1].dup_rep, -1);
        assert_eq!(aset[0].dup_rep, 1);
        assert!((aset[1].lam - f64_to_real(8.0)).abs() <= f64_to_real(1e-6));
        assert!((aset[0].lam).abs() <= f64_to_real(1e-12));
    }
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Kinematic-tree sleep/wake state machine and island sleep cycle queries (`src/engine/engine_sleep.c` port).

use core::fmt;

use mujoco_types::{
    DisableFlags, EnableFlags, EqualityType, MJ_MINVAL, MJ_TREE_AWAKE, MjData, MjModel, ObjType,
    Real, SensorType, SleepPolicy, SleepState, TrnType,
};

use crate::core_util::{
    contact_body_weight, eff_flex_possible, eff_tendon_possible, flex_body, is_metric,
    is_zero_bits, model_disabled, model_enabled, rod_chain_twist_jnt, rod_has_twist, tendon_limit,
};
use crate::math::mju_max;

/// Error returned when sleep state transitions or queries encounter invalid indices or corrupt cycles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SleepError {
    /// Tree index was outside `0..model.ntree`.
    TreeOutOfBounds {
        /// Requested tree index.
        tree: i32,
        /// Total kinematic trees in the model.
        ntree: usize,
    },
    /// Sleeping `tree_asleep` list contained a broken or out-of-range cycle link.
    CorruptSleepCycle {
        /// Starting tree index.
        tree: usize,
        /// Observed invalid link value.
        link: i32,
    },
    /// Detected an impossible contact solely between sleeping dynamic trees without any awake participant.
    ContactBetweenSleepingBodies {
        /// Body on contact side 0.
        body1: i32,
        /// Body on contact side 1.
        body2: i32,
    },
    /// Active tendon equality constraint encountered while tree sleeping is enabled.
    TendonEqualitySleepUnsupported,
    /// Sleeping tree was discovered inside an active solver island.
    SleepingTreeInIsland {
        /// Tree index.
        tree: usize,
        /// Island index.
        island: usize,
    },
    /// Attempted to put a tree to sleep when its `tree_asleep` countdown was not `-1`.
    TreeNotReadyToSleep {
        /// Tree index.
        tree: usize,
        /// Current `tree_asleep` state.
        state: i32,
    },
    /// Object category does not have a runtime sleep state.
    UnsupportedObjectType(ObjType),
}

impl fmt::Display for SleepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TreeOutOfBounds { tree, ntree } => {
                write!(f, "tree index {tree} out of bounds (ntree = {ntree})")
            }
            Self::CorruptSleepCycle { tree, link } => {
                write!(
                    f,
                    "invalid sleep cycle link {link} while traversing tree {tree}"
                )
            }
            Self::ContactBetweenSleepingBodies { body1, body2 } => {
                write!(
                    f,
                    "contact between sleeping bodies {body1} and {body2} without awake participant"
                )
            }
            Self::TendonEqualitySleepUnsupported => {
                f.write_str("tendon equality constraints do not support sleeping")
            }
            Self::SleepingTreeInIsland { tree, island } => {
                write!(
                    f,
                    "found sleeping tree {tree} in constraint island {island}"
                )
            }
            Self::TreeNotReadyToSleep { tree, state } => {
                write!(
                    f,
                    "cannot put tree {tree} to sleep from state {state} (expected -1)"
                )
            }
            Self::UnsupportedObjectType(obj) => {
                write!(
                    f,
                    "object type {obj:?} does not support sleep state queries"
                )
            }
        }
    }
}

impl std::error::Error for SleepError {}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn mjsize_usize(n: i64) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

#[inline]
fn decode_sleep_state(raw: i32) -> SleepState {
    SleepState::try_from(raw).unwrap_or(SleepState::Awake)
}

/// Recompute `tree_awake`, `body_awake`, `body_awake_ind`, `parent_awake_ind`, and `dof_awake_ind` (`mj_updateSleepInit`).
#[inline]
pub fn update_sleep_init(model: &MjModel, data: &mut MjData, flg_staticawake: bool) {
    data.update_sleep_init(model, flg_staticawake);
}

/// Recompute awake index lists from `data.tree_asleep` (`mj_updateSleep`).
#[inline]
pub fn update_sleep(model: &MjModel, data: &mut MjData) {
    data.update_sleep(model);
}

/// Sleep state of joint `jnt_id` (`mj_jointSleepState`).
#[inline]
#[must_use]
pub fn joint_sleep_state(model: &MjModel, data: &MjData, jnt_id: usize) -> SleepState {
    decode_sleep_state(data.body_awake[idx(model.jnt_bodyid[jnt_id])])
}

/// Sleep state of degree of freedom `dof_id` (`mj_dofSleepState`).
#[inline]
#[must_use]
pub fn dof_sleep_state(model: &MjModel, data: &MjData, dof_id: usize) -> SleepState {
    decode_sleep_state(data.body_awake[idx(model.dof_bodyid[dof_id])])
}

/// Sleep state of tendon `ten_id` (`mj_tendonSleepState`).
#[inline]
#[must_use]
pub fn tendon_sleep_state(model: &MjModel, data: &MjData, ten_id: usize) -> SleepState {
    let treenum = model.tendon_treenum[ten_id];
    if treenum == 1 {
        let tid = idx(model.tendon_treeid[2 * ten_id]);
        return if data.tree_awake[tid] != 0 {
            SleepState::Awake
        } else {
            SleepState::Asleep
        };
    }
    if treenum == 2 {
        let id1 = idx(model.tendon_treeid[2 * ten_id]);
        let id2 = idx(model.tendon_treeid[2 * ten_id + 1]);
        return if data.tree_awake[id1] != 0 || data.tree_awake[id2] != 0 {
            SleepState::Awake
        } else {
            SleepState::Asleep
        };
    }
    if treenum == 0 {
        SleepState::Static
    } else {
        SleepState::Awake
    }
}

/// Sleep state of actuator `act_id` (`mj_actuatorSleepState`).
#[inline]
#[must_use]
pub fn actuator_sleep_state(model: &MjModel, data: &MjData, act_id: usize) -> SleepState {
    match TrnType::try_from(model.actuator_trntype[act_id]) {
        Ok(TrnType::Joint | TrnType::JointInParent) => {
            joint_sleep_state(model, data, idx(model.actuator_trnid[2 * act_id]))
        }
        Ok(TrnType::Tendon) => {
            tendon_sleep_state(model, data, idx(model.actuator_trnid[2 * act_id]))
        }
        _ => actuator_sleep_state_other(model, data, act_id),
    }
}

fn actuator_sleep_state_other(model: &MjModel, data: &MjData, act_id: usize) -> SleepState {
    let trnid = model.actuator_trnid[2 * act_id];
    let trnid2 = model.actuator_trnid[2 * act_id + 1];
    match TrnType::try_from(model.actuator_trntype[act_id]) {
        Ok(TrnType::Joint | TrnType::JointInParent) => joint_sleep_state(model, data, idx(trnid)),
        Ok(TrnType::Tendon) => tendon_sleep_state(model, data, idx(trnid)),
        Ok(TrnType::SliderCrank) => {
            let s1 = decode_sleep_state(data.body_awake[idx(model.site_bodyid[idx(trnid)])]);
            let s2 = decode_sleep_state(data.body_awake[idx(model.site_bodyid[idx(trnid2)])]);
            if s1 == SleepState::Awake || s2 == SleepState::Awake {
                SleepState::Awake
            } else {
                SleepState::Asleep
            }
        }
        Ok(TrnType::Site) => {
            let s1 = decode_sleep_state(data.body_awake[idx(model.site_bodyid[idx(trnid)])]);
            if trnid2 == -1 {
                s1
            } else {
                let s2 = decode_sleep_state(data.body_awake[idx(model.site_bodyid[idx(trnid2)])]);
                if s1 == SleepState::Awake || s2 == SleepState::Awake {
                    SleepState::Awake
                } else if s1 == SleepState::Asleep || s2 == SleepState::Asleep {
                    SleepState::Asleep
                } else {
                    SleepState::Static
                }
            }
        }
        Ok(TrnType::So3) => {
            if trnid2 == -1 {
                joint_sleep_state(model, data, idx(trnid))
            } else {
                let s1 = decode_sleep_state(data.body_awake[idx(model.site_bodyid[idx(trnid)])]);
                let s2 = decode_sleep_state(data.body_awake[idx(model.site_bodyid[idx(trnid2)])]);
                if s1 == SleepState::Awake || s2 == SleepState::Awake {
                    SleepState::Awake
                } else {
                    SleepState::Asleep
                }
            }
        }
        Ok(TrnType::Body) => decode_sleep_state(data.body_awake[idx(trnid)]),
        Ok(TrnType::Undefined) | Err(_) => SleepState::Awake,
    }
}

fn is_smaller(vec: &[Real], weight: &[Real], tol: Real) -> bool {
    let mut max: Real = 0.0;
    for (&v, &w) in vec.iter().zip(weight.iter()) {
        max = mju_max(max, w * v.abs());
        if max >= tol {
            return false;
        }
    }
    true
}

fn flex_body_slice(model: &MjModel, f: usize) -> (&[i32], usize, usize) {
    let (slice, num) = if model.flex_interp[f] != 0 {
        let adr = idx(model.flex_nodeadr[f]);
        let num = idx(model.flex_nodenum[f]);
        (&model.flex_nodebodyid[adr..adr + num], num)
    } else {
        let adr = idx(model.flex_vertadr[f]);
        let num = idx(model.flex_vertnum[f]);
        (&model.flex_vertbodyid[adr..adr + num], num)
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let nedge = if rod_has_twist(model, f) {
        let badr = idx(model.flex_bendingadr[f]);
        (model.flex_bending[badr] as usize) + 1
    } else {
        0
    };
    (slice, num, num + nedge)
}

#[inline]
fn flex_body_at(model: &MjModel, f: usize, body_slice: &[i32], num: usize, i: usize) -> i32 {
    if i < num {
        body_slice[i]
    } else if let Some(jnt) = rod_chain_twist_jnt(model, f, i - num) {
        model.jnt_bodyid[jnt]
    } else {
        -1
    }
}

fn tree_can_sleep(model: &MjModel, data: &MjData, tree: usize, tol: Real) -> bool {
    let policy = model.tree_sleep_policy[tree];
    if policy == (SleepPolicy::Never as i32) || policy == (SleepPolicy::AutoNever as i32) {
        return false;
    }

    let badr = idx(model.tree_bodyadr[tree]);
    let bnum = idx(model.tree_bodynum[tree]);
    if !is_zero_bits(&data.xfrc_applied[6 * badr..6 * (badr + bnum)]) {
        return false;
    }

    let dadr = idx(model.tree_dofadr[tree]);
    let dnum = idx(model.tree_dofnum[tree]);
    if !is_zero_bits(&data.qfrc_applied[dadr..dadr + dnum]) {
        return false;
    }

    let qvel_slice = &data.qvel[dadr..dadr + dnum];
    if tol == 0.0 {
        is_zero_bits(qvel_slice)
    } else {
        is_smaller(qvel_slice, &model.dof_length[dadr..dadr + dnum], tol)
    }
}

/// Return the smallest tree index in the sleeping cycle containing `tree`, or `None` if `tree` is
/// awake or `tree_asleep` is not a valid cycle (`mj_sleepCycle`).
#[must_use]
pub fn sleep_cycle(tree_asleep: &[i32], ntree: usize, tree: usize) -> Option<usize> {
    if tree >= ntree || tree >= tree_asleep.len() {
        return None;
    }
    let mut smallest = tree;
    let mut current = tree;
    let mut count = 0_usize;
    loop {
        if count > ntree {
            return None;
        }
        let next_raw = tree_asleep[current];
        let next = usize::try_from(next_raw).ok()?;
        if next >= ntree {
            return None;
        }
        if next < smallest {
            smallest = next;
        }
        current = next;
        count += 1;
        if current == tree {
            break;
        }
    }
    Some(smallest)
}

/// Wake `tree` and all coupled trees in its sleeping island cycle, setting their `tree_asleep`
/// entries to `wakeval` and returning the number of newly woken trees (`mj_wakeIsland`).
///
/// # Errors
/// Returns [`SleepError`] if `tree >= ntree` or `tree_asleep` contains a broken cycle.
pub fn wake_island(
    tree_asleep: &mut [i32],
    ntree: usize,
    tree: usize,
    wakeval: i32,
) -> Result<usize, SleepError> {
    if tree >= ntree || tree >= tree_asleep.len() {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        return Err(SleepError::TreeOutOfBounds {
            tree: tree as i32,
            ntree,
        });
    }

    let asleep_val = tree_asleep[tree];
    if asleep_val < 0 {
        tree_asleep[tree] = wakeval.min(asleep_val);
        return Ok(0);
    }

    let mut nwoke = 0_usize;
    let mut current = tree;
    loop {
        let next_raw = tree_asleep[current];
        let Ok(next) = usize::try_from(next_raw) else {
            return Err(SleepError::CorruptSleepCycle {
                tree,
                link: next_raw,
            });
        };
        if next >= ntree {
            return Err(SleepError::CorruptSleepCycle {
                tree,
                link: next_raw,
            });
        }
        tree_asleep[current] = wakeval;
        nwoke += 1;
        current = next;
        if current == tree || nwoke >= ntree {
            break;
        }
    }

    if current != tree {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        return Err(SleepError::CorruptSleepCycle {
            tree,
            link: current as i32,
        });
    }
    Ok(nwoke)
}

fn wake_non_metric_flex(model: &MjModel, data: &mut MjData, flg_wake: bool) -> usize {
    if is_metric(model) {
        return 0;
    }
    let ntree = mjsize_usize(model.ntree);
    let nflex = mjsize_usize(model.nflex);
    let mut nwoke = 0_usize;

    for f in 0..nflex {
        if model.flex_edgeequality[f] != 0 || !eff_flex_possible(model, f) {
            continue;
        }
        let (body_slice, num, total) = flex_body_slice(model, f);
        for j in 0..total {
            let b = flex_body_at(model, f, body_slice, num, j);
            let t = if let Ok(bu) = usize::try_from(b) {
                model.body_treeid[bu]
            } else {
                -1
            };
            let Ok(tu) = usize::try_from(t) else {
                continue;
            };
            if data.tree_asleep[tu] >= 0 {
                if flg_wake
                    && let Ok(w) = wake_island(&mut data.tree_asleep, ntree, tu, MJ_TREE_AWAKE)
                {
                    nwoke += w;
                }
            } else {
                data.tree_asleep[tu] = MJ_TREE_AWAKE;
            }
        }
    }
    nwoke
}

/// Wake sleeping trees that experienced nonzero velocity, external wrenches, applied generalized
/// forces, or sleep flag disabling (`mj_wake`).
pub fn wake(model: &MjModel, data: &mut MjData) -> usize {
    let ntree = mjsize_usize(model.ntree);
    if !model_enabled(model, EnableFlags::SLEEP) {
        let awake = usize::try_from(data.ntree_awake.max(0)).unwrap_or(0);
        if awake < ntree {
            data.tree_asleep[..ntree].fill(MJ_TREE_AWAKE);
        }
        return ntree.saturating_sub(awake);
    }

    let mut nwoke = 0_usize;
    if usize::try_from(data.ntree_awake.max(0)).unwrap_or(0) < ntree {
        nwoke += wake_non_metric_flex(model, data, true);
    }

    for i in 0..ntree {
        if data.tree_asleep[i] < 0 {
            continue;
        }
        if (data.tree_awake[i] != 0 || !tree_can_sleep(model, data, i, 0.0))
            && let Ok(w) = wake_island(&mut data.tree_asleep, ntree, i, MJ_TREE_AWAKE)
        {
            nwoke += w;
        }
    }
    nwoke
}

/// Wake sleeping trees that touch awake dynamic or mocap bodies (`mj_wakeCollision`).
///
/// Includes safe multi-tree flex contact handling (`D-FLEX-WAKE`) so a flex element spanning both
/// awake and sleeping trees wakes all participating sleeping trees cleanly.
///
/// # Errors
/// Returns [`SleepError`] if a corrupt sleep cycle or pure sleeping-sleeping contact is encountered.
#[allow(clippy::too_many_lines)]
pub fn wake_collision(model: &MjModel, data: &mut MjData) -> Result<usize, SleepError> {
    if !model_enabled(model, EnableFlags::SLEEP) {
        return Ok(0);
    }
    let ntree = mjsize_usize(model.ntree);
    let ncon = usize::try_from(data.ncon.max(0)).unwrap_or(0);
    let mut nwoke = 0_usize;

    for i in 0..ncon {
        let con = data.contact[i];

        // Standard single-body-per-side fast path (rigid-rigid contacts).
        if con.geom[0] >= 0 && con.geom[1] >= 0 {
            let b1 = idx(model.geom_bodyid[idx(con.geom[0])]);
            let b2 = idx(model.geom_bodyid[idx(con.geom[1])]);
            let tree1 = model.body_treeid[b1];
            let tree2 = model.body_treeid[b2];

            if tree1 < 0 || tree2 < 0 {
                let tree = if tree1 < 0 { tree2 } else { tree1 };
                let dofless_b = if tree1 < 0 { b1 } else { b2 };
                if let Ok(tu) = usize::try_from(tree)
                    && data.tree_awake[tu] == 0
                    && data.body_awake[dofless_b] == (SleepState::Awake as i32)
                {
                    nwoke += wake_island(&mut data.tree_asleep, ntree, tu, MJ_TREE_AWAKE)?;
                }
                continue;
            }

            let (t1, t2) = (idx(tree1), idx(tree2));
            let awake1 = data.tree_awake[t1] != 0;
            let awake2 = data.tree_awake[t2] != 0;
            if awake1 && awake2 {
                continue;
            }
            if !awake1 && !awake2 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                return Err(SleepError::ContactBetweenSleepingBodies {
                    body1: b1 as i32,
                    body2: b2 as i32,
                });
            }
            let (sleeping_tree, wakeval) = if awake1 {
                (t2, data.tree_asleep[t1])
            } else {
                (t1, data.tree_asleep[t2])
            };
            nwoke += wake_island(&mut data.tree_asleep, ntree, sleeping_tree, wakeval)?;
            continue;
        }

        // Flex contact path: gather all participating bodies across both sides (`D-FLEX-WAKE`).
        let mut bodies0 = [0_i32; 32];
        let mut bodies1 = [0_i32; 32];
        let nb0 = contact_body_weight(model, data, &con, 0, &mut bodies0, None);
        let nb1 = contact_body_weight(model, data, &con, 1, &mut bodies1, None);

        let mut any_mocap_awake = false;
        let mut any_dyn_awake = false;
        let mut any_dyn_asleep = false;
        let mut min_wakeval: i32 = 0;

        for &b_raw in bodies0[..nb0].iter().chain(bodies1[..nb1].iter()) {
            let Ok(b) = usize::try_from(b_raw) else {
                continue;
            };
            let tid = model.body_treeid[b];
            if let Ok(tu) = usize::try_from(tid) {
                if data.tree_awake[tu] != 0 {
                    any_dyn_awake = true;
                    min_wakeval = if min_wakeval == 0 {
                        data.tree_asleep[tu]
                    } else {
                        min_wakeval.min(data.tree_asleep[tu])
                    };
                } else {
                    any_dyn_asleep = true;
                }
            } else if data.body_awake[b] == (SleepState::Awake as i32) {
                any_mocap_awake = true;
            }
        }

        if !any_dyn_asleep {
            continue;
        }
        if !any_dyn_awake && !any_mocap_awake {
            let rep1 = if con.geom[0] >= 0 {
                model.geom_bodyid[idx(con.geom[0])]
            } else {
                flex_body(model, &con, 0)
            };
            let rep2 = if con.geom[1] >= 0 {
                model.geom_bodyid[idx(con.geom[1])]
            } else {
                flex_body(model, &con, 1)
            };
            // If both representative trees are static + asleep (e.g. sleeping flex touching static world),
            // do not wake unless there is a second sleeping dynamic side.
            let t1 = usize::try_from(rep1)
                .ok()
                .map_or(-1, |b| model.body_treeid[b]);
            let t2 = usize::try_from(rep2)
                .ok()
                .map_or(-1, |b| model.body_treeid[b]);
            if t1 < 0 || t2 < 0 {
                continue;
            }
            return Err(SleepError::ContactBetweenSleepingBodies {
                body1: rep1,
                body2: rep2,
            });
        }

        let wakeval = if any_mocap_awake && !any_dyn_awake {
            MJ_TREE_AWAKE
        } else {
            min_wakeval
        };
        for &b_raw in bodies0[..nb0].iter().chain(bodies1[..nb1].iter()) {
            if let Ok(b) = usize::try_from(b_raw)
                && let Ok(tu) = usize::try_from(model.body_treeid[b])
                && data.tree_asleep[tu] >= 0
            {
                nwoke += wake_island(&mut data.tree_asleep, ntree, tu, wakeval)?;
            }
        }
    }

    Ok(nwoke)
}

/// Wake sleeping trees coupled to awake trees through active tendon limits, dry friction, or the
/// discrete effective metric (`mj_wakeTendon`).
pub fn wake_tendon(model: &MjModel, data: &mut MjData) -> usize {
    if !model_enabled(model, EnableFlags::SLEEP) {
        return 0;
    }
    let ntree = mjsize_usize(model.ntree);
    let ntendon = mjsize_usize(model.ntendon);
    let cnstr_enabled = !model_disabled(model, DisableFlags::CONSTRAINT);
    let limit_enabled = cnstr_enabled && !model_disabled(model, DisableFlags::LIMIT);
    let fric_enabled = cnstr_enabled && !model_disabled(model, DisableFlags::FRICTIONLOSS);
    let metric = is_metric(model);
    let mut nwoke = 0_usize;

    for i in 0..ntendon {
        let treenum = model.tendon_treenum[i];
        if treenum < 2 {
            continue;
        }
        let has_limit =
            limit_enabled && treenum == 2 && tendon_limit(model, &data.ten_length, i) != 0;
        let has_friction = fric_enabled && treenum == 2 && model.tendon_frictionloss[i] > 0.0;
        let is_constraint = has_limit || has_friction;
        let is_metric_ten = metric && eff_tendon_possible(model, i);
        if !is_constraint && !is_metric_ten {
            continue;
        }

        if treenum == 2 {
            let tree1 = idx(model.tendon_treeid[2 * i]);
            let tree2 = idx(model.tendon_treeid[2 * i + 1]);
            let awake1 = data.tree_awake[tree1] != 0;
            let awake2 = data.tree_awake[tree2] != 0;
            if awake1 != awake2 {
                let (sleeping_tree, wakeval) = if awake1 {
                    (tree2, data.tree_asleep[tree1])
                } else {
                    (tree1, data.tree_asleep[tree2])
                };
                if let Ok(w) = wake_island(&mut data.tree_asleep, ntree, sleeping_tree, wakeval) {
                    nwoke += w;
                }
            }
        } else {
            let start = idx(model.ten_J_rowadr[i]);
            let end = start + idx(model.ten_J_rownnz[i]);
            let mut any_awake = false;
            let mut wakeval: i32 = 0;
            for j in start..end {
                let tree = idx(model.dof_treeid[idx(model.ten_J_colind[j])]);
                if data.tree_awake[tree] != 0 {
                    any_awake = true;
                    wakeval = wakeval.min(data.tree_asleep[tree]);
                }
            }
            if any_awake {
                for j in start..end {
                    let tree = idx(model.dof_treeid[idx(model.ten_J_colind[j])]);
                    if data.tree_asleep[tree] >= 0
                        && let Ok(w) = wake_island(&mut data.tree_asleep, ntree, tree, wakeval)
                    {
                        nwoke += w;
                    }
                }
            }
        }
    }

    nwoke
}

/// Wake sleeping trees coupled to awake trees or distinct sleep cycles through active equality
/// constraints (`mj_wakeEquality`).
///
/// # Errors
/// Returns [`SleepError`] if an unsupported tendon equality is active under sleep or a cycle is corrupt.
#[allow(clippy::too_many_lines)]
pub fn wake_equality(model: &MjModel, data: &mut MjData) -> Result<usize, SleepError> {
    if !model_enabled(model, EnableFlags::SLEEP) {
        return Ok(0);
    }
    let ntree = mjsize_usize(model.ntree);
    let neq = mjsize_usize(model.neq);
    let mut nwoke = 0_usize;

    for i in 0..neq {
        if !data.eq_active[i] {
            continue;
        }
        let id1 = model.eq_obj1id[i];
        let id2 = model.eq_obj2id[i];

        let (body1, body2, tree1, tree2) = match EqualityType::try_from(model.eq_type[i]) {
            Ok(EqualityType::Connect | EqualityType::Weld) => {
                let (b1, b2) = if model.eq_objtype[i] == (ObjType::Body as i32) {
                    (id1, id2)
                } else {
                    (model.site_bodyid[idx(id1)], model.site_bodyid[idx(id2)])
                };
                (
                    b1,
                    b2,
                    model.body_treeid[idx(b1)],
                    model.body_treeid[idx(b2)],
                )
            }
            Ok(EqualityType::Joint) => {
                let b1 = if id1 >= 0 {
                    model.jnt_bodyid[idx(id1)]
                } else {
                    -1
                };
                let b2 = if id2 >= 0 {
                    model.jnt_bodyid[idx(id2)]
                } else {
                    -1
                };
                let t1 = if b1 >= 0 {
                    model.body_treeid[idx(b1)]
                } else {
                    -1
                };
                let t2 = if b2 >= 0 {
                    model.body_treeid[idx(b2)]
                } else {
                    -1
                };
                (b1, b2, t1, t2)
            }
            Ok(EqualityType::Tendon) => {
                return Err(SleepError::TendonEqualitySleepUnsupported);
            }
            Ok(EqualityType::Flex | EqualityType::FlexStrain) => {
                let f = idx(id1);
                let (body_slice, num, total) = flex_body_slice(model, f);
                let mut any_awake = false;
                let mut wakeval: i32 = 0;
                for j in 0..total {
                    let b = flex_body_at(model, f, body_slice, num, j);
                    if let Ok(bu) = usize::try_from(b)
                        && let Ok(tu) = usize::try_from(model.body_treeid[bu])
                        && data.tree_awake[tu] != 0
                    {
                        any_awake = true;
                        wakeval = wakeval.min(data.tree_asleep[tu]);
                    }
                }
                if any_awake {
                    for j in 0..total {
                        let b = flex_body_at(model, f, body_slice, num, j);
                        if let Ok(bu) = usize::try_from(b)
                            && let Ok(tu) = usize::try_from(model.body_treeid[bu])
                            && data.tree_asleep[tu] >= 0
                        {
                            nwoke += wake_island(&mut data.tree_asleep, ntree, tu, wakeval)?;
                        }
                    }
                }
                continue;
            }
            _ => continue,
        };

        let s1 = if let Ok(t1) = usize::try_from(tree1) {
            decode_sleep_state(data.tree_awake[t1])
        } else if let Ok(b1) = usize::try_from(body1) {
            decode_sleep_state(data.body_awake[b1])
        } else {
            SleepState::Static
        };
        let s2 = if let Ok(t2) = usize::try_from(tree2) {
            decode_sleep_state(data.tree_awake[t2])
        } else if let Ok(b2) = usize::try_from(body2) {
            decode_sleep_state(data.body_awake[b2])
        } else {
            SleepState::Static
        };

        if s1 != SleepState::Asleep && s2 != SleepState::Asleep {
            continue;
        }
        if s1 == SleepState::Static || s2 == SleepState::Static {
            continue;
        }
        if tree1 == tree2 {
            continue;
        }

        if s1 == SleepState::Asleep && s2 == SleepState::Asleep {
            let (t1, t2) = (idx(tree1), idx(tree2));
            let cycle1 = sleep_cycle(&data.tree_asleep, ntree, t1);
            let cycle2 = sleep_cycle(&data.tree_asleep, ntree, t2);
            if cycle1 != cycle2 {
                nwoke += wake_island(&mut data.tree_asleep, ntree, t1, MJ_TREE_AWAKE)?;
                nwoke += wake_island(&mut data.tree_asleep, ntree, t2, MJ_TREE_AWAKE)?;
            }
            continue;
        }

        let sleeping_tree = if s1 == SleepState::Asleep {
            idx(tree1)
        } else {
            idx(tree2)
        };
        nwoke += wake_island(&mut data.tree_asleep, ntree, sleeping_tree, MJ_TREE_AWAKE)?;
    }

    Ok(nwoke)
}

fn sleep_one_tree(
    model: &MjModel,
    data: &mut MjData,
    current: usize,
    next: i32,
) -> Result<(), SleepError> {
    let state = data.tree_asleep[current];
    if state != -1 {
        return Err(SleepError::TreeNotReadyToSleep {
            tree: current,
            state,
        });
    }
    data.tree_asleep[current] = next;

    let dadr = idx(model.tree_dofadr[current]);
    let dnum = idx(model.tree_dofnum[current]);
    data.qvel[dadr..dadr + dnum].fill(0.0);
    data.qacc[dadr..dadr + dnum].fill(0.0);
    data.cdof_dot[6 * dadr..6 * (dadr + dnum)].fill(0.0);

    let badr = idx(model.tree_bodyadr[current]);
    let bnum = idx(model.tree_bodynum[current]);
    data.cvel[6 * badr..6 * (badr + bnum)].fill(0.0);
    Ok(())
}

/// Advance tree sleep countdowns and transition under-tolerance islands and unconstrained trees
/// into sleeping permutation cycles (`mj_sleep`).
///
/// # Errors
/// Returns [`SleepError`] if a sleeping tree is found inside an active island.
pub fn sleep(model: &MjModel, data: &mut MjData) -> Result<usize, SleepError> {
    let ntree = mjsize_usize(model.ntree);
    let nisland = usize::try_from(data.nisland.max(0)).unwrap_or(0);
    if !model_enabled(model, EnableFlags::SLEEP) {
        return Ok(0);
    }
    if data.nefc > 0 && nisland == 0 {
        return Ok(0);
    }

    for i in 0..ntree {
        if data.tree_asleep[i] >= 0 {
            continue;
        }
        if tree_can_sleep(model, data, i, model.opt.sleep_tolerance) {
            if data.tree_asleep[i] < -1 {
                data.tree_asleep[i] += 1;
            }
        } else {
            data.tree_asleep[i] = MJ_TREE_AWAKE;
        }
    }

    let _ = wake_non_metric_flex(model, data, false);

    let mut nslept = 0_usize;
    for island in 0..nisland {
        let start = idx(data.island_itreeadr[island]);
        let count = idx(data.island_ntree[island]);
        let end = start + count;
        let mut can_sleep = true;
        for j in start..end {
            let tree = idx(data.map_itree2tree[j]);
            let ta = data.tree_asleep[tree];
            if ta < -1 {
                can_sleep = false;
                break;
            } else if ta >= 0 {
                return Err(SleepError::SleepingTreeInIsland { tree, island });
            }
        }
        if can_sleep {
            for i in 0..count {
                let current = idx(data.map_itree2tree[start + i]);
                let next = if i + 1 == count {
                    data.map_itree2tree[start]
                } else {
                    data.map_itree2tree[start + i + 1]
                };
                sleep_one_tree(model, data, current, next)?;
            }
            nslept += count;
        }
    }

    let start = if nisland > 0 {
        idx(data.island_itreeadr[nisland - 1]) + idx(data.island_ntree[nisland - 1])
    } else {
        0
    };
    for j in start..ntree {
        let tree_i32 = if nisland > 0 {
            data.map_itree2tree[j]
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            {
                j as i32
            }
        };
        let tree = idx(tree_i32);
        if data.tree_asleep[tree] == -1 {
            sleep_one_tree(model, data, tree, tree_i32)?;
            nslept += 1;
        }
    }

    Ok(nslept)
}

fn subtree_sleep_state(model: &MjModel, data: &MjData, root_body: usize) -> SleepState {
    let self_state = decode_sleep_state(data.body_awake[root_body]);
    if self_state != SleepState::Static {
        return self_state;
    }
    let nbody = mjsize_usize(model.nbody);
    let mut has_asleep = false;
    for (b, &awake) in data
        .body_awake
        .iter()
        .enumerate()
        .take(nbody)
        .skip(root_body + 1)
    {
        let mut p = b;
        while p > root_body {
            p = idx(model.body_parentid[p]);
        }
        if p != root_body {
            break;
        }
        match decode_sleep_state(awake) {
            SleepState::Awake => return SleepState::Awake,
            SleepState::Asleep => has_asleep = true,
            SleepState::Static => {}
        }
    }
    if has_asleep {
        SleepState::Asleep
    } else {
        SleepState::Static
    }
}

fn flex_sleep_state(model: &MjModel, data: &MjData, f: usize) -> SleepState {
    let (body_slice, num, total) = flex_body_slice(model, f);
    let mut has_asleep = false;
    for j in 0..total {
        let b = flex_body_at(model, f, body_slice, num, j);
        if let Ok(bu) = usize::try_from(b)
            && model.body_treeid[bu] >= 0
        {
            if data.body_awake[bu] == (SleepState::Awake as i32) {
                return SleepState::Awake;
            }
            has_asleep = true;
        }
    }
    if has_asleep {
        SleepState::Asleep
    } else {
        SleepState::Static
    }
}

fn equality_sleep_state(model: &MjModel, data: &MjData, eq_id: usize) -> SleepState {
    let obj_type = match EqualityType::try_from(model.eq_type[eq_id]) {
        Ok(EqualityType::Connect | EqualityType::Weld) => {
            ObjType::try_from(model.eq_objtype[eq_id]).unwrap_or(ObjType::Unknown)
        }
        Ok(EqualityType::Joint) => ObjType::Joint,
        Ok(EqualityType::Tendon) => ObjType::Tendon,
        Ok(EqualityType::Flex | EqualityType::FlexStrain) => ObjType::Flex,
        _ => return SleepState::Awake,
    };
    let id1 = model.eq_obj1id[eq_id];
    let id2 = model.eq_obj2id[eq_id];
    let s1 = usize::try_from(id1).ok().map_or(SleepState::Static, |u| {
        sleep_state_or_awake(model, data, obj_type, u)
    });
    let s2 = usize::try_from(id2).ok().map_or(SleepState::Static, |u| {
        sleep_state_or_awake(model, data, obj_type, u)
    });

    if s1 != SleepState::Awake && s2 != SleepState::Awake {
        SleepState::Asleep
    } else {
        SleepState::Awake
    }
}

fn sensor_sleep_state(model: &MjModel, data: &MjData, sens_id: usize) -> SleepState {
    let stype = SensorType::try_from(model.sensor_type[sens_id]);
    let objtype = ObjType::try_from(model.sensor_objtype[sens_id]).unwrap_or(ObjType::Unknown);
    let reftype = ObjType::try_from(model.sensor_reftype[sens_id]).unwrap_or(ObjType::Unknown);
    let objid = usize::try_from(model.sensor_objid[sens_id]).unwrap_or(0);
    let refid = usize::try_from(model.sensor_refid[sens_id]).unwrap_or(0);

    match stype {
        Ok(SensorType::User | SensorType::Plugin | SensorType::Rangefinder) => {
            return SleepState::Awake;
        }
        Ok(SensorType::Contact) if objtype == ObjType::Site || reftype == ObjType::Site => {
            return SleepState::Awake;
        }
        Ok(SensorType::Tactile) => {
            return if sleep_state_or_awake(model, data, reftype, refid) == SleepState::Asleep {
                SleepState::Asleep
            } else {
                SleepState::Awake
            };
        }
        _ => {}
    }

    let use_obj_subtree = (objtype == ObjType::XBody
        && matches!(stype, Ok(SensorType::Contact | SensorType::InsideSite)))
        || (stype == Ok(SensorType::InsideSite)
            && objtype == ObjType::Body
            && objid > 0
            && model.body_mass[objid] < MJ_MINVAL
            && model.body_subtreemass[objid] >= MJ_MINVAL);

    let s_obj = if use_obj_subtree {
        subtree_sleep_state(model, data, objid)
    } else {
        sleep_state_or_awake(model, data, objtype, objid)
    };

    let s_ref = if stype == Ok(SensorType::Contact) && reftype == ObjType::XBody {
        subtree_sleep_state(model, data, refid)
    } else {
        sleep_state_or_awake(model, data, reftype, refid)
    };

    if objtype == ObjType::Unknown && reftype == ObjType::Unknown {
        SleepState::Awake
    } else if objtype == ObjType::Unknown {
        if s_ref == SleepState::Asleep {
            SleepState::Asleep
        } else {
            SleepState::Awake
        }
    } else if reftype == ObjType::Unknown {
        if s_obj == SleepState::Asleep {
            SleepState::Asleep
        } else {
            SleepState::Awake
        }
    } else if s_obj == SleepState::Awake || s_ref == SleepState::Awake {
        SleepState::Awake
    } else {
        SleepState::Asleep
    }
}

/// Query the runtime [`SleepState`] of object `(obj_type, id)` (`mj_sleepState`).
///
/// # Errors
/// Returns [`SleepError::UnsupportedObjectType`] if `obj_type` does not participate in sleeping.
pub fn sleep_state(
    model: &MjModel,
    data: &MjData,
    obj_type: ObjType,
    id: usize,
) -> Result<SleepState, SleepError> {
    match obj_type {
        ObjType::Body | ObjType::XBody => Ok(decode_sleep_state(data.body_awake[id])),
        ObjType::Joint => Ok(joint_sleep_state(model, data, id)),
        ObjType::Dof => Ok(dof_sleep_state(model, data, id)),
        ObjType::Geom => Ok(decode_sleep_state(
            data.body_awake[idx(model.geom_bodyid[id])],
        )),
        ObjType::Site => Ok(decode_sleep_state(
            data.body_awake[idx(model.site_bodyid[id])],
        )),
        ObjType::Camera => Ok(decode_sleep_state(
            data.body_awake[idx(model.cam_bodyid[id])],
        )),
        ObjType::Light => Ok(decode_sleep_state(
            data.body_awake[idx(model.light_bodyid[id])],
        )),
        ObjType::Mesh => Ok(SleepState::Static),
        ObjType::Tendon => Ok(tendon_sleep_state(model, data, id)),
        ObjType::Equality => Ok(equality_sleep_state(model, data, id)),
        ObjType::Actuator => Ok(actuator_sleep_state(model, data, id)),
        ObjType::Sensor => Ok(sensor_sleep_state(model, data, id)),
        ObjType::Flex => Ok(flex_sleep_state(model, data, id)),
        ObjType::Unknown => Ok(SleepState::Awake),
        other => Err(SleepError::UnsupportedObjectType(other)),
    }
}

/// Non-fallible wrapper around [`sleep_state`] returning [`SleepState::Awake`] for unsupported object categories.
#[inline]
#[must_use]
pub fn sleep_state_or_awake(
    model: &MjModel,
    data: &MjData,
    obj_type: ObjType,
    id: usize,
) -> SleepState {
    sleep_state(model, data, obj_type, id).unwrap_or(SleepState::Awake)
}

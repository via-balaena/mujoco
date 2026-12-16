// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Contact parameter mixing, global override assignment, and arena-tracked contact registration
//! (`mj_mixFriction`, `mj_mixSolRef`, `mj_mixSolImp`, `mj_contactParam`, `mj_assign*`, `mj_addContact`).

#![allow(clippy::manual_midpoint)]

use mujoco_types::{
    ConeType, EnableFlags, FricMix, MJ_MINMU, MJ_NIMP, MJ_NREF, MjContact, MjData, MjModel, Real,
    SolMix, WarningType,
};

use crate::core_util::warning;
use crate::math::{mju_max, mju_min};

#[inline]
fn model_enabled(model: &MjModel, flag: EnableFlags) -> bool {
    #[allow(clippy::cast_sign_loss)]
    EnableFlags::from_bits_retain(model.opt.enableflags as u32).contains(flag)
}

/// Mix two 3D contact friction vectors `[sliding, torsional, rolling]` according to `fricmix` (`mj_mixFriction`).
pub fn mix_friction(fri: &mut [Real; 3], friction1: &[Real], friction2: &[Real], fricmix: i32) {
    let mode = FricMix::try_from(fricmix).unwrap_or(FricMix::Max);
    for i in 0..3 {
        let f1 = friction1[i];
        let f2 = friction2[i];
        fri[i] = match mode {
            FricMix::Max => mju_max(f1, f2),
            FricMix::Geometric => {
                let p1 = if f1 > 0.0 { f1 } else { 0.0 };
                let p2 = if f2 > 0.0 { f2 } else { 0.0 };
                (p1 * p2).sqrt()
            }
            FricMix::Min => mju_min(f1, f2),
        };
    }
}

/// Mix two contact solver reference vectors `[timeconst, dampratio]` (or negative direct `[-k, -b]`)
/// according to `solmix` (`mj_mixSolRef`).
pub fn mix_sol_ref(solref: &mut [Real; MJ_NREF], solref1: &[Real], solref2: &[Real], solmix: i32) {
    let r10 = solref1[0];
    let r11 = solref1[1];
    let r20 = solref2[0];
    let r21 = solref2[1];

    if SolMix::try_from(solmix) == Ok(SolMix::Series) {
        let std1 = r10 > 0.0 && r11 > 0.0;
        let std2 = r20 > 0.0 && r21 > 0.0;
        let dir1 = r10 <= 0.0 && r11 <= 0.0;
        let dir2 = r20 <= 0.0 && r21 <= 0.0;

        if (std1 || dir1) && (std2 || dir2) {
            let k1_zero = dir1 && r10 == 0.0;
            let k2_zero = dir2 && r20 == 0.0;
            if k1_zero || k2_zero {
                let b = if k1_zero && k2_zero {
                    let b1 = -r11;
                    let b2 = -r21;
                    if b1 > 0.0 && b2 > 0.0 {
                        let lo = mju_min(b1, b2);
                        let hi = mju_max(b1, b2);
                        2.0 * lo / (1.0 + lo / hi)
                    } else {
                        0.0
                    }
                } else if k1_zero {
                    -r11
                } else {
                    -r21
                };
                solref[0] = 0.0;
                solref[1] = if b > 0.0 { -b } else { 0.0 };
                return;
            }

            let s1 = if std1 { r10 * r11 } else { 1.0 / (-r10).sqrt() };
            let s2 = if std2 { r20 * r21 } else { 1.0 / (-r20).sqrt() };
            let z1 = if std1 { r11 } else { -r11 * s1 / 2.0 };
            let z2 = if std2 { r21 } else { -r21 * s2 / 2.0 };
            let smax = mju_max(s1, s2);
            if smax > 0.0 {
                let u1 = s1 / smax;
                let u2 = s2 / smax;
                let c1 = u1 * u1;
                let c2 = u2 * u2;
                let csum = c1 + c2;
                let zeta = (c1 * z1 + c2 * z2) / csum;
                let s = smax * (csum / 2.0).sqrt();

                if std1 && std2 {
                    solref[0] = s / zeta;
                    solref[1] = zeta;
                } else {
                    let inv_s = 1.0 / s;
                    let b = 2.0 * inv_s * zeta;
                    solref[0] = -(inv_s * inv_s);
                    solref[1] = if b > 0.0 { -b } else { 0.0 };
                }
                return;
            }
        }
    }

    if r10 > 0.0 && r20 > 0.0 {
        solref[0] = (r10 + r20) / 2.0;
        solref[1] = (r11 + r21) / 2.0;
    } else {
        solref[0] = mju_min(r10, r20);
        solref[1] = mju_min(r11, r21);
    }
}

/// Mix two contact solver impedance vectors `[d0, dwidth, width, midpoint, power]` according to `solmix` (`mj_mixSolImp`).
pub fn mix_sol_imp(solimp: &mut [Real; MJ_NIMP], solimp1: &[Real], solimp2: &[Real], solmix: i32) {
    if SolMix::try_from(solmix) == Ok(SolMix::Series) {
        for i in 0..2 {
            let d1 = solimp1[i];
            let d2 = solimp2[i];
            if d1 > 0.0 && d2 > 0.0 {
                let lo = mju_min(d1, d2);
                let hi = mju_max(d1, d2);
                solimp[i] = 2.0 * lo / (1.0 + lo / hi);
            } else {
                solimp[i] = 0.0;
            }
        }
        for i in 2..MJ_NIMP {
            solimp[i] = (solimp1[i] + solimp2[i]) / 2.0;
        }
        return;
    }

    for i in 0..MJ_NIMP {
        solimp[i] = (solimp1[i] + solimp2[i]) / 2.0;
    }
}

/// Compute combined contact `condim`, `solref`, `solimp`, 5D `friction`, and `adhesion` for a
/// geom-geom, geom-flex, or flex-flex pair (`mj_contactParam`).
///
/// Pass `f1 < 0` (`g1 >= 0`) for a geom participant or `f1 >= 0` for a flex participant.
/// Normalizes invalid programmatic `condim` values (`2`, `5`, `< 1`, `> 6`) safely (`D-ELLIPTIC-CONDIM2`).
#[allow(clippy::too_many_arguments, clippy::cast_sign_loss)]
pub fn contact_param(
    model: &MjModel,
    condim: &mut i32,
    solref: &mut [Real; MJ_NREF],
    solimp: &mut [Real; MJ_NIMP],
    friction: &mut [Real; 5],
    adhesion: &mut Real,
    g1: i32,
    g2: i32,
    f1: i32,
    f2: i32,
) {
    let (priority1, condim1, solref1, solimp1, friction1, adhesion1) = if f1 < 0 {
        let g = g1 as usize;
        (
            model.geom_priority[g],
            model.geom_condim[g],
            &model.geom_solref[g * MJ_NREF..(g + 1) * MJ_NREF],
            &model.geom_solimp[g * MJ_NIMP..(g + 1) * MJ_NIMP],
            &model.geom_friction[g * 3..(g + 1) * 3],
            model.geom_adhesion[g],
        )
    } else {
        let f = f1 as usize;
        (
            model.flex_priority[f],
            model.flex_condim[f],
            &model.flex_solref[f * MJ_NREF..(f + 1) * MJ_NREF],
            &model.flex_solimp[f * MJ_NIMP..(f + 1) * MJ_NIMP],
            &model.flex_friction[f * 3..(f + 1) * 3],
            0.0,
        )
    };

    let (priority2, condim2, solref2, solimp2, friction2, adhesion2) = if f2 < 0 {
        let g = g2 as usize;
        (
            model.geom_priority[g],
            model.geom_condim[g],
            &model.geom_solref[g * MJ_NREF..(g + 1) * MJ_NREF],
            &model.geom_solimp[g * MJ_NIMP..(g + 1) * MJ_NIMP],
            &model.geom_friction[g * 3..(g + 1) * 3],
            model.geom_adhesion[g],
        )
    } else {
        let f = f2 as usize;
        (
            model.flex_priority[f],
            model.flex_condim[f],
            &model.flex_solref[f * MJ_NREF..(f + 1) * MJ_NREF],
            &model.flex_solimp[f * MJ_NIMP..(f + 1) * MJ_NIMP],
            &model.flex_friction[f * 3..(f + 1) * 3],
            0.0,
        )
    };

    let mut fri = [0.0 as Real; 3];
    match priority1.cmp(&priority2) {
        core::cmp::Ordering::Greater => {
            *condim = condim1;
            solref.copy_from_slice(solref1);
            solimp.copy_from_slice(solimp1);
            fri.copy_from_slice(friction1);
            *adhesion = adhesion1;
        }
        core::cmp::Ordering::Less => {
            *condim = condim2;
            solref.copy_from_slice(solref2);
            solimp.copy_from_slice(solimp2);
            fri.copy_from_slice(friction2);
            *adhesion = adhesion2;
        }
        core::cmp::Ordering::Equal => {
            *adhesion = adhesion1 + adhesion2;
            *condim = condim1.max(condim2);
            mix_sol_ref(solref, solref1, solref2, model.opt.solmix);
            mix_sol_imp(solimp, solimp1, solimp2, model.opt.solmix);
            mix_friction(&mut fri, friction1, friction2, model.opt.fricmix);
        }
    }

    friction[0] = fri[0];
    friction[1] = fri[0];
    friction[2] = fri[1];
    friction[3] = fri[2];
    friction[4] = fri[2];

    // Guard programmatic invalid condim values (`D-ELLIPTIC-CONDIM2`: valid condims are {1, 3, 4, 6},
    // plus 2 only under pyramidal cones if mutated in code, clamped to valid {1, 3, 4, 6} under elliptic).
    *condim = match *condim {
        d if d <= 1 => 1,
        2 if model.opt.cone != (ConeType::Elliptic as i32) => 2,
        4 => 4,
        5 | 6.. => 6,
        _ => 3,
    };
}

/// Clamp and assign 5D contact friction, applying `opt.o_friction` when [`EnableFlags::OVERRIDE`] is set (`mj_assignFriction`).
#[inline]
pub fn assign_friction(model: &MjModel, target: &mut [Real; 5], source: &[Real]) {
    let src = if model_enabled(model, EnableFlags::OVERRIDE) {
        &model.opt.o_friction[..]
    } else {
        &source[..5]
    };
    for (dst, &val) in target.iter_mut().zip(src.iter()) {
        *dst = mju_max(MJ_MINMU, val);
    }
}

/// Assign contact solver reference parameters, applying `opt.o_solref` when [`EnableFlags::OVERRIDE`] is set (`mj_assignRef`).
#[inline]
pub fn assign_ref(model: &MjModel, target: &mut [Real; MJ_NREF], source: &[Real]) {
    if model_enabled(model, EnableFlags::OVERRIDE) {
        target.copy_from_slice(&model.opt.o_solref);
    } else {
        target.copy_from_slice(&source[..MJ_NREF]);
    }
}

/// Assign contact solver impedance parameters, applying `opt.o_solimp` when [`EnableFlags::OVERRIDE`] is set (`mj_assignImp`).
#[inline]
pub fn assign_imp(model: &MjModel, target: &mut [Real; MJ_NIMP], source: &[Real]) {
    if model_enabled(model, EnableFlags::OVERRIDE) {
        target.copy_from_slice(&model.opt.o_solimp);
    } else {
        target.copy_from_slice(&source[..MJ_NIMP]);
    }
}

/// Return effective contact margin, applying `opt.o_margin` when [`EnableFlags::OVERRIDE`] is set (`mj_assignMargin`).
#[inline]
pub fn assign_margin(model: &MjModel, source: Real) -> Real {
    if model_enabled(model, EnableFlags::OVERRIDE) {
        model.opt.o_margin
    } else {
        source
    }
}

/// Append `con` to `data.contact` with exact `Arena` byte accounting (`mj_addContact`).
///
/// Invalidates any post-contact `efc_*` allocations via [`MjData::clear_efc`], allocates
/// `size_of::<MjContact>()` bytes on `data.arena`, and returns `0` on success or `1` (raising
/// [`WarningType::ContactFull`]) when the arena is full.
pub fn add_contact(_model: &MjModel, data: &mut MjData, con: &MjContact) -> i32 {
    data.clear_efc();
    if data
        .arena
        .alloc_arena(
            core::mem::size_of::<MjContact>(),
            core::mem::align_of::<MjContact>(),
        )
        .is_err()
    {
        warning(data, WarningType::ContactFull, data.ncon);
        return 1;
    }
    data.contact.push(*con);
    data.ncon += 1;
    0
}

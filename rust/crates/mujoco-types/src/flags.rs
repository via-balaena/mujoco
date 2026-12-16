// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Bitflag types matching MuJoCo 4.1.1's `mjtDisableBit`, `mjtEnableBit`, and `mjtState`.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Not};

macro_rules! impl_bitflags {
    ($Name:ident, $Repr:ty) => {
        impl $Name {
            /// Empty flag set (`0`).
            pub const EMPTY: Self = Self(0);

            /// Construct from raw integer bits, retaining all bits.
            #[must_use]
            pub const fn from_bits_retain(bits: $Repr) -> Self {
                Self(bits)
            }

            /// Return the underlying raw integer bits.
            pub const fn bits(self) -> $Repr {
                self.0
            }

            /// Return `true` when no bits are set.
            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }

            /// Return `true` when all bits in `other` are set in `self`.
            pub const fn contains(self, other: Self) -> bool {
                (self.0 & other.0) == other.0
            }

            /// Return the union of `self` and `other`.
            #[must_use]
            pub const fn union(self, other: Self) -> Self {
                Self(self.0 | other.0)
            }

            /// Return the intersection of `self` and `other`.
            #[must_use]
            pub const fn intersection(self, other: Self) -> Self {
                Self(self.0 & other.0)
            }
        }

        impl BitOr for $Name {
            type Output = Self;
            fn bitor(self, rhs: Self) -> Self::Output {
                Self(self.0 | rhs.0)
            }
        }

        impl BitOrAssign for $Name {
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }

        impl BitAnd for $Name {
            type Output = Self;
            fn bitand(self, rhs: Self) -> Self::Output {
                Self(self.0 & rhs.0)
            }
        }

        impl BitAndAssign for $Name {
            fn bitand_assign(&mut self, rhs: Self) {
                self.0 &= rhs.0;
            }
        }

        impl Not for $Name {
            type Output = Self;
            fn not(self) -> Self::Output {
                Self(!self.0)
            }
        }
    };
}

/// Feature disable bitmask matching MuJoCo 4.1.1 `mjtDisableBit` (`mjNDISABLE = 20`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(transparent)]
pub struct DisableFlags(u32);

impl_bitflags!(DisableFlags, u32);

impl DisableFlags {
    /// Disable entire constraint solver (`mjDSBL_CONSTRAINT`).
    pub const CONSTRAINT: Self = Self(1 << 0);
    /// Disable equality constraints (`mjDSBL_EQUALITY`).
    pub const EQUALITY: Self = Self(1 << 1);
    /// Disable joint and tendon frictionloss constraints (`mjDSBL_FRICTIONLOSS`).
    pub const FRICTIONLOSS: Self = Self(1 << 2);
    /// Disable joint and tendon limit constraints (`mjDSBL_LIMIT`).
    pub const LIMIT: Self = Self(1 << 3);
    /// Disable contact constraints (`mjDSBL_CONTACT`).
    pub const CONTACT: Self = Self(1 << 4);
    /// Disable passive spring forces (`mjDSBL_SPRING`).
    pub const SPRING: Self = Self(1 << 5);
    /// Disable passive damping forces (`mjDSBL_DAMPER`).
    pub const DAMPER: Self = Self(1 << 6);
    /// Disable gravitational forces (`mjDSBL_GRAVITY`).
    pub const GRAVITY: Self = Self(1 << 7);
    /// Disable clamping control to specified range (`mjDSBL_CLAMPCTRL`).
    pub const CLAMPCTRL: Self = Self(1 << 8);
    /// Disable warmstarting constraint solver (`mjDSBL_WARMSTART`).
    pub const WARMSTART: Self = Self(1 << 9);
    /// Disable parent-child collision filtering (`mjDSBL_FILTERPARENT`).
    pub const FILTERPARENT: Self = Self(1 << 10);
    /// Disable actuation forces (`mjDSBL_ACTUATION`).
    pub const ACTUATION: Self = Self(1 << 11);
    /// Disable `solref[0] >= 2 * timestep` integrator safety clamp (`mjDSBL_REFSAFE`).
    pub const REFSAFE: Self = Self(1 << 12);
    /// Disable sensor evaluation (`mjDSBL_SENSOR`).
    pub const SENSOR: Self = Self(1 << 13);
    /// Disable BVH mid-phase collision filtering (`mjDSBL_MIDPHASE`).
    pub const MIDPHASE: Self = Self(1 << 14);
    /// Disable implicit joint damping in Euler integrator (`mjDSBL_EULERDAMP`).
    pub const EULERDAMP: Self = Self(1 << 15);
    /// Disable automatic reset on numerical divergence (`mjDSBL_AUTORESET`).
    pub const AUTORESET: Self = Self(1 << 16);
    /// Disable native convex collision detection (`mjDSBL_NATIVECCD`).
    pub const NATIVECCD: Self = Self(1 << 17);
    /// Disable constraint island discovery (`mjDSBL_ISLAND`).
    pub const ISLAND: Self = Self(1 << 18);
    /// Disable multiple CCD contact points (`mjDSBL_MULTICCD`).
    pub const MULTICCD: Self = Self(1 << 19);

    /// Total number of defined disable flags (`mjNDISABLE`).
    pub const COUNT: usize = 20;
}

/// Optional feature enable bitmask matching MuJoCo 4.1.1 `mjtEnableBit` (`mjNENABLE = 9`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(transparent)]
pub struct EnableFlags(u32);

impl_bitflags!(EnableFlags, u32);

impl EnableFlags {
    /// Override contact solver parameters globally (`mjENBL_OVERRIDE`).
    pub const OVERRIDE: Self = Self(1 << 0);
    /// Enable potential and kinetic energy computation (`mjENBL_ENERGY`).
    pub const ENERGY: Self = Self(1 << 1);
    /// Enable forward/inverse dynamics comparison (`mjENBL_FWDINV`).
    pub const FWDINV: Self = Self(1 << 2);
    /// Enable discrete-time inverse dynamics (`mjENBL_INVDISCRETE`).
    pub const INVDISCRETE: Self = Self(1 << 3);
    /// Enable tree sleeping (`mjENBL_SLEEP`).
    pub const SLEEP: Self = Self(1 << 4);
    /// Enable exact diagonal of constraint inertia (`mjENBL_DIAGEXACT`).
    pub const DIAGEXACT: Self = Self(1 << 5);
    /// Enable IPC flex contact mode of discrete integrator (`mjENBL_IPC`).
    pub const IPC: Self = Self(1 << 6);
    /// Enable speculative contacts (`mjENBL_SPECULATIVE`).
    pub const SPECULATIVE: Self = Self(1 << 7);
    /// Enable primal `NoSlip` solver for Newton and CG (`mjENBL_PRIMALNOSLIP`).
    pub const PRIMALNOSLIP: Self = Self(1 << 8);

    /// Total number of defined enable flags (`mjNENABLE`).
    pub const COUNT: usize = 9;
}

/// Simulation state component bitmask matching MuJoCo 4.1.1 `mjtState` (`mjNSTATE = 15`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(transparent)]
pub struct StateSpec(u32);

impl_bitflags!(StateSpec, u32);

impl StateSpec {
    /// Simulation time (`mjSTATE_TIME`).
    pub const TIME: Self = Self(1 << 0);
    /// Generalized positions (`mjSTATE_QPOS`).
    pub const QPOS: Self = Self(1 << 1);
    /// Generalized velocities (`mjSTATE_QVEL`).
    pub const QVEL: Self = Self(1 << 2);
    /// Actuator activations (`mjSTATE_ACT`).
    pub const ACT: Self = Self(1 << 3);
    /// Control and sensor history buffers (`mjSTATE_HISTORY`).
    pub const HISTORY: Self = Self(1 << 4);
    /// Warmstart acceleration (`mjSTATE_WARMSTART`).
    pub const WARMSTART: Self = Self(1 << 5);
    /// Actuator controls (`mjSTATE_CTRL`).
    pub const CTRL: Self = Self(1 << 6);
    /// Applied generalized forces (`mjSTATE_QFRC_APPLIED`).
    pub const QFRC_APPLIED: Self = Self(1 << 7);
    /// Applied Cartesian wrenches (`mjSTATE_XFRC_APPLIED`).
    pub const XFRC_APPLIED: Self = Self(1 << 8);
    /// Active equality constraint flags (`mjSTATE_EQ_ACTIVE`).
    pub const EQ_ACTIVE: Self = Self(1 << 9);
    /// Mocap body positions (`mjSTATE_MOCAP_POS`).
    pub const MOCAP_POS: Self = Self(1 << 10);
    /// Mocap body orientations (`mjSTATE_MOCAP_QUAT`).
    pub const MOCAP_QUAT: Self = Self(1 << 11);
    /// User data array (`mjSTATE_USERDATA`).
    pub const USERDATA: Self = Self(1 << 12);
    /// Plugin state array (`mjSTATE_PLUGIN`).
    pub const PLUGIN: Self = Self(1 << 13);
    /// Plastic deformation state (`mjSTATE_PLASTIC`).
    pub const PLASTIC: Self = Self(1 << 14);

    /// Total number of elementary state components (`mjNSTATE`).
    pub const COUNT: usize = 15;

    /// Physics state (`QPOS | QVEL | ACT | HISTORY | PLASTIC`, matching `mjSTATE_PHYSICS`).
    pub const PHYSICS: Self =
        Self(Self::QPOS.0 | Self::QVEL.0 | Self::ACT.0 | Self::HISTORY.0 | Self::PLASTIC.0);

    /// Full physics state (`TIME | PHYSICS | PLUGIN`, matching `mjSTATE_FULLPHYSICS`).
    pub const FULLPHYSICS: Self = Self(Self::TIME.0 | Self::PHYSICS.0 | Self::PLUGIN.0);

    /// User input state (`mjSTATE_USER`).
    pub const USER: Self = Self(
        Self::CTRL.0
            | Self::QFRC_APPLIED.0
            | Self::XFRC_APPLIED.0
            | Self::EQ_ACTIVE.0
            | Self::MOCAP_POS.0
            | Self::MOCAP_QUAT.0
            | Self::USERDATA.0,
    );

    /// Complete integration state (`FULLPHYSICS | USER | WARMSTART`, matching `mjSTATE_INTEGRATION`).
    pub const INTEGRATION: Self = Self(Self::FULLPHYSICS.0 | Self::USER.0 | Self::WARMSTART.0);
}

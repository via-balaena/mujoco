//! Safe RAII test-only wrapper around the in-tree C MuJoCo 4.1+ oracle (`build/lib/libmujoco`).
#![allow(clippy::similar_names)]

mod alloc_counter;
mod batch;
pub use alloc_counter::{AllocDelta, AllocSnapshot, CountingAlloc};
pub use batch::OracleBatch;

use core::fmt;
#[cfg(has_c_oracle)]
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

use mujoco_types::StateSpec;

/// Errors returned by the in-process C MuJoCo oracle wrapper.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OracleError {
    /// `build/lib/libmujoco` was not found at build time (run `cmake -B build && cmake --build build`).
    LibraryNotBuilt,
    /// Input XML, path, or identifier contained an interior NUL byte or non-UTF-8 characters.
    InteriorNul,
    /// `mj_parseXMLString`, `mj_loadXML`, or `mj_compile` rejected the input document.
    CompileFailed(String),
    /// `.mjb` serialization or deserialization failed.
    MjbFailed(String),
    /// `mj_makeData` returned null.
    AllocationFailed,
    /// State vector length did not match `mj_stateSize(m, spec)`.
    StateLengthMismatch {
        /// Provided slice length.
        got: usize,
        /// Expected state length from `mj_stateSize`.
        expected: usize,
    },
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryNotBuilt => write!(
                f,
                "in-tree C oracle (`build/lib/libmujoco`) is not built; run `cmake --build build`"
            ),
            Self::InteriorNul => write!(f, "input string contained an interior NUL byte"),
            Self::CompileFailed(msg) => write!(f, "C MuJoCo compile failed: {msg}"),
            Self::MjbFailed(msg) => write!(f, "C MuJoCo MJB operation failed: {msg}"),
            Self::AllocationFailed => write!(f, "C MuJoCo allocation returned NULL"),
            Self::StateLengthMismatch { got, expected } => {
                write!(f, "state buffer length {got} != expected {expected}")
            }
        }
    }
}

impl std::error::Error for OracleError {}

/// C-ABI `mjPreContact` record (`f64` precision) returned by C narrowphase collision routines.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct CPreContact {
    pub dist: f64,
    pub pos: [f64; 3],
    pub normal: [f64; 3],
    pub tangent: [f64; 3],
}

/// C-ABI `mjContact` record (`f64` precision) stored in C `mjData::contact[0..ncon]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)]
pub struct CContact {
    pub dist: f64,
    pub pos: [f64; 3],
    pub frame: [f64; 9],
    pub includemargin: f64,
    pub friction: [f64; 5],
    pub solref: [f64; 2],
    pub solreffriction: [f64; 2],
    pub solimp: [f64; 5],
    pub adhesion: f64,
    pub surfacevel: [f64; 3],
    pub mu: f64,
    pub dim: i32,
    pub geom1: i32,
    pub geom2: i32,
    pub geom: [i32; 2],
    pub flex: [i32; 2],
    pub elem: [i32; 2],
    pub vert: [i32; 2],
    pub exclude: i32,
    pub efc_address: i32,
}

impl Default for CContact {
    fn default() -> Self {
        Self {
            dist: 0.0,
            pos: [0.0; 3],
            frame: [0.0; 9],
            includemargin: 0.0,
            friction: [0.0; 5],
            solref: [0.0; 2],
            solreffriction: [0.0; 2],
            solimp: [0.0; 5],
            adhesion: 0.0,
            surfacevel: [0.0; 3],
            mu: 0.0,
            dim: 0,
            geom1: -1,
            geom2: -1,
            geom: [-1; 2],
            flex: [-1; 2],
            elem: [-1; 2],
            vert: [-1; 2],
            exclude: 0,
            efc_address: -1,
        }
    }
}

/// C-ABI `mjLROpt` options struct (`f64` precision) for `mj_setLengthRange`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)]
pub struct CLROpt {
    pub mode: i32,
    pub useexisting: i32,
    pub uselimit: i32,
    pub accel: f64,
    pub maxforce: f64,
    pub timeconst: f64,
    pub timestep: f64,
    pub inttotal: f64,
    pub interval: f64,
    pub tolrange: f64,
}

impl Default for CLROpt {
    fn default() -> Self {
        Self {
            mode: 1,
            useexisting: 1,
            uselimit: 0,
            accel: 20.0,
            maxforce: 0.0,
            timeconst: 1.0,
            timestep: 0.01,
            inttotal: 10.0,
            interval: 2.0,
            tolrange: 0.05,
        }
    }
}

/// C-ABI `mjcFlexPair` record (`24` bytes) for `mj_ipcCountDistinct`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct CFlexPair {
    pub pair_type: i32,
    pub idx: [i32; 4],
    pub g: i32,
}

#[cfg(has_c_oracle)]
pub(crate) mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    #[allow(non_snake_case)]
    pub struct CModelSizes {
        pub nq: i64,
        pub nv: i64,
        pub nu: i64,
        pub nactuator: i64,
        pub nout: i64,
        pub na: i64,
        pub nbody: i64,
        pub nbvh: i64,
        pub nbvhstatic: i64,
        pub nbvhdynamic: i64,
        pub noct: i64,
        pub njnt: i64,
        pub ntree: i64,
        pub nM: i64,
        pub nB: i64,
        pub nC: i64,
        pub nD: i64,
        pub ngeom: i64,
        pub nsite: i64,
        pub ncam: i64,
        pub nlight: i64,
        pub nflex: i64,
        pub nflexnode: i64,
        pub nflexvert: i64,
        pub nflexedge: i64,
        pub nflexelem: i64,
        pub nflexelemdata: i64,
        pub nflexstiffness: i64,
        pub nflexbending: i64,
        pub nefmCvert: i64,
        pub nflexelemedge: i64,
        pub nflexshelldata: i64,
        pub nflexcell: i64,
        pub nflexcagevert: i64,
        pub nflextexcoord: i64,
        pub nJfe: i64,
        pub nmesh: i64,
        pub nmeshvert: i64,
        pub nmeshnormal: i64,
        pub nmeshtexcoord: i64,
        pub nmeshface: i64,
        pub nmeshgraph: i64,
        pub nmeshhullvert: i64,
        pub nmeshhullblk: i64,
        pub nmeshpoly: i64,
        pub nmeshpolyvert: i64,
        pub nmeshpolymap: i64,
        pub nskin: i64,
        pub nskinvert: i64,
        pub nskintexvert: i64,
        pub nskinface: i64,
        pub nskinbone: i64,
        pub nskinbonevert: i64,
        pub nhfield: i64,
        pub nhfielddata: i64,
        pub ntex: i64,
        pub ntexdata: i64,
        pub nmat: i64,
        pub npair: i64,
        pub nexclude: i64,
        pub neq: i64,
        pub ntendon: i64,
        pub nJten: i64,
        pub nwrap: i64,
        pub nsensor: i64,
        pub nnumeric: i64,
        pub nnumericdata: i64,
        pub ntext: i64,
        pub ntextdata: i64,
        pub ntuple: i64,
        pub ntupledata: i64,
        pub nkey: i64,
        pub nmocap: i64,
        pub nplugin: i64,
        pub npluginattr: i64,
        pub nuser_body: i64,
        pub nuser_jnt: i64,
        pub nuser_geom: i64,
        pub nuser_site: i64,
        pub nuser_cam: i64,
        pub nuser_tendon: i64,
        pub nuser_actuator: i64,
        pub nuser_sensor: i64,
        pub nnames: i64,
        pub npaths: i64,
        pub nplastic: i64,
        pub nnames_map: i64,
        pub nJmom: i64,
        pub ngravcomp: i64,
        pub nemax: i64,
        pub njmax: i64,
        pub nconmax: i64,
        pub npolygonmax: i64,
        pub nmeshdegmax: i64,
        pub nuserdata: i64,
        pub nsensordata: i64,
        pub npluginstate: i64,
        pub nhistory: i64,
        pub narena: i64,
        pub nbuffer: i64,
    }

    const _: () = assert!(core::mem::size_of::<CModelSizes>() == 800);

    #[repr(C)]
    pub struct mjSpec {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct mjModel {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct mjWarningStat {
        pub lastinfo: c_int,
        pub number: c_int,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct mjTimerStat {
        pub duration: f64,
        pub number: c_int,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct mjSolverStat {
        pub improvement: f64,
        pub gradient: f64,
        pub lineslope: f64,
        pub nactive: c_int,
        pub nchange: c_int,
        pub neval: c_int,
        pub nupdate: c_int,
    }

    pub use super::{CContact as mjContact, CPreContact as mjPreContact};

    #[repr(C)]
    #[allow(non_snake_case)]
    pub struct mjData {
        pub narena: i64,
        pub nbuffer: i64,
        pub nplugin: c_int,
        pub pstack: usize,
        pub pbase: usize,
        pub parena: usize,
        pub threadpool: usize,
        pub threadlock: u8,
        pub maxuse_stack: i64,
        pub maxuse_arena: i64,
        pub maxuse_con: c_int,
        pub maxuse_efc: c_int,
        pub solver: [mjSolverStat; 20 * 200],
        pub solver_niter: [c_int; 20],
        pub solver_nnz: [c_int; 20],
        pub solver_fwdinv: [f64; 2],
        pub warning: [mjWarningStat; 7],
        pub timer: [mjTimerStat; 15],
        pub ncon: c_int,
        pub ne: c_int,
        pub nf: c_int,
        pub nl: c_int,
        pub nefc: c_int,
        pub nJ: c_int,
        pub efm_active: c_int,
        pub nefmK: c_int,
        pub nefmcon: c_int,
        pub nefmconK: c_int,
        pub nefmT: c_int,
        pub nefmA: c_int,
        pub nefmdof: c_int,
        pub nefmL: c_int,
        pub nY: c_int,
        pub nA: c_int,
        pub nisland: c_int,
        pub nidof: c_int,
        pub ntree_awake: c_int,
        pub nbody_awake: c_int,
        pub nparent_awake: c_int,
        pub nv_awake: c_int,
        pub flg_energypos: u8,
        pub flg_energyvel: u8,
        pub flg_subtreevel: u8,
        pub flg_rnepost: u8,
        pub time: f64,
        pub energy: [f64; 2],
        pub buffer: *mut c_void,
        pub arena: *mut c_void,
        pub qpos: *mut f64,
        pub qvel: *mut f64,
        pub act: *mut f64,
        pub history: *mut f64,
        pub plastic: *mut f64,
        pub qacc_warmstart: *mut f64,
        pub plugin_state: *mut f64,
        pub ctrl: *mut f64,
        pub qfrc_applied: *mut f64,
        pub xfrc_applied: *mut f64,
        pub eq_active: *mut u8,
        pub mocap_pos: *mut f64,
        pub mocap_quat: *mut f64,
        pub qacc: *mut f64,
        pub act_dot: *mut f64,
        pub userdata: *mut f64,
        pub sensordata: *mut f64,
        pub tree_asleep: *mut c_int,
        pub plugin: *mut c_int,
        pub plugin_data: *mut usize,
        pub xpos: *mut f64,
        pub xquat: *mut f64,
        pub xmat: *mut f64,
        pub xipos: *mut f64,
        pub xiquat: *mut f64,
        pub ximat: *mut f64,
        pub xanchor: *mut f64,
        pub xaxis: *mut f64,
        pub geom_xpos: *mut f64,
        pub geom_xquat: *mut f64,
        pub geom_xmat: *mut f64,
        pub site_xpos: *mut f64,
        pub site_xquat: *mut f64,
        pub site_xmat: *mut f64,
        pub cam_xpos: *mut f64,
        pub cam_xmat: *mut f64,
        pub light_xpos: *mut f64,
        pub light_xdir: *mut f64,
        pub subtree_com: *mut f64,
        pub cdof: *mut f64,
        pub cinert: *mut f64,
        pub flexvert_xpos: *mut f64,
        pub flexelem_aabb: *mut f64,
        pub flexelem_krot: *mut f64,
        pub flex_hessian_valid: *mut u8,
        pub flexvert_hessian: *mut f64,
        pub flexedge_hessian: *mut f64,
        pub flexedge_J: *mut f64,
        pub flexedge_length: *mut f64,
        pub bvh_aabb_dyn: *mut f64,
        pub flexvert_lambda: *mut f64,
        pub flexvert_conage: *mut c_int,
        pub ten_wrapadr: *mut c_int,
        pub ten_wrapnum: *mut c_int,
        pub ten_J: *mut f64,
        pub ten_length: *mut f64,
        pub wrap_obj: *mut c_int,
        pub wrap_xpos: *mut f64,
        pub actuator_length: *mut f64,
        pub moment_rownnz: *mut c_int,
        pub moment_rowadr: *mut c_int,
        pub moment_colind: *mut c_int,
        pub actuator_moment: *mut f64,
        pub crb: *mut f64,
        pub M: *mut f64,
        pub qLD: *mut f64,
        pub qLDiagInv: *mut f64,
        pub bvh_active: *mut u8,
        pub tree_awake: *mut c_int,
        pub body_awake: *mut c_int,
        pub body_awake_ind: *mut c_int,
        pub parent_awake_ind: *mut c_int,
        pub dof_awake_ind: *mut c_int,
        pub flexedge_velocity: *mut f64,
        pub ten_velocity: *mut f64,
        pub actuator_velocity: *mut f64,
        pub cvel: *mut f64,
        pub cdof_dot: *mut f64,
        pub qfrc_bias: *mut f64,
        pub qfrc_spring: *mut f64,
        pub qfrc_damper: *mut f64,
        pub qfrc_gravcomp: *mut f64,
        pub qfrc_fluid: *mut f64,
        pub qfrc_adhesion: *mut f64,
        pub qfrc_passive: *mut f64,
        pub subtree_linvel: *mut f64,
        pub subtree_angmom: *mut f64,
        pub qH: *mut f64,
        pub qHDiagInv: *mut f64,
        pub qDeriv: *mut f64,
        pub qLU: *mut f64,
        pub actuator_force: *mut f64,
        pub qfrc_actuator: *mut f64,
        pub qfrc_smooth: *mut f64,
        pub qacc_smooth: *mut f64,
        pub qfrc_constraint: *mut f64,
        pub qfrc_inverse: *mut f64,
        pub cacc: *mut f64,
        pub cfrc_int: *mut f64,
        pub cfrc_ext: *mut f64,
        pub contact: *mut mjContact,
        pub efc_type: *mut c_int,
        pub efc_id: *mut c_int,
        pub efc_J_rownnz: *mut c_int,
        pub efc_J_rowadr: *mut c_int,
        pub efc_J_rowsuper: *mut c_int,
        pub efc_J_colind: *mut c_int,
        pub efc_J: *mut f64,
        pub efc_pos: *mut f64,
        pub efc_margin: *mut f64,
        pub efc_frictionloss: *mut f64,
        pub efc_diagA: *mut f64,
        pub efc_KBIP: *mut f64,
        pub efc_D: *mut f64,
        pub efc_R: *mut f64,
        pub tendon_efcadr: *mut c_int,
        pub tree_island: *mut c_int,
        pub island_ntree: *mut c_int,
        pub island_itreeadr: *mut c_int,
        pub map_itree2tree: *mut c_int,
        pub dof_island: *mut c_int,
        pub island_nv: *mut c_int,
        pub island_idofadr: *mut c_int,
        pub island_dofadr: *mut c_int,
        pub map_dof2idof: *mut c_int,
        pub map_idof2dof: *mut c_int,
        pub ifrc_smooth: *mut f64,
        pub iacc_smooth: *mut f64,
        pub iacc: *mut f64,
        pub efc_island: *mut c_int,
        pub island_ne: *mut c_int,
        pub island_nf: *mut c_int,
        pub island_nefc: *mut c_int,
        pub island_iefcadr: *mut c_int,
        pub map_efc2iefc: *mut c_int,
        pub map_iefc2efc: *mut c_int,
        pub iefc_type: *mut c_int,
        pub iefc_id: *mut c_int,
        pub iefc_frictionloss: *mut f64,
        pub iefc_D: *mut f64,
        pub iefc_R: *mut f64,
        pub efc_Y_rownnz: *mut c_int,
        pub efc_Y_rowadr: *mut c_int,
        pub efc_Y_colind: *mut c_int,
        pub efc_Y: *mut f64,
        pub efc_AR_rownnz: *mut c_int,
        pub efc_AR_rowadr: *mut c_int,
        pub efc_AR_colind: *mut c_int,
        pub efc_AR: *mut f64,
        pub efc_vel: *mut f64,
        pub efc_aref: *mut f64,
        pub efm_c: *mut f64,
        pub efm_diag: *mut f64,
        pub efm_ck: *mut f64,
        pub efm_sdiag: *mut f64,
        pub efm_fluid: *mut f64,
        pub efm_tid: *mut c_int,
        pub efm_ts: *mut f64,
        pub efm_tk: *mut f64,
        pub efm_aid: *mut c_int,
        pub efm_as: *mut f64,
        pub efm_ak: *mut f64,
        pub efm_ca: *mut f64,
        pub efm_K_rownnz: *mut c_int,
        pub efm_K_rowadr: *mut c_int,
        pub efm_K_colind: *mut c_int,
        pub efm_K_val: *mut f64,
        pub efm_dofid: *mut c_int,
        pub efm_con_ind: *mut c_int,
        pub efm_con_val: *mut f64,
        pub efm_conK: *mut f64,
        pub efm_L: *mut f64,
        pub efc_b: *mut f64,
        pub iefc_aref: *mut f64,
        pub iefc_state: *mut c_int,
        pub iefc_force: *mut f64,
        pub efc_state: *mut c_int,
        pub efc_force: *mut f64,
        pub ifrc_constraint: *mut f64,
        pub signature: u64,
    }

    #[repr(C)]
    pub struct mjVFS {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub fn mj_version() -> c_int;
        pub fn mj_versionString() -> *const c_char;

        pub fn mj_defaultOption(opt: *mut c_void);
        pub fn mj_defaultVisual(vis: *mut c_void);

        pub fn mj_loadXML(
            filename: *const c_char,
            vfs: *const mjVFS,
            error: *mut c_char,
            error_sz: c_int,
        ) -> *mut mjModel;
        pub fn mj_parseXMLString(
            xml: *const c_char,
            vfs: *const mjVFS,
            error: *mut c_char,
            error_sz: c_int,
        ) -> *mut mjSpec;
        pub fn mj_parse(
            filename: *const c_char,
            content_type: *const c_char,
            vfs: *const mjVFS,
            error: *mut c_char,
            error_sz: c_int,
        ) -> *mut mjSpec;
        pub fn mj_compile(s: *mut mjSpec, vfs: *const mjVFS) -> *mut mjModel;
        pub fn mjs_getError(s: *mut mjSpec) -> *const c_char;
        pub fn mj_deleteSpec(s: *mut mjSpec);

        pub fn mj_sizeModel(m: *const mjModel) -> i64;
        pub fn mj_saveModel(
            m: *const mjModel,
            filename: *const c_char,
            buffer: *mut c_void,
            buffer_sz: i64,
        );
        pub fn mj_loadModelBuffer(buffer: *const c_void, buffer_sz: i64) -> *mut mjModel;
        pub fn mj_deleteModel(m: *mut mjModel);

        pub fn mj_makeData(m: *const mjModel) -> *mut mjData;
        pub fn mj_deleteData(d: *mut mjData);
        pub fn mj_resetData(m: *const mjModel, d: *mut mjData);
        pub fn mj_resetCtrl(m: *const mjModel, d: *mut mjData);
        pub fn mj_resetDataKeyframe(m: *const mjModel, d: *mut mjData, key: c_int);
        pub fn mj_setConst(m: *mut mjModel, d: *mut mjData);
        pub fn mj_setConstGroups(m: *mut mjModel, d: *mut mjData, groups: c_int);

        pub fn mj_forward(m: *const mjModel, d: *mut mjData);
        pub fn mj_forwardSkip(
            m: *const mjModel,
            d: *mut mjData,
            skipstage: c_int,
            skipsensor: c_int,
        );
        pub fn mj_step(m: *const mjModel, d: *mut mjData);
        pub fn mj_step1(m: *const mjModel, d: *mut mjData);
        pub fn mj_step2(m: *const mjModel, d: *mut mjData);
        pub fn mj_inverse(m: *const mjModel, d: *mut mjData);

        // Phase 2 forward & smooth components
        pub fn mj_fwdKinematics(m: *const mjModel, d: *mut mjData);
        pub fn mj_fwdPosition(m: *const mjModel, d: *mut mjData);
        pub fn mj_fwdVelocity(m: *const mjModel, d: *mut mjData);
        pub fn mj_fwdActuation(m: *const mjModel, d: *mut mjData);
        pub fn mj_fwdAcceleration(m: *const mjModel, d: *mut mjData);
        pub fn mj_energyPos(m: *const mjModel, d: *mut mjData);
        pub fn mj_energyVel(m: *const mjModel, d: *mut mjData);
        pub fn mj_checkPos(m: *const mjModel, d: *mut mjData);
        pub fn mj_checkVel(m: *const mjModel, d: *mut mjData);
        pub fn mj_checkAcc(m: *const mjModel, d: *mut mjData);
        pub fn mj_kinematics(m: *const mjModel, d: *mut mjData);
        pub fn mj_comPos(m: *const mjModel, d: *mut mjData);
        pub fn mj_camlight(m: *const mjModel, d: *mut mjData);
        pub fn mj_flex(m: *const mjModel, d: *mut mjData);
        pub fn mj_tendon(m: *const mjModel, d: *mut mjData);
        pub fn mj_tendonDot(m: *const mjModel, d: *mut mjData, id: c_int, vec: *const f64) -> f64;
        pub fn mj_transmission(m: *const mjModel, d: *mut mjData);
        pub fn mj_crb(m: *const mjModel, d: *mut mjData);
        pub fn mj_makeM(m: *const mjModel, d: *mut mjData);
        pub fn mj_factorM(m: *const mjModel, d: *mut mjData);
        pub fn mj_solveM2(
            m: *const mjModel,
            d: *mut mjData,
            x: *mut f64,
            y: *const f64,
            sqrt_inv_d: *const f64,
            n: c_int,
        );
        pub fn mj_comVel(m: *const mjModel, d: *mut mjData);
        pub fn mj_passive(m: *const mjModel, d: *mut mjData);
        pub fn mj_subtreeVel(m: *const mjModel, d: *mut mjData);
        pub fn mj_rne(m: *const mjModel, d: *mut mjData, flg_acc: c_int, result: *mut f64);
        pub fn mj_rnePostConstraint(m: *const mjModel, d: *mut mjData);
        pub fn mj_tendonBias(m: *const mjModel, d: *mut mjData, qfrc: *mut f64);

        // Phase 2 predicates, Jacobians, coordinate transforms, utilities & sleep
        pub fn mj_isPyramidal(m: *const mjModel) -> c_int;
        pub fn mj_isSparse(m: *const mjModel) -> c_int;
        pub fn mj_isDual(m: *const mjModel) -> c_int;
        pub fn mj_mulJacVec(m: *const mjModel, d: *const mjData, res: *mut f64, vec: *const f64);
        pub fn mj_mulJacTVec(m: *const mjModel, d: *const mjData, res: *mut f64, vec: *const f64);
        pub fn mj_jac(
            m: *const mjModel,
            d: *const mjData,
            jacp: *mut f64,
            jacr: *mut f64,
            point: *const f64,
            body: c_int,
        );
        pub fn mj_jacBody(
            m: *const mjModel,
            d: *const mjData,
            jacp: *mut f64,
            jacr: *mut f64,
            body: c_int,
        );
        pub fn mj_jacBodyCom(
            m: *const mjModel,
            d: *const mjData,
            jacp: *mut f64,
            jacr: *mut f64,
            body: c_int,
        );
        pub fn mj_jacSubtreeCom(m: *const mjModel, d: *mut mjData, jacp: *mut f64, body: c_int);
        pub fn mj_jacGeom(
            m: *const mjModel,
            d: *const mjData,
            jacp: *mut f64,
            jacr: *mut f64,
            geom: c_int,
        );
        pub fn mj_jacSite(
            m: *const mjModel,
            d: *const mjData,
            jacp: *mut f64,
            jacr: *mut f64,
            site: c_int,
        );
        pub fn mj_jacPointAxis(
            m: *const mjModel,
            d: *mut mjData,
            jac_point: *mut f64,
            jac_axis: *mut f64,
            point: *const f64,
            axis: *const f64,
            body: c_int,
        );
        pub fn mj_jacDot(
            m: *const mjModel,
            d: *const mjData,
            jacp: *mut f64,
            jacr: *mut f64,
            point: *const f64,
            body: c_int,
        );
        pub fn mj_jacDotSparse(
            m: *const mjModel,
            d: *const mjData,
            jacp: *mut f64,
            jacr: *mut f64,
            point: *const f64,
            body: c_int,
            nv_chain: c_int,
            chain: *const c_int,
            flg_skipcommon: c_int,
        );
        pub fn mj_jacDifPair(
            m: *const mjModel,
            d: *const mjData,
            chain: *mut c_int,
            b1: c_int,
            b2: c_int,
            pos1: *const f64,
            pos2: *const f64,
            jac1p: *mut f64,
            jac2p: *mut f64,
            jacdifp: *mut f64,
            jac1r: *mut f64,
            jac2r: *mut f64,
            jacdifr: *mut f64,
            issparse: c_int,
            flg_skipcommon: c_int,
        ) -> c_int;
        pub fn mj_jacSum(
            m: *const mjModel,
            d: *mut mjData,
            chain: *mut c_int,
            n: c_int,
            body: *const c_int,
            weight: *const f64,
            point: *const f64,
            jacp: *mut f64,
            jacr: *mut f64,
            flg_rot: c_int,
        ) -> c_int;
        pub fn mj_angmomMat(m: *const mjModel, d: *mut mjData, mat: *mut f64, body: c_int);
        pub fn mj_objectVelocity(
            m: *const mjModel,
            d: *const mjData,
            objtype: c_int,
            objid: c_int,
            res: *mut f64,
            flg_local: c_int,
        );
        pub fn mj_objectAcceleration(
            m: *const mjModel,
            d: *const mjData,
            objtype: c_int,
            objid: c_int,
            res: *mut f64,
            flg_local: c_int,
        );
        pub fn mj_local2Global(
            d: *mut mjData,
            xpos: *mut f64,
            xmat: *mut f64,
            pos: *const f64,
            quat: *const f64,
            body: c_int,
            sameframe: u8,
        );
        pub fn mj_tendonCable(
            m: *const mjModel,
            d: *const mjData,
            i: c_int,
            frc: *mut f64,
            frc_spring: *mut f64,
            frc_damper: *mut f64,
            dtdx: *mut f64,
            dtdv: *mut f64,
        ) -> c_int;
        pub fn mj_actuatorDamping(
            m: *const mjModel,
            obj_type: c_int,
            id: c_int,
            poly: *mut f64,
        ) -> f64;
        pub fn mj_actuatorArmature(m: *const mjModel, obj_type: c_int, id: c_int) -> f64;
        pub fn mj_flexSimple(m: *const mjModel, f: c_int) -> c_int;
        pub fn mj_flexGather(
            m: *const mjModel,
            d: *mut mjData,
            f: c_int,
            res: *mut f64,
            vec: *const f64,
        );
        pub fn mj_flexScatter(
            m: *const mjModel,
            d: *mut mjData,
            f: c_int,
            res: *mut f64,
            vec: *const f64,
            scale: f64,
        );
        pub fn mju_flexGatherState(
            m: *const mjModel,
            d: *const mjData,
            f: c_int,
            xpos: *mut f64,
            vel: *mut f64,
        );
        pub fn mj_flexNodePos(
            m: *const mjModel,
            d: *const mjData,
            f: c_int,
            n: c_int,
            pos: *mut f64,
        );
        pub fn mj_flexInterpVert(
            m: *const mjModel,
            f: c_int,
            nodevec: *const f64,
            vertvec: *mut f64,
        );
        pub fn mj_flexInterpWeights(
            m: *const mjModel,
            f: c_int,
            coord: *const f64,
            node: *mut c_int,
            weight: *mut f64,
        ) -> c_int;
        pub fn mj_flexVertWeights(
            m: *const mjModel,
            f: c_int,
            v: c_int,
            node: *mut c_int,
            weight: *mut f64,
        ) -> c_int;
        pub fn mj_updateSleep(m: *const mjModel, d: *mut mjData);
        pub fn mj_sleepCycle(tree_asleep: *const c_int, ntree: c_int, i: c_int) -> c_int;
        pub fn mj_wakeIsland(
            tree_asleep: *mut c_int,
            ntree: c_int,
            i: c_int,
            wakeval: c_int,
            reason: *const c_char,
            time: f64,
        ) -> c_int;
        pub fn mj_sleepState(
            m: *const mjModel,
            d: *const mjData,
            obj_type: c_int,
            i: c_int,
        ) -> c_int;

        // Phase 3 collision, narrowphase, CCD & raycasting
        pub fn mj_collision(m: *const mjModel, d: *mut mjData);
        pub fn mj_maxContact(m: *const mjModel, g1: c_int, g2: c_int, has_margin: c_int) -> c_int;
        pub fn mj_collideOBB(
            aabb1: *const f64,
            aabb2: *const f64,
            xpos1: *const f64,
            xmat1: *const f64,
            xpos2: *const f64,
            xmat2: *const f64,
            margin: f64,
            product: *mut f64,
            offset: *mut f64,
            initialize: *mut u8,
        ) -> c_int;
        pub fn mj_addContact(m: *const mjModel, d: *mut mjData, con: *const mjContact) -> c_int;

        pub fn mjc_PlaneSphere(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_PlaneCapsule(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_PlaneCylinder(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_PlaneBox(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_SphereSphere(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_SphereCapsule(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_SphereCylinder(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_CapsuleCapsule(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_SphereBox(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_CapsuleBox(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_BoxBox(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_Convex(
            m: *const mjModel,
            d: *mut mjData,
            con: *mut mjPreContact,
            g1: c_int,
            g2: c_int,
            margin: f64,
        ) -> c_int;
        pub fn mjc_hfieldSubgridGeom(
            m: *const mjModel,
            d: *const mjData,
            g1: c_int,
            g2: c_int,
            margin: f64,
            rmin: *mut c_int,
            rmax: *mut c_int,
            cmin: *mut c_int,
            cmax: *mut c_int,
            zmin: *mut f64,
        ) -> c_int;
        pub fn mjc_hfieldSubgridElem(
            m: *const mjModel,
            d: *const mjData,
            g: c_int,
            f: c_int,
            e: c_int,
            margin: f64,
            rmin: *mut c_int,
            rmax: *mut c_int,
            cmin: *mut c_int,
            cmax: *mut c_int,
            zmin: *mut f64,
        ) -> c_int;

        pub fn mjc_PtTri(
            p: *const f64,
            a: *const f64,
            b: *const f64,
            c: *const f64,
            cp: *mut f64,
            w: *mut f64,
        ) -> f64;
        pub fn mjc_SegSeg(
            p1: *const f64,
            p2: *const f64,
            q1: *const f64,
            q2: *const f64,
            cp1: *mut f64,
            cp2: *mut f64,
            st: *mut f64,
        ) -> f64;
        pub fn mjc_GeomSupported(geom_type: c_int) -> c_int;
        pub fn mjc_GeomDist(
            m: *const mjModel,
            gi: c_int,
            gpos: *const f64,
            gmat: *const f64,
            x: *const f64,
            n: *mut f64,
            distmax: f64,
        ) -> f64;
        pub fn mjc_GeomVerts(
            m: *const mjModel,
            gi: c_int,
            gpos: *const f64,
            gmat: *const f64,
            out: *mut f64,
        ) -> c_int;
        pub fn mjc_GeomEdges(
            m: *const mjModel,
            gi: c_int,
            gpos: *const f64,
            gmat: *const f64,
            out: *mut f64,
        ) -> c_int;
        pub fn mjc_ipcOwnsFlexFlex(m: *const mjModel, f1: c_int, f2: c_int) -> c_int;
        pub fn mjc_ipcOwnsFlexGeom(m: *const mjModel, f: c_int, g: c_int) -> c_int;
        pub fn mjc_advanceGeomPair(
            m: *const mjModel,
            d: *const mjData,
            g1: c_int,
            g2: c_int,
            margin: f64,
            con: *mut mjPreContact,
            buffer: *mut c_void,
        ) -> c_int;

        pub fn mj_multiRay(
            m: *const mjModel,
            d: *mut mjData,
            pnt: *const f64,
            vec: *const f64,
            geomgroup: *const u8,
            flg_static: u8,
            bodyexclude: c_int,
            geomid: *mut c_int,
            dist: *mut f64,
            normal: *mut f64,
            nray: c_int,
            cutoff: f64,
        );
        pub fn mj_ray(
            m: *const mjModel,
            d: *const mjData,
            pnt: *const f64,
            vec: *const f64,
            geomgroup: *const u8,
            flg_static: u8,
            bodyexclude: c_int,
            geomid: *mut c_int,
            normal: *mut f64,
        ) -> f64;
        pub fn mj_rayHfield(
            m: *const mjModel,
            d: *const mjData,
            geomid: c_int,
            pnt: *const f64,
            vec: *const f64,
            normal: *mut f64,
        ) -> f64;
        pub fn mju_rayTriangle(
            v: *const [f64; 3],
            lpnt: *const f64,
            lvec: *const f64,
            b0: *const f64,
            b1: *const f64,
            normal: *mut f64,
        ) -> f64;
        pub fn mj_rayMesh(
            m: *const mjModel,
            d: *const mjData,
            geomid: c_int,
            pnt: *const f64,
            vec: *const f64,
            normal: *mut f64,
        ) -> f64;
        pub fn mju_rayGeom(
            pos: *const f64,
            mat: *const f64,
            size: *const f64,
            pnt: *const f64,
            vec: *const f64,
            geomtype: c_int,
            normal: *mut f64,
        ) -> f64;
        pub fn mj_rayFlex(
            m: *const mjModel,
            d: *const mjData,
            flex_layer: c_int,
            flg_vert: u8,
            flg_edge: u8,
            flg_face: u8,
            flg_skin: u8,
            flexid: c_int,
            pnt: *const f64,
            vec: *const f64,
            vertid: *mut c_int,
            normal: *mut f64,
        ) -> f64;
        pub fn mju_raySkin(
            nface: c_int,
            nvert: c_int,
            face: *const c_int,
            vert: *const f32,
            pnt: *const f64,
            vec: *const f64,
            vertid: *mut c_int,
        ) -> f64;

        // Phase 4 constraints, islands, integrators, inverse, lengthrange, metric, derivs & sensors
        pub fn mj_stepSkip(m: *const mjModel, d: *mut mjData, skipstage: c_int, skipsensor: c_int);
        pub fn mj_Euler(m: *const mjModel, d: *mut mjData);
        pub fn mj_RungeKutta(m: *const mjModel, d: *mut mjData, n: c_int);
        pub fn mj_implicit(m: *const mjModel, d: *mut mjData);
        pub fn mj_fwdConstraint(m: *const mjModel, d: *mut mjData);

        pub fn mj_makeConstraint(m: *const mjModel, d: *mut mjData);
        pub fn mj_projectConstraint(m: *const mjModel, d: *mut mjData);
        pub fn mj_referenceConstraint(m: *const mjModel, d: *mut mjData);
        pub fn mj_constraintUpdate(
            m: *const mjModel,
            d: *mut mjData,
            jar: *const f64,
            cost: *mut f64,
        );
        pub fn mj_Jdotv(m: *const mjModel, d: *mut mjData, result: *mut f64);
        pub fn mj_contactJacobian(
            m: *const mjModel,
            d: *mut mjData,
            con: *const mjContact,
            dim: c_int,
            jacdifp: *mut f64,
            jacdifr: *mut f64,
            jac1p: *mut f64,
            jac2p: *mut f64,
            jac1r: *mut f64,
            jac2r: *mut f64,
            chain: *mut c_int,
        ) -> c_int;

        pub fn mj_island(m: *const mjModel, d: *mut mjData);
        pub fn mj_dsuMerge(parent: *mut c_int, tree1: c_int, tree2: c_int);
        pub fn mj_dsuRoot(parent: *mut c_int, tree: c_int) -> c_int;
        pub fn mj_dsuAssign(
            island: *mut c_int,
            parent: *mut c_int,
            tree_dofnum: *const c_int,
            ntree: c_int,
            nidof: *mut c_int,
        ) -> c_int;
        pub fn mj_floodFill(
            island: *mut c_int,
            nr: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
            stack: *mut c_int,
        ) -> c_int;

        pub fn mj_inverseSkip(
            m: *const mjModel,
            d: *mut mjData,
            skipstage: c_int,
            skipsensor: c_int,
        );
        pub fn mj_invPosition(m: *const mjModel, d: *mut mjData);
        pub fn mj_invVelocity(m: *const mjModel, d: *mut mjData);
        pub fn mj_invConstraint(m: *const mjModel, d: *mut mjData);
        pub fn mj_compareFwdInv(m: *const mjModel, d: *mut mjData);

        pub fn mj_setLengthRange(
            m: *mut mjModel,
            d: *mut mjData,
            index: c_int,
            opt: *const super::CLROpt,
            error: *mut c_char,
            error_sz: c_int,
        ) -> c_int;

        pub fn mj_sensorPos(m: *const mjModel, d: *mut mjData);
        pub fn mj_sensorVel(m: *const mjModel, d: *mut mjData);
        pub fn mj_sensorAcc(m: *const mjModel, d: *mut mjData);

        pub fn mj_ipcCountDistinct(
            d: *mut mjData,
            cand: *const super::CFlexPair,
            ncand: c_int,
            old: *const super::CFlexPair,
            nold: c_int,
        ) -> c_int;

        pub fn mjd_subQuat(qa: *const f64, qb: *const f64, da: *mut f64, db: *mut f64);
        pub fn mjd_quatIntegrate(
            vel: *const f64,
            scale: f64,
            dquat: *mut f64,
            dvel: *mut f64,
            dscale: *mut f64,
        );
        pub fn mjd_smooth_vel(m: *const mjModel, d: *mut mjData, flg_bias: c_int);
        pub fn mjd_actuator_vel(m: *const mjModel, d: *mut mjData);
        pub fn mjd_passive_vel(m: *const mjModel, d: *mut mjData);
        pub fn mjd_rne_vel_dense(m: *const mjModel, d: *mut mjData);
        pub fn mjd_freeBias_vel(m: *const mjModel, d: *const mjData, jnt: c_int, b: *mut f64);
        pub fn mjd_freeMhat(
            m: *const mjModel,
            d: *const mjData,
            jnt: c_int,
            h: f64,
            a: *mut f64,
            flg_discrete: c_int,
        ) -> c_int;
        pub fn mjd_freeGyroJoints(m: *const mjModel, d: *mut mjData, jnts: *mut c_int) -> c_int;
        pub fn mjd_flexInterp_cacheKrot(m: *const mjModel, d: *mut mjData, k_rot_out: *mut f64);
        pub fn mjd_flexInterp_mul(
            m: *const mjModel,
            d: *mut mjData,
            res: *mut f64,
            vec: *const f64,
            s1: f64,
            s2: f64,
            k_rot_cache: *const f64,
        );
        pub fn mjd_flexBend_mul(
            m: *const mjModel,
            d: *mut mjData,
            res: *mut f64,
            vec: *const f64,
            s1: f64,
            s2: f64,
        );
        pub fn mjd_flexStretch_mul(
            m: *const mjModel,
            d: *mut mjData,
            res: *mut f64,
            vec: *const f64,
            s1: f64,
            s2: f64,
        );

        // Phase 5 finite-difference derivatives
        pub fn mjd_passive_velFD(m: *const mjModel, d: *mut mjData, eps: f64);
        pub fn mjd_smooth_velFD(m: *const mjModel, d: *mut mjData, eps: f64);
        pub fn mjd_transitionFD(
            m: *const mjModel,
            d: *mut mjData,
            eps: f64,
            flg_centered: u8,
            a: *mut f64,
            b: *mut f64,
            c: *mut f64,
            d_mat: *mut f64,
        );
        pub fn mjd_inverseFD(
            m: *const mjModel,
            d: *mut mjData,
            eps: f64,
            flg_actuation: u8,
            df_dq: *mut f64,
            df_dv: *mut f64,
            df_da: *mut f64,
            ds_dq: *mut f64,
            ds_dv: *mut f64,
            ds_da: *mut f64,
            dm_dq: *mut f64,
        );

        pub fn mj_effShift(m: *const mjModel, d: *mut mjData);
        pub fn mj_effMulAdd(
            m: *const mjModel,
            d: *mut mjData,
            res: *mut f64,
            vec: *const f64,
            flg_contact: c_int,
        );
        pub fn mj_effSolve(m: *const mjModel, d: *mut mjData, x: *mut f64, b: *const f64);
        pub fn mj_effPrec(m: *const mjModel, d: *mut mjData, x: *mut f64, b: *const f64);
        pub fn mj_effLowerCap(
            m: *const mjModel,
            d: *mut mjData,
            island: c_int,
            flg_add_m: c_int,
            nr1_out: *mut c_int,
            n_r_out: *mut c_int,
            flg_con_k_out: *mut c_int,
        ) -> c_int;
        pub fn mj_effLower(
            m: *const mjModel,
            d: *mut mjData,
            island: c_int,
            flg_add_m: c_int,
            nr1: c_int,
            n_r: c_int,
            flg_con_k: c_int,
            s_rownnz: *mut c_int,
            s_rowadr: *mut c_int,
            s_colind: *mut c_int,
            s_val: *mut f64,
        ) -> c_int;

        pub fn mj_stateSize(m: *const mjModel, sig: c_int) -> c_int;
        pub fn mj_getState(m: *const mjModel, d: *const mjData, state: *mut f64, sig: c_int);
        pub fn mj_setState(m: *const mjModel, d: *mut mjData, state: *const f64, sig: c_int);

        pub fn mj_getTotalmass(m: *const mjModel) -> f64;
        pub fn mj_name2id(m: *const mjModel, obj_type: c_int, name: *const c_char) -> c_int;
        pub fn mj_id2name(m: *const mjModel, obj_type: c_int, id: c_int) -> *const c_char;
        pub fn mj_actuatorDisabled(m: *const mjModel, i: c_int) -> c_int;

        pub fn mj_fullM(m: *const mjModel, d: *const mjData, dst: *mut f64);
        pub fn mj_mulM(m: *const mjModel, d: *const mjData, res: *mut f64, vec: *const f64);
        pub fn mj_mulM2(m: *const mjModel, d: *const mjData, res: *mut f64, vec: *const f64);
        pub fn mj_addM(
            m: *const mjModel,
            d: *mut mjData,
            dst: *mut f64,
            rownnz: *mut c_int,
            rowadr: *const c_int,
            colind: *mut c_int,
        );
        pub fn mj_solveM(m: *const mjModel, d: *mut mjData, x: *mut f64, y: *const f64, n: c_int);
        pub fn mj_applyFT(
            m: *const mjModel,
            d: *mut mjData,
            force: *const f64,
            torque: *const f64,
            point: *const f64,
            body: c_int,
            qfrc_target: *mut f64,
        );
        pub fn mj_integratePos(m: *const mjModel, qpos: *mut f64, qvel: *const f64, dt: f64);
        pub fn mj_differentiatePos(
            m: *const mjModel,
            qvel: *mut f64,
            dt: f64,
            qpos1: *const f64,
            qpos2: *const f64,
        );
        pub fn mj_normalizeQuat(m: *const mjModel, qpos: *mut f64);

        // Math & misc
        pub fn mju_round(x: f64) -> c_int;
        pub fn mju_sum(vec: *const f64, n: c_int) -> f64;
        pub fn mju_L1(vec: *const f64, n: c_int) -> f64;
        pub fn mju_dot(vec1: *const f64, vec2: *const f64, n: c_int) -> f64;
        pub fn mju_mulMatVec(res: *mut f64, mat: *const f64, vec: *const f64, nr: c_int, nc: c_int);
        pub fn mju_mulMatTVec(
            res: *mut f64,
            mat: *const f64,
            vec: *const f64,
            nr: c_int,
            nc: c_int,
        );
        pub fn mju_mulMatMat(
            res: *mut f64,
            mat1: *const f64,
            mat2: *const f64,
            r1: c_int,
            c1: c_int,
            c2: c_int,
        );
        pub fn mju_sqrMatTD(res: *mut f64, mat: *const f64, diag: *const f64, nr: c_int, nc: c_int);

        // Spatial
        pub fn mju_rotVecQuat(res: *mut f64, vec: *const f64, quat: *const f64);
        pub fn mju_mulQuat(res: *mut f64, q1: *const f64, q2: *const f64);
        pub fn mju_mulQuatAxis(res: *mut f64, quat: *const f64, axis: *const f64);
        pub fn mju_quat2Vel(res: *mut f64, quat: *const f64, dt: f64);
        pub fn mju_subQuat(res: *mut f64, qa: *const f64, qb: *const f64);
        pub fn mju_quat2Mat(res: *mut f64, quat: *const f64);
        pub fn mju_mat2Quat(quat: *mut f64, mat: *const f64);
        pub fn mju_derivQuat(res: *mut f64, quat: *const f64, vel: *const f64);
        pub fn mju_derivExpmap(res: *mut f64, expmap: *const f64, vel: *const f64);
        pub fn mju_quatIntegrate(quat: *mut f64, vel: *const f64, scale: f64);
        pub fn mju_quatZ2Vec(quat: *mut f64, vec: *const f64);
        pub fn mju_eig3(
            eigval: *mut f64,
            eigvec: *mut f64,
            quat: *mut f64,
            mat: *const f64,
        ) -> c_int;
        pub fn mju_mat2Rot(quat: *mut f64, mat: *const f64) -> c_int;
        pub fn mju_euler2Quat(quat: *mut f64, euler: *const f64, seq: *const c_char);
        pub fn mju_mulPose(
            posres: *mut f64,
            quatres: *mut f64,
            pos1: *const f64,
            quat1: *const f64,
            pos2: *const f64,
            quat2: *const f64,
        );
        pub fn mju_negPose(posres: *mut f64, quatres: *mut f64, pos: *const f64, quat: *const f64);
        pub fn mju_trnVecPose(res: *mut f64, pos: *const f64, quat: *const f64, vec: *const f64);
        pub fn mju_crossMotion(res: *mut f64, vel: *const f64, v: *const f64);
        pub fn mju_crossForce(res: *mut f64, vel: *const f64, f: *const f64);
        pub fn mju_mulInertVec(res: *mut f64, inert: *const f64, vec: *const f64);
        pub fn mju_transformSpatial(
            res: *mut f64,
            vec: *const f64,
            flg_force: c_int,
            newpos: *const f64,
            oldpos: *const f64,
            rotnew2old: *const f64,
        );
        pub fn mju_makeFrame(frame: *mut f64);

        // Sparse
        pub fn mju_dense2sparse(
            res: *mut f64,
            mat: *const f64,
            nr: c_int,
            nc: c_int,
            rownnz: *mut c_int,
            rowadr: *mut c_int,
            colind: *mut c_int,
            nnz: c_int,
        ) -> c_int;
        pub fn mju_sparse2dense(
            res: *mut f64,
            mat: *const f64,
            nr: c_int,
            nc: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
        );
        pub fn mju_sym2dense(
            res: *mut f64,
            mat: *const f64,
            n: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
        );
        pub fn mju_mulMatVecSparse(
            res: *mut f64,
            mat: *const f64,
            vec: *const f64,
            nr: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
            rowsuper: *const c_int,
        );
        pub fn mju_mulMatTVecSparse(
            res: *mut f64,
            mat: *const f64,
            vec: *const f64,
            nr: c_int,
            nc: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
        );
        pub fn mju_mulSymVecSparse(
            res: *mut f64,
            mat: *const f64,
            vec: *const f64,
            n: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
        );
        pub fn mju_superSparse(
            nr: c_int,
            rowsuper: *mut c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
        );
        pub fn mju_transposeSparse(
            res: *mut f64,
            mat: *const f64,
            nr: c_int,
            nc: c_int,
            res_rownnz: *mut c_int,
            res_rowadr: *mut c_int,
            res_colind: *mut c_int,
            res_rowsuper: *mut c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
            rowsuper: *const c_int,
        );

        // Solvers
        pub fn mju_cholFactor(mat: *mut f64, n: c_int, mindiag: f64) -> c_int;
        pub fn mju_cholSolve(res: *mut f64, mat: *const f64, vec: *const f64, n: c_int);
        pub fn mju_cholUpdate(mat: *mut f64, x: *mut f64, n: c_int, flg_plus: c_int) -> c_int;
        pub fn mju_cholFactorBand(
            mat: *mut f64,
            ntotal: c_int,
            nband: c_int,
            ndense: c_int,
            diagadd: f64,
            diagmul: f64,
        ) -> f64;
        pub fn mju_cholSolveBand(
            res: *mut f64,
            mat: *const f64,
            vec: *const f64,
            ntotal: c_int,
            nband: c_int,
            ndense: c_int,
        );
        pub fn mju_band2Dense(
            res: *mut f64,
            mat: *const f64,
            ntotal: c_int,
            nband: c_int,
            ndense: c_int,
            flg_sym: u8,
        );
        pub fn mju_dense2Band(
            res: *mut f64,
            mat: *const f64,
            ntotal: c_int,
            nband: c_int,
            ndense: c_int,
        );
        pub fn mju_bandMulMatVec(
            res: *mut f64,
            mat: *const f64,
            vec: *const f64,
            ntotal: c_int,
            nband: c_int,
            ndense: c_int,
            nvec: c_int,
            flg_sym: u8,
        );
        pub fn mju_factorLU(a: *mut f64, n: c_int, pivot: *mut c_int) -> c_int;
        pub fn mju_solveLU(
            x: *mut f64,
            lu: *const f64,
            b: *const f64,
            pivot: *const c_int,
            n: c_int,
        );
        pub fn mju_factorLU6(a: *mut f64, pivot: *mut c_int) -> c_int;
        pub fn mju_solveLU6(x: *mut f64, lu: *const f64, b: *const f64, pivot: *const c_int);
        pub fn mju_cholFactorSparse(
            mat: *mut f64,
            n: c_int,
            mindiag: f64,
            rownnz: *mut c_int,
            rowadr: *const c_int,
            colind: *mut c_int,
            d: *mut mjData,
        ) -> c_int;
        pub fn mju_cholSolveSparse(
            res: *mut f64,
            mat: *const f64,
            vec: *const f64,
            n: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
        );
        pub fn mju_cholUpdateSparse(
            mat: *mut f64,
            x: *const f64,
            n: c_int,
            flg_plus: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
            x_nnz: c_int,
            x_ind: *const c_int,
            scratch: *mut f64,
        ) -> c_int;
        pub fn mj_factorI(
            mat: *mut f64,
            diaginv: *mut f64,
            nv: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
            index: *const c_int,
        ) -> c_int;
        pub fn mj_solveLD(
            x: *mut f64,
            q_ld: *const f64,
            q_ldiag_inv: *const f64,
            nv: c_int,
            n: c_int,
            rownnz: *const c_int,
            rowadr: *const c_int,
            colind: *const c_int,
            index: *const c_int,
        );
        pub fn mju_QCQP2(
            res: *mut f64,
            ain: *const f64,
            bin: *const f64,
            d: *const f64,
            r: f64,
        ) -> c_int;
        pub fn mju_QCQP3(
            res: *mut f64,
            ain: *const f64,
            bin: *const f64,
            d: *const f64,
            r: f64,
        ) -> c_int;
        pub fn mju_QCQP(
            res: *mut f64,
            ain: *const f64,
            bin: *const f64,
            d: *const f64,
            r: f64,
            n: c_int,
        ) -> c_int;
    }
}

/// Return `true` if `build/lib/libmujoco` was found and linked at build time.
pub const fn c_oracle_is_linked() -> bool {
    cfg!(has_c_oracle)
}

/// Query `mj_version()` from the linked C library (`4001001` for `4.1.1`).
///
/// # Errors
/// Returns [`OracleError::LibraryNotBuilt`] if `build/lib/libmujoco` is not linked.
pub fn oracle_version() -> Result<i32, OracleError> {
    #[cfg(has_c_oracle)]
    {
        // SAFETY: `mj_version` takes no arguments and returns a pure integer constant.
        Ok(unsafe { ffi::mj_version() })
    }
    #[cfg(not(has_c_oracle))]
    {
        Err(OracleError::LibraryNotBuilt)
    }
}

/// Query `mj_versionString()` from the linked C library (`"4.1.1"`).
///
/// # Errors
/// Returns [`OracleError::LibraryNotBuilt`] if `build/lib/libmujoco` is not linked.
pub fn oracle_version_string() -> Result<String, OracleError> {
    #[cfg(has_c_oracle)]
    {
        // SAFETY: `mj_versionString` returns a static NUL-terminated ASCII string in `libmujoco`.
        let ptr = unsafe { ffi::mj_versionString() };
        if ptr.is_null() {
            return Ok(String::new());
        }
        let cstr = unsafe { CStr::from_ptr(ptr) };
        Ok(cstr.to_string_lossy().into_owned())
    }
    #[cfg(not(has_c_oracle))]
    {
        Err(OracleError::LibraryNotBuilt)
    }
}

/// RAII wrapper around a compiled C `mjModel*`.
pub struct OracleModel {
    #[cfg(has_c_oracle)]
    pub(crate) ptr: *mut ffi::mjModel,
    #[cfg(not(has_c_oracle))]
    _unbuilt: (),
}

impl fmt::Debug for OracleModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OracleModel").finish_non_exhaustive()
    }
}

impl OracleModel {
    /// Parse and compile an MJCF or URDF XML string via `mj_parseXMLString` + `mj_compile`.
    ///
    /// # Errors
    /// Returns [`OracleError`] if the C library is unbuilt, `xml` contains NUL, or compilation fails.
    pub fn from_xml(xml: &str) -> Result<Self, OracleError> {
        #[cfg(has_c_oracle)]
        {
            let c_xml = CString::new(xml).map_err(|_| OracleError::InteriorNul)?;
            let mut err_buf = vec![0_u8; 2048];
            // SAFETY: `c_xml` is NUL-terminated and `err_buf` has capacity 2048.
            let spec = unsafe {
                ffi::mj_parseXMLString(
                    c_xml.as_ptr(),
                    core::ptr::null(),
                    err_buf.as_mut_ptr().cast::<c_char>(),
                    c_int::try_from(err_buf.len()).unwrap_or(2048),
                )
            };
            if spec.is_null() {
                return Err(OracleError::CompileFailed(read_c_err_buf(&err_buf)));
            }
            // SAFETY: `spec` is non-null and owned exclusively here; `mj_deleteSpec` frees it below.
            let model = unsafe { ffi::mj_compile(spec, core::ptr::null()) };
            if model.is_null() {
                let msg = unsafe {
                    let err_ptr = ffi::mjs_getError(spec);
                    if err_ptr.is_null() {
                        "mj_compile returned NULL".to_owned()
                    } else {
                        CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                    }
                };
                unsafe { ffi::mj_deleteSpec(spec) };
                return Err(OracleError::CompileFailed(msg));
            }
            unsafe { ffi::mj_deleteSpec(spec) };
            Ok(Self { ptr: model })
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = xml;
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Load and compile an MJCF or URDF XML file from disk (`mj_loadXML`), resolving relative assets.
    ///
    /// # Errors
    /// Returns [`OracleError`] if the C library is unbuilt, `path` is invalid UTF-8/NUL, or load fails.
    pub fn from_xml_path(path: &Path) -> Result<Self, OracleError> {
        #[cfg(has_c_oracle)]
        {
            let path_str = path.to_str().ok_or(OracleError::InteriorNul)?;
            let c_path = CString::new(path_str).map_err(|_| OracleError::InteriorNul)?;
            let mut err_buf = vec![0_u8; 2048];
            // SAFETY: `c_path` is NUL-terminated and `err_buf` has capacity 2048.
            let model = unsafe {
                ffi::mj_loadXML(
                    c_path.as_ptr(),
                    core::ptr::null(),
                    err_buf.as_mut_ptr().cast::<c_char>(),
                    c_int::try_from(err_buf.len()).unwrap_or(2048),
                )
            };
            if model.is_null() {
                return Err(OracleError::CompileFailed(read_c_err_buf(&err_buf)));
            }
            Ok(Self { ptr: model })
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = path;
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Parse and compile any model file supported by C MuJoCo (`mj_parse` + `mj_compile`),
    /// including `.xml`, `.urdf`, and `.mjz` archives.
    ///
    /// # Errors
    /// Returns [`OracleError`] if the C library is unbuilt, `path` is invalid UTF-8/NUL, or load fails.
    pub fn from_parse_path(path: &Path) -> Result<Self, OracleError> {
        #[cfg(has_c_oracle)]
        {
            let path_str = path.to_str().ok_or(OracleError::InteriorNul)?;
            let c_path = CString::new(path_str).map_err(|_| OracleError::InteriorNul)?;
            let c_empty = CString::new("").map_err(|_| OracleError::InteriorNul)?;
            let mut err_buf = vec![0_u8; 2048];
            // SAFETY: `c_path` and `c_empty` are NUL-terminated and `err_buf` has capacity 2048.
            let spec = unsafe {
                ffi::mj_parse(
                    c_path.as_ptr(),
                    c_empty.as_ptr(),
                    core::ptr::null(),
                    err_buf.as_mut_ptr().cast::<c_char>(),
                    c_int::try_from(err_buf.len()).unwrap_or(2048),
                )
            };
            if spec.is_null() {
                return Err(OracleError::CompileFailed(read_c_err_buf(&err_buf)));
            }
            // SAFETY: `spec` is non-null and owned exclusively here; `mj_deleteSpec` frees it below.
            let model = unsafe { ffi::mj_compile(spec, core::ptr::null()) };
            if model.is_null() {
                let msg = unsafe {
                    let err_ptr = ffi::mjs_getError(spec);
                    if err_ptr.is_null() {
                        "mj_compile returned NULL".to_owned()
                    } else {
                        CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                    }
                };
                unsafe { ffi::mj_deleteSpec(spec) };
                return Err(OracleError::CompileFailed(msg));
            }
            unsafe { ffi::mj_deleteSpec(spec) };
            Ok(Self { ptr: model })
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = path;
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Read the leading `100` `mjtSize` fields of C `mjModel` (`MJMODEL_SIZES`).
    #[must_use]
    pub fn sizes(&self) -> [i64; 100] {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `mjModel` begins with `MJMODEL_SIZES` (`100` contiguous `mjtSize` = `i64` fields).
            unsafe { *self.ptr.cast::<[i64; 100]>() }
        }
        #[cfg(not(has_c_oracle))]
        {
            [0; 100]
        }
    }

    /// Return C `mjModel::nbuffer` (`sizes()[99]`).
    #[must_use]
    pub fn nbuffer(&self) -> i64 {
        self.sizes()[99]
    }

    /// Serialize the compiled C `mjModel` into an in-memory `.mjb` byte vector.
    ///
    /// # Errors
    /// Returns [`OracleError::MjbFailed`] if `mj_sizeModel` returns a non-positive size.
    pub fn to_mjb_bytes(&self) -> Result<Vec<u8>, OracleError> {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is a valid compiled `mjModel`.
            let sz = unsafe { ffi::mj_sizeModel(self.ptr) };
            let Ok(len) = usize::try_from(sz) else {
                return Err(OracleError::MjbFailed(format!("invalid mj_sizeModel {sz}")));
            };
            if len == 0 {
                return Err(OracleError::MjbFailed("mj_sizeModel returned 0".to_owned()));
            }
            let mut buf = vec![0_u8; len];
            // SAFETY: `buf` has exact byte capacity `sz`.
            unsafe {
                ffi::mj_saveModel(
                    self.ptr,
                    core::ptr::null(),
                    buf.as_mut_ptr().cast::<c_void>(),
                    sz,
                );
            }
            Ok(buf)
        }
        #[cfg(not(has_c_oracle))]
        {
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Load a compiled C `mjModel` from an in-memory `.mjb` byte slice (`mj_loadModelBuffer`).
    ///
    /// # Errors
    /// Returns [`OracleError::MjbFailed`] if `mj_loadModelBuffer` rejects the buffer.
    pub fn from_mjb_bytes(bytes: &[u8]) -> Result<Self, OracleError> {
        #[cfg(has_c_oracle)]
        {
            let sz = i64::try_from(bytes.len())
                .map_err(|_| OracleError::MjbFailed("MJB buffer exceeds i64::MAX".to_owned()))?;
            // SAFETY: `bytes` is valid for `sz` bytes during the call.
            let ptr = unsafe { ffi::mj_loadModelBuffer(bytes.as_ptr().cast::<c_void>(), sz) };
            if ptr.is_null() {
                return Err(OracleError::MjbFailed(
                    "mj_loadModelBuffer returned NULL".to_owned(),
                ));
            }
            Ok(Self { ptr })
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = bytes;
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Allocate a fresh C `mjData` bound to this model.
    ///
    /// # Errors
    /// Returns [`OracleError::AllocationFailed`] if `mj_makeData` returns null.
    pub fn make_data(&self) -> Result<OracleData<'_>, OracleError> {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is a valid `mjModel`.
            let data_ptr = unsafe { ffi::mj_makeData(self.ptr) };
            if data_ptr.is_null() {
                return Err(OracleError::AllocationFailed);
            }
            Ok(OracleData {
                model: self,
                ptr: data_ptr,
            })
        }
        #[cfg(not(has_c_oracle))]
        {
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Return the number of `f64` elements in a state vector for `spec` (`mj_stateSize`).
    pub fn state_size(&self, spec: StateSpec) -> usize {
        #[cfg(has_c_oracle)]
        {
            #[allow(clippy::cast_possible_wrap)]
            let sig = spec.bits() as c_int;
            // SAFETY: `self.ptr` is valid.
            let n = unsafe { ffi::mj_stateSize(self.ptr, sig) };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = spec;
            0
        }
    }

    /// Return the sum of all moving/non-world body masses (`mj_getTotalmass`).
    pub fn total_mass(&self) -> f64 {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is valid.
            unsafe { ffi::mj_getTotalmass(self.ptr) }
        }
        #[cfg(not(has_c_oracle))]
        {
            0.0
        }
    }

    /// Look up an object ID by `(obj_type, name)` via `mj_name2id` (`-1` if not found).
    ///
    /// # Errors
    /// Returns [`OracleError::InteriorNul`] if `name` contains an interior NUL byte.
    pub fn name_to_id(&self, obj_type: i32, name: &str) -> Result<i32, OracleError> {
        #[cfg(has_c_oracle)]
        {
            let cname = CString::new(name).map_err(|_| OracleError::InteriorNul)?;
            // SAFETY: `self.ptr` and `cname` are valid.
            Ok(unsafe { ffi::mj_name2id(self.ptr, obj_type, cname.as_ptr()) })
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (obj_type, name);
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Look up an object name by `(obj_type, id)` via `mj_id2name`.
    #[must_use]
    pub fn id_to_name(&self, obj_type: i32, id: i32) -> Option<String> {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is valid; returns NULL or a NUL-terminated string in `m->names`.
            let ptr = unsafe { ffi::mj_id2name(self.ptr, obj_type, id) };
            if ptr.is_null() {
                None
            } else {
                let s = unsafe { CStr::from_ptr(ptr) };
                Some(s.to_string_lossy().into_owned())
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (obj_type, id);
            None
        }
    }

    /// Query `mj_actuatorDisabled(m, i)`.
    #[must_use]
    pub fn actuator_disabled(&self, actuator_id: i32) -> bool {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: caller ensures `0 <= actuator_id < nactuator`.
            unsafe { ffi::mj_actuatorDisabled(self.ptr, actuator_id) != 0 }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = actuator_id;
            false
        }
    }

    /// Integrate `qpos` forward by `dt` along `qvel` via C `mj_integratePos`.
    pub fn integrate_pos(&self, qpos: &mut [f64], qvel: &[f64], dt: f64) {
        #[cfg(has_c_oracle)]
        // SAFETY: caller passes `nq`-sized `qpos` and `nv`-sized `qvel`.
        unsafe {
            ffi::mj_integratePos(self.ptr, qpos.as_mut_ptr(), qvel.as_ptr(), dt);
        }
        #[cfg(not(has_c_oracle))]
        let _ = (qpos, qvel, dt);
    }

    /// Finite-difference `qvel = (qpos2 - qpos1) / dt` via C `mj_differentiatePos`.
    pub fn differentiate_pos(&self, qvel: &mut [f64], dt: f64, qpos1: &[f64], qpos2: &[f64]) {
        #[cfg(has_c_oracle)]
        // SAFETY: caller passes `nv`-sized `qvel` and `nq`-sized `qpos1`, `qpos2`.
        unsafe {
            ffi::mj_differentiatePos(
                self.ptr,
                qvel.as_mut_ptr(),
                dt,
                qpos1.as_ptr(),
                qpos2.as_ptr(),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (qvel, dt, qpos1, qpos2);
    }

    /// Normalize all ball/free quaternions in `qpos` via C `mj_normalizeQuat`.
    pub fn normalize_quat(&self, qpos: &mut [f64]) {
        #[cfg(has_c_oracle)]
        // SAFETY: caller passes `nq`-sized `qpos`.
        unsafe {
            ffi::mj_normalizeQuat(self.ptr, qpos.as_mut_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = qpos;
    }

    #[cfg(has_c_oracle)]
    #[inline]
    pub(crate) fn c_sizes(&self) -> ffi::CModelSizes {
        // SAFETY: `self.ptr` begins with `MJMODEL_SIZES` (`CModelSizes`, 100 `i64`s).
        unsafe { *self.ptr.cast::<ffi::CModelSizes>() }
    }

    /// Estimate actuator length range via C `mj_setLengthRange`.
    ///
    /// # Errors
    /// Returns an error message string if `mj_setLengthRange` fails or the library is unavailable.
    pub fn set_length_range(&mut self, index: i32, opt: &CLROpt) -> Result<(), String> {
        #[cfg(has_c_oracle)]
        {
            let mut err_buf = [0_u8; 1024];
            // SAFETY: `self.ptr` is uniquely borrowed; temporary `mjData` is freed before returning.
            unsafe {
                let d = ffi::mj_makeData(self.ptr);
                if d.is_null() {
                    return Err("mj_makeData returned null".to_owned());
                }
                let ok = ffi::mj_setLengthRange(
                    self.ptr,
                    d,
                    index,
                    core::ptr::from_ref(opt),
                    err_buf.as_mut_ptr().cast::<c_char>(),
                    1024,
                );
                ffi::mj_deleteData(d);
                if ok == 0 {
                    return Err(read_c_err_buf(&err_buf));
                }
            }
            Ok(())
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (index, opt);
            Err("C oracle not built".to_owned())
        }
    }

    /// Recompute `qpos0` / `qpos_spring` derived model constants via C `mj_setConst`.
    ///
    /// # Errors
    /// Returns [`OracleError`] if the C library is not linked or temporary `mjData` allocation fails.
    pub fn set_const(&mut self) -> Result<(), OracleError> {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is uniquely borrowed; temporary `mjData` is freed before returning.
            unsafe {
                let d = ffi::mj_makeData(self.ptr);
                if d.is_null() {
                    return Err(OracleError::AllocationFailed);
                }
                ffi::mj_setConst(self.ptr, d);
                ffi::mj_deleteData(d);
            }
            Ok(())
        }
        #[cfg(not(has_c_oracle))]
        {
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Recompute selected `mjSCGROUP_*` bitmask groups via C `mj_setConstGroups`.
    ///
    /// # Errors
    /// Returns [`OracleError`] if the C library is not linked or temporary `mjData` allocation fails.
    pub fn set_const_groups(&mut self, groups: i32) -> Result<(), OracleError> {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is uniquely borrowed; temporary `mjData` is freed before returning.
            unsafe {
                let d = ffi::mj_makeData(self.ptr);
                if d.is_null() {
                    return Err(OracleError::AllocationFailed);
                }
                ffi::mj_setConstGroups(self.ptr, d, groups);
                ffi::mj_deleteData(d);
            }
            Ok(())
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = groups;
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Query `mj_isPyramidal(m)`.
    #[must_use]
    pub fn is_pyramidal(&self) -> bool {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is valid.
            unsafe { ffi::mj_isPyramidal(self.ptr) != 0 }
        }
        #[cfg(not(has_c_oracle))]
        {
            false
        }
    }

    /// Query `mj_isSparse(m)`.
    #[must_use]
    pub fn is_sparse(&self) -> bool {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is valid.
            unsafe { ffi::mj_isSparse(self.ptr) != 0 }
        }
        #[cfg(not(has_c_oracle))]
        {
            false
        }
    }

    /// Query `mj_isDual(m)`.
    #[must_use]
    pub fn is_dual(&self) -> bool {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is valid.
            unsafe { ffi::mj_isDual(self.ptr) != 0 }
        }
        #[cfg(not(has_c_oracle))]
        {
            false
        }
    }

    /// Query `mj_actuatorDamping(m, obj_type, id, poly)`.
    #[must_use]
    pub fn actuator_damping(&self, obj_type: i32, id: i32) -> (f64, [f64; 2]) {
        #[cfg(has_c_oracle)]
        {
            let mut poly = [0.0_f64; 2];
            // SAFETY: `self.ptr` and `poly` (`mjNPOLY == 2`) are valid.
            let lin = unsafe { ffi::mj_actuatorDamping(self.ptr, obj_type, id, poly.as_mut_ptr()) };
            (lin, poly)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (obj_type, id);
            (0.0, [0.0; 2])
        }
    }

    /// Query `mj_actuatorArmature(m, obj_type, id)`.
    #[must_use]
    pub fn actuator_armature(&self, obj_type: i32, id: i32) -> f64 {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is valid.
            unsafe { ffi::mj_actuatorArmature(self.ptr, obj_type, id) }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (obj_type, id);
            0.0
        }
    }

    /// Query `mj_flexSimple(m, f)`.
    #[must_use]
    pub fn flex_simple(&self, flex_id: i32) -> i32 {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `self.ptr` is valid.
            unsafe { ffi::mj_flexSimple(self.ptr, flex_id) }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = flex_id;
            0
        }
    }

    /// Interpolate flex vertex vectors (`3 * vertnum`) from node vectors (`3 * nodenum`) via `mj_flexInterpVert`.
    pub fn flex_interp_vert(&self, flex_id: i32, nodevec: &[f64], vertvec: &mut [f64]) {
        #[cfg(has_c_oracle)]
        // SAFETY: caller provides `3 * nodenum` and `3 * vertnum` buffers for `flex_id`.
        unsafe {
            ffi::mj_flexInterpVert(self.ptr, flex_id, nodevec.as_ptr(), vertvec.as_mut_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = (flex_id, nodevec, vertvec);
    }

    /// Compute volumetric flex lattice weights at `[0, 1]^3` reference `coord` via `mj_flexInterpWeights`.
    pub fn flex_interp_weights(
        &self,
        flex_id: i32,
        coord: &[f64; 3],
        node: &mut [i32; 27],
        weight: &mut [f64; 27],
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `node` and `weight` have capacity `mjMAXFLEXINTERPW == 27`.
            let nw = unsafe {
                ffi::mj_flexInterpWeights(
                    self.ptr,
                    flex_id,
                    coord.as_ptr(),
                    node.as_mut_ptr(),
                    weight.as_mut_ptr(),
                )
            };
            usize::try_from(nw).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (flex_id, coord, node, weight);
            0
        }
    }

    /// Compute node weights of local vertex `v` of interpolated flex `flex_id` via `mj_flexVertWeights`.
    pub fn flex_vert_weights(
        &self,
        flex_id: i32,
        vert_local: i32,
        node: &mut [i32; 27],
        weight: &mut [f64; 27],
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `node` and `weight` have capacity `mjMAXFLEXINTERPW == 27`.
            let nw = unsafe {
                ffi::mj_flexVertWeights(
                    self.ptr,
                    flex_id,
                    vert_local,
                    node.as_mut_ptr(),
                    weight.as_mut_ptr(),
                )
            };
            usize::try_from(nw).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (flex_id, vert_local, node, weight);
            0
        }
    }

    /// Query `mj_maxContact(m, g1, g2, has_margin)`.
    #[must_use]
    pub fn max_contact(&self, g1: i32, g2: i32, has_margin: bool) -> i32 {
        #[cfg(has_c_oracle)]
        {
            unsafe { ffi::mj_maxContact(self.ptr, g1, g2, c_int::from(has_margin)) }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (g1, g2, has_margin);
            0
        }
    }

    /// Query `mjc_ipcOwnsFlexFlex(m, f1, f2)`.
    #[must_use]
    pub fn ipc_owns_flex_flex(&self, f1: i32, f2: i32) -> bool {
        #[cfg(has_c_oracle)]
        {
            unsafe { ffi::mjc_ipcOwnsFlexFlex(self.ptr, f1, f2) != 0 }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (f1, f2);
            false
        }
    }

    /// Query `mjc_ipcOwnsFlexGeom(m, f, g)`.
    #[must_use]
    pub fn ipc_owns_flex_geom(&self, f: i32, g: i32) -> bool {
        #[cfg(has_c_oracle)]
        {
            unsafe { ffi::mjc_ipcOwnsFlexGeom(self.ptr, f, g) != 0 }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (f, g);
            false
        }
    }

    /// Evaluate `mjc_GeomDist(m, gi, gpos, gmat, x, n, distmax)`.
    #[must_use]
    pub fn geom_dist(
        &self,
        gi: i32,
        gpos: &[f64; 3],
        gmat: &[f64; 9],
        x: &[f64; 3],
        distmax: f64,
    ) -> (f64, [f64; 3]) {
        #[cfg(has_c_oracle)]
        {
            let mut n = [0.0_f64; 3];
            let d = unsafe {
                ffi::mjc_GeomDist(
                    self.ptr,
                    gi,
                    gpos.as_ptr(),
                    gmat.as_ptr(),
                    x.as_ptr(),
                    n.as_mut_ptr(),
                    distmax,
                )
            };
            (d, n)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (gi, gpos, gmat, x, distmax);
            (0.0, [0.0; 3])
        }
    }

    /// Evaluate `mjc_GeomVerts(m, gi, gpos, gmat, out)`.
    pub fn geom_verts(&self, gi: i32, gpos: &[f64; 3], gmat: &[f64; 9], out: &mut [f64]) -> usize {
        #[cfg(has_c_oracle)]
        {
            let count = unsafe {
                ffi::mjc_GeomVerts(self.ptr, gi, gpos.as_ptr(), gmat.as_ptr(), out.as_mut_ptr())
            };
            usize::try_from(count).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (gi, gpos, gmat, out);
            0
        }
    }

    /// Evaluate `mjc_GeomEdges(m, gi, gpos, gmat, out)`.
    pub fn geom_edges(&self, gi: i32, gpos: &[f64; 3], gmat: &[f64; 9], out: &mut [f64]) -> usize {
        #[cfg(has_c_oracle)]
        {
            let count = unsafe {
                ffi::mjc_GeomEdges(self.ptr, gi, gpos.as_ptr(), gmat.as_ptr(), out.as_mut_ptr())
            };
            usize::try_from(count).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (gi, gpos, gmat, out);
            0
        }
    }
}

impl Drop for OracleModel {
    fn drop(&mut self) {
        #[cfg(has_c_oracle)]
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is uniquely owned by `OracleModel` and no `OracleData` borrows outlive `&self`.
            unsafe { ffi::mj_deleteModel(self.ptr) };
        }
    }
}

/// RAII wrapper around a C `mjData*`, lifetime-bound to its parent [`OracleModel`].
pub struct OracleData<'m> {
    #[allow(dead_code)]
    model: &'m OracleModel,
    #[cfg(has_c_oracle)]
    ptr: *mut ffi::mjData,
}

impl fmt::Debug for OracleData<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OracleData").finish_non_exhaustive()
    }
}

impl OracleData<'_> {
    /// Return C `mjData::narena` (offset 0 of `mjData`).
    #[must_use]
    pub fn narena(&self) -> i64 {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `mjData` begins with `(mjtSize narena, mjtSize nbuffer)`.
            unsafe { (*self.ptr.cast::<[i64; 2]>())[0] }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    /// Return C `mjData::nbuffer` (offset 8 of `mjData`).
    #[must_use]
    pub fn nbuffer(&self) -> i64 {
        #[cfg(has_c_oracle)]
        {
            // SAFETY: `mjData` begins with `(mjtSize narena, mjtSize nbuffer)`.
            unsafe { (*self.ptr.cast::<[i64; 2]>())[1] }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    /// Reset data to model defaults (`mj_resetData`).
    pub fn reset(&mut self) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid and uniquely borrowed via `&mut self`.
        unsafe {
            ffi::mj_resetData(self.model.ptr, self.ptr);
        }
    }

    /// Reset data to keyframe `key` (`mj_resetDataKeyframe`).
    pub fn reset_keyframe(&mut self, key: i32) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid.
        unsafe {
            ffi::mj_resetDataKeyframe(self.model.ptr, self.ptr, key);
        }
        #[cfg(not(has_c_oracle))]
        let _ = key;
    }

    /// Run `mj_forward` without integrating in time.
    pub fn forward(&mut self) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid.
        unsafe {
            ffi::mj_forward(self.model.ptr, self.ptr);
        }
    }

    /// Advance simulation by one timestep (`mj_step`).
    pub fn step(&mut self) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid.
        unsafe {
            ffi::mj_step(self.model.ptr, self.ptr);
        }
    }

    /// Run pre-control half-step (`mj_step1`).
    pub fn step1(&mut self) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid.
        unsafe {
            ffi::mj_step1(self.model.ptr, self.ptr);
        }
    }

    /// Run post-control half-step (`mj_step2`).
    pub fn step2(&mut self) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid.
        unsafe {
            ffi::mj_step2(self.model.ptr, self.ptr);
        }
    }

    /// Run inverse dynamics (`mj_inverse`).
    pub fn inverse(&mut self) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid.
        unsafe {
            ffi::mj_inverse(self.model.ptr, self.ptr);
        }
    }

    /// Extract a state vector matching `spec` (`mj_getState`).
    pub fn get_state(&self, spec: StateSpec) -> Vec<f64> {
        #[cfg(has_c_oracle)]
        {
            let len = self.model.state_size(spec);
            let mut out = vec![0.0_f64; len];
            if len > 0 {
                #[allow(clippy::cast_possible_wrap)]
                let sig = spec.bits() as c_int;
                // SAFETY: `out` has capacity `len == mj_stateSize(m, sig)`.
                unsafe {
                    ffi::mj_getState(self.model.ptr, self.ptr, out.as_mut_ptr(), sig);
                }
            }
            out
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = spec;
            Vec::new()
        }
    }

    /// Overwrite the state components in `spec` from `values` (`mj_setState`).
    ///
    /// # Errors
    /// Returns [`OracleError::StateLengthMismatch`] if `values.len() != model.state_size(spec)`.
    pub fn set_state(&mut self, spec: StateSpec, values: &[f64]) -> Result<(), OracleError> {
        let expected = self.model.state_size(spec);
        if values.len() != expected {
            return Err(OracleError::StateLengthMismatch {
                got: values.len(),
                expected,
            });
        }
        #[cfg(has_c_oracle)]
        if expected > 0 {
            #[allow(clippy::cast_possible_wrap)]
            let sig = spec.bits() as c_int;
            // SAFETY: `values` has length `expected == mj_stateSize(m, sig)`.
            unsafe {
                ffi::mj_setState(self.model.ptr, self.ptr, values.as_ptr(), sig);
            }
        }
        Ok(())
    }

    /// Extract C `d->M` (`nC` elements) via `mj_addM` into a fresh CSR buffer.
    #[must_use]
    pub fn extract_sparse_m(&mut self, nv: usize, n_c: usize, m_rowadr: &[i32]) -> Vec<f64> {
        #[cfg(has_c_oracle)]
        {
            let mut dst = vec![0.0_f64; n_c];
            let mut rownnz = vec![0_i32; nv];
            let mut colind = vec![0_i32; n_c];
            // SAFETY: `dst` and `colind` have `n_c` capacity and `m_rowadr` matches `m->M_rowadr`.
            unsafe {
                ffi::mj_addM(
                    self.model.ptr,
                    self.ptr,
                    dst.as_mut_ptr(),
                    rownnz.as_mut_ptr(),
                    m_rowadr.as_ptr(),
                    colind.as_mut_ptr(),
                );
            }
            dst
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (nv, n_c, m_rowadr);
            Vec::new()
        }
    }

    /// Expand C `d->M` into a dense `nv x nv` matrix via `mj_fullM`.
    #[must_use]
    pub fn full_m(&self, nv: usize) -> Vec<f64> {
        #[cfg(has_c_oracle)]
        {
            let mut dst = vec![0.0_f64; nv * nv];
            // SAFETY: `dst` has `nv * nv` capacity.
            unsafe {
                ffi::mj_fullM(self.model.ptr, self.ptr, dst.as_mut_ptr());
            }
            dst
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = nv;
            Vec::new()
        }
    }

    /// Multiply `vec` (`nv`) by C `d->M` via `mj_mulM`.
    #[must_use]
    pub fn mul_m(&self, vec: &[f64]) -> Vec<f64> {
        #[cfg(has_c_oracle)]
        {
            let mut res = vec![0.0_f64; vec.len()];
            // SAFETY: caller provides `nv`-sized `vec`.
            unsafe {
                ffi::mj_mulM(self.model.ptr, self.ptr, res.as_mut_ptr(), vec.as_ptr());
            }
            res
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = vec;
            Vec::new()
        }
    }

    /// Multiply `vec` (`nv`) by C `M^(1/2)` via `mj_mulM2`.
    #[must_use]
    pub fn mul_m2(&self, vec: &[f64]) -> Vec<f64> {
        #[cfg(has_c_oracle)]
        {
            let mut res = vec![0.0_f64; vec.len()];
            // SAFETY: caller provides `nv`-sized `vec`.
            unsafe {
                ffi::mj_mulM2(self.model.ptr, self.ptr, res.as_mut_ptr(), vec.as_ptr());
            }
            res
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = vec;
            Vec::new()
        }
    }

    /// Solve `M * x = y` for `n` right-hand-side vectors via C `mj_solveM`.
    ///
    /// # Panics
    /// Panics if `n` exceeds `c_int::MAX`.
    #[must_use]
    pub fn solve_m(&mut self, y: &[f64], nv: usize, n: usize) -> Vec<f64> {
        #[cfg(has_c_oracle)]
        {
            let mut x = vec![0.0_f64; n * nv];
            // SAFETY: `x` and `y` have length `n * nv`.
            unsafe {
                ffi::mj_solveM(
                    self.model.ptr,
                    self.ptr,
                    x.as_mut_ptr(),
                    y.as_ptr(),
                    c_int::try_from(n).expect("n fits c_int"),
                );
            }
            x
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (y, nv, n);
            Vec::new()
        }
    }

    /// Accumulate a Cartesian force/torque via C `mj_applyFT`.
    pub fn apply_ft(
        &mut self,
        force: Option<&[f64; 3]>,
        torque: Option<&[f64; 3]>,
        point: &[f64; 3],
        body: i32,
        qfrc_target: &mut [f64],
    ) {
        #[cfg(has_c_oracle)]
        // SAFETY: `qfrc_target` has length `nv` and pointers are valid or null.
        unsafe {
            ffi::mj_applyFT(
                self.model.ptr,
                self.ptr,
                force.map_or(core::ptr::null(), |v| v.as_ptr()),
                torque.map_or(core::ptr::null(), |v| v.as_ptr()),
                point.as_ptr(),
                body,
                qfrc_target.as_mut_ptr(),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (force, torque, point, body, qfrc_target);
    }

    /// Reset `ctrl` to neutral values via C `mj_resetCtrl`.
    pub fn reset_ctrl(&mut self) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid.
        unsafe {
            ffi::mj_resetCtrl(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_forwardSkip(m, d, skipstage, skipsensor)`.
    pub fn forward_skip(&mut self, skipstage: i32, skipsensor: bool) {
        #[cfg(has_c_oracle)]
        // SAFETY: `self.model.ptr` and `self.ptr` are valid.
        unsafe {
            ffi::mj_forwardSkip(self.model.ptr, self.ptr, skipstage, c_int::from(skipsensor));
        }
        #[cfg(not(has_c_oracle))]
        let _ = (skipstage, skipsensor);
    }

    /// Run `mj_fwdKinematics`.
    pub fn fwd_kinematics(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_fwdKinematics(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_fwdPosition`.
    pub fn fwd_position(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_fwdPosition(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_fwdVelocity`.
    pub fn fwd_velocity(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_fwdVelocity(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_fwdActuation`.
    pub fn fwd_actuation(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_fwdActuation(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_fwdAcceleration`.
    pub fn fwd_acceleration(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_fwdAcceleration(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_energyPos`.
    pub fn energy_pos(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_energyPos(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_energyVel`.
    pub fn energy_vel(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_energyVel(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_checkPos`.
    pub fn check_pos(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_checkPos(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_checkVel`.
    pub fn check_vel(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_checkVel(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_checkAcc`.
    pub fn check_acc(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_checkAcc(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_kinematics`.
    pub fn kinematics(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_kinematics(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_comPos`.
    pub fn com_pos(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_comPos(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_camlight`.
    pub fn camlight(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_camlight(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_flex`.
    pub fn flex(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_flex(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_tendon`.
    pub fn tendon(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_tendon(self.model.ptr, self.ptr);
        }
    }

    /// Compute `mj_tendonDot(m, d, id, vec)`.
    pub fn tendon_dot(&mut self, tendon_id: i32, vec: &[f64]) -> f64 {
        #[cfg(has_c_oracle)]
        // SAFETY: caller provides `nv`-sized `vec`.
        unsafe {
            ffi::mj_tendonDot(self.model.ptr, self.ptr, tendon_id, vec.as_ptr())
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (tendon_id, vec);
            0.0
        }
    }

    /// Run `mj_transmission`.
    pub fn transmission(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_transmission(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_crb`.
    pub fn crb(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_crb(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_makeM`.
    pub fn make_m(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_makeM(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_factorM`.
    pub fn factor_m(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_factorM(self.model.ptr, self.ptr);
        }
    }

    /// Half-solve `x = sqrt(inv(D)) * inv(L') * y` via C `mj_solveM2`.
    ///
    /// # Panics
    /// Panics if `n` exceeds `c_int::MAX`.
    #[must_use]
    pub fn solve_m2(&mut self, y: &[f64], sqrt_inv_d: &[f64], nv: usize, n: usize) -> Vec<f64> {
        #[cfg(has_c_oracle)]
        {
            let mut x = vec![0.0_f64; n * nv];
            // SAFETY: `x` and `y` have length `n * nv`, `sqrt_inv_d` has length `nv`.
            unsafe {
                ffi::mj_solveM2(
                    self.model.ptr,
                    self.ptr,
                    x.as_mut_ptr(),
                    y.as_ptr(),
                    sqrt_inv_d.as_ptr(),
                    c_int::try_from(n).expect("n fits c_int"),
                );
            }
            x
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (y, sqrt_inv_d, nv, n);
            Vec::new()
        }
    }

    /// Run `mj_comVel`.
    pub fn com_vel(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_comVel(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_passive`.
    pub fn passive(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_passive(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_subtreeVel`.
    pub fn subtree_vel(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_subtreeVel(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_rne(m, d, flg_acc, result)` and write `nv` elements into `result`.
    pub fn rne(&mut self, flg_acc: bool, result: &mut [f64]) {
        #[cfg(has_c_oracle)]
        // SAFETY: caller provides `nv`-sized `result`.
        unsafe {
            ffi::mj_rne(
                self.model.ptr,
                self.ptr,
                c_int::from(flg_acc),
                result.as_mut_ptr(),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (flg_acc, result);
    }

    /// Run `mj_rnePostConstraint`.
    pub fn rne_post_constraint(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_rnePostConstraint(self.model.ptr, self.ptr);
        }
    }

    /// Run `mj_tendonBias(m, d, qfrc)`.
    pub fn tendon_bias(&mut self, qfrc: &mut [f64]) {
        #[cfg(has_c_oracle)]
        // SAFETY: caller provides `nv`-sized `qfrc`.
        unsafe {
            ffi::mj_tendonBias(self.model.ptr, self.ptr, qfrc.as_mut_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = qfrc;
    }

    /// Run `mj_updateSleep`.
    pub fn update_sleep(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_updateSleep(self.model.ptr, self.ptr);
        }
    }

    /// Query `mj_sleepState(m, d, obj_type, id)`.
    #[must_use]
    pub fn sleep_state(&self, obj_type: i32, id: i32) -> i32 {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_sleepState(self.model.ptr, self.ptr, obj_type, id)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (obj_type, id);
            0
        }
    }

    /// Multiply `vec` (`nv`) by C constraint Jacobian `efc_J` via `mj_mulJacVec`.
    pub fn mul_jac_vec(&self, res: &mut [f64], vec: &[f64]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_mulJacVec(self.model.ptr, self.ptr, res.as_mut_ptr(), vec.as_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = (res, vec);
    }

    /// Multiply `vec` (`nefc`) by C constraint Jacobian transpose `efc_J'` via `mj_mulJacTVec`.
    pub fn mul_jac_t_vec(&self, res: &mut [f64], vec: &[f64]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_mulJacTVec(self.model.ptr, self.ptr, res.as_mut_ptr(), vec.as_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = (res, vec);
    }

    /// Compute `mj_jac(m, d, jacp, jacr, point, body)`.
    pub fn jac(
        &self,
        jacp: Option<&mut [f64]>,
        jacr: Option<&mut [f64]>,
        point: &[f64; 3],
        body: i32,
    ) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jac(
                self.model.ptr,
                self.ptr,
                jacp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                point.as_ptr(),
                body,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jacp, jacr, point, body);
    }

    /// Compute `mj_jacBody(m, d, jacp, jacr, body)`.
    pub fn jac_body(&self, jacp: Option<&mut [f64]>, jacr: Option<&mut [f64]>, body: i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacBody(
                self.model.ptr,
                self.ptr,
                jacp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                body,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jacp, jacr, body);
    }

    /// Compute `mj_jacBodyCom(m, d, jacp, jacr, body)`.
    pub fn jac_body_com(&self, jacp: Option<&mut [f64]>, jacr: Option<&mut [f64]>, body: i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacBodyCom(
                self.model.ptr,
                self.ptr,
                jacp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                body,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jacp, jacr, body);
    }

    /// Compute `mj_jacSubtreeCom(m, d, jacp, body)`.
    pub fn jac_subtree_com(&mut self, jacp: &mut [f64], body: i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacSubtreeCom(self.model.ptr, self.ptr, jacp.as_mut_ptr(), body);
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jacp, body);
    }

    /// Compute `mj_jacGeom(m, d, jacp, jacr, geom)`.
    pub fn jac_geom(&self, jacp: Option<&mut [f64]>, jacr: Option<&mut [f64]>, geom: i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacGeom(
                self.model.ptr,
                self.ptr,
                jacp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                geom,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jacp, jacr, geom);
    }

    /// Compute `mj_jacSite(m, d, jacp, jacr, site)`.
    pub fn jac_site(&self, jacp: Option<&mut [f64]>, jacr: Option<&mut [f64]>, site: i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacSite(
                self.model.ptr,
                self.ptr,
                jacp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                site,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jacp, jacr, site);
    }

    /// Compute `mj_jacPointAxis(m, d, jac_point, jac_axis, point, axis, body)`.
    pub fn jac_point_axis(
        &mut self,
        jac_point: Option<&mut [f64]>,
        jac_axis: Option<&mut [f64]>,
        point: &[f64; 3],
        axis: &[f64; 3],
        body: i32,
    ) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacPointAxis(
                self.model.ptr,
                self.ptr,
                jac_point.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jac_axis.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                point.as_ptr(),
                axis.as_ptr(),
                body,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jac_point, jac_axis, point, axis, body);
    }

    /// Compute `mj_jacDot(m, d, jacp, jacr, point, body)`.
    pub fn jac_dot(
        &self,
        jacp: Option<&mut [f64]>,
        jacr: Option<&mut [f64]>,
        point: &[f64; 3],
        body: i32,
    ) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacDot(
                self.model.ptr,
                self.ptr,
                jacp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                point.as_ptr(),
                body,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jacp, jacr, point, body);
    }

    /// Compute `mj_jacDotSparse(m, d, jacp, jacr, point, body, NV, chain, flg_skipcommon)`.
    ///
    /// # Panics
    /// Panics if `chain.len()` exceeds `c_int::MAX`.
    #[allow(clippy::too_many_arguments)]
    pub fn jac_dot_sparse(
        &self,
        jacp: Option<&mut [f64]>,
        jacr: Option<&mut [f64]>,
        point: &[f64; 3],
        body: i32,
        chain: &[i32],
        flg_skipcommon: bool,
    ) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacDotSparse(
                self.model.ptr,
                self.ptr,
                jacp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                point.as_ptr(),
                body,
                c_int::try_from(chain.len()).expect("chain fits c_int"),
                chain.as_ptr(),
                c_int::from(flg_skipcommon),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jacp, jacr, point, body, chain, flg_skipcommon);
    }

    /// Compute `mj_jacDifPair` (`pos2 - pos1`, dense or sparse).
    #[allow(clippy::too_many_arguments)]
    pub fn jac_dif_pair(
        &self,
        chain: Option<&mut [i32]>,
        b1: i32,
        b2: i32,
        pos1: &[f64; 3],
        pos2: &[f64; 3],
        jac1p: Option<&mut [f64]>,
        jac2p: Option<&mut [f64]>,
        jacdifp: Option<&mut [f64]>,
        jac1r: Option<&mut [f64]>,
        jac2r: Option<&mut [f64]>,
        jacdifr: Option<&mut [f64]>,
        is_sparse: bool,
        flg_skipcommon: bool,
    ) -> i32 {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacDifPair(
                self.model.ptr,
                self.ptr,
                chain.map_or(core::ptr::null_mut(), <[i32]>::as_mut_ptr),
                b1,
                b2,
                pos1.as_ptr(),
                pos2.as_ptr(),
                jac1p.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jac2p.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacdifp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jac1r.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jac2r.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacdifr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                c_int::from(is_sparse),
                c_int::from(flg_skipcommon),
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (
                chain,
                b1,
                b2,
                pos1,
                pos2,
                jac1p,
                jac2p,
                jacdifp,
                jac1r,
                jac2r,
                jacdifr,
                is_sparse,
                flg_skipcommon,
            );
            0
        }
    }

    /// Compute `mj_jacSum` (dense when `chain` is `None`, sparse when `chain` is `Some`).
    ///
    /// # Panics
    /// Panics if `body.len() != weight.len()` or exceeds `c_int::MAX`.
    #[allow(clippy::too_many_arguments)]
    pub fn jac_sum(
        &mut self,
        chain: Option<&mut [i32]>,
        body: &[i32],
        weight: &[f64],
        point: &[f64; 3],
        jacp: Option<&mut [f64]>,
        jacr: Option<&mut [f64]>,
        flg_rot: bool,
    ) -> i32 {
        assert_eq!(body.len(), weight.len());
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_jacSum(
                self.model.ptr,
                self.ptr,
                chain.map_or(core::ptr::null_mut(), <[i32]>::as_mut_ptr),
                c_int::try_from(body.len()).expect("body count fits c_int"),
                body.as_ptr(),
                weight.as_ptr(),
                point.as_ptr(),
                jacp.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                jacr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                c_int::from(flg_rot),
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (chain, body, weight, point, jacp, jacr, flg_rot);
            0
        }
    }

    /// Compute `mj_angmomMat(m, d, mat, body)`.
    pub fn angmom_mat(&mut self, mat: &mut [f64], body: i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_angmomMat(self.model.ptr, self.ptr, mat.as_mut_ptr(), body);
        }
        #[cfg(not(has_c_oracle))]
        let _ = (mat, body);
    }

    /// Compute `mj_objectVelocity(m, d, objtype, objid, res, flg_local)`.
    #[must_use]
    pub fn object_velocity(&self, objtype: i32, objid: i32, flg_local: bool) -> [f64; 6] {
        #[cfg(has_c_oracle)]
        {
            let mut res = [0.0_f64; 6];
            unsafe {
                ffi::mj_objectVelocity(
                    self.model.ptr,
                    self.ptr,
                    objtype,
                    objid,
                    res.as_mut_ptr(),
                    c_int::from(flg_local),
                );
            }
            res
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (objtype, objid, flg_local);
            [0.0; 6]
        }
    }

    /// Compute `mj_objectAcceleration(m, d, objtype, objid, res, flg_local)`.
    #[must_use]
    pub fn object_acceleration(&self, objtype: i32, objid: i32, flg_local: bool) -> [f64; 6] {
        #[cfg(has_c_oracle)]
        {
            let mut res = [0.0_f64; 6];
            unsafe {
                ffi::mj_objectAcceleration(
                    self.model.ptr,
                    self.ptr,
                    objtype,
                    objid,
                    res.as_mut_ptr(),
                    c_int::from(flg_local),
                );
            }
            res
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (objtype, objid, flg_local);
            [0.0; 6]
        }
    }

    /// Compute `mj_local2Global(d, xpos, xmat, pos, quat, body, sameframe)`.
    #[must_use]
    pub fn local_2_global(
        &mut self,
        pos: &[f64; 3],
        quat: &[f64; 4],
        body: i32,
        sameframe: u8,
    ) -> ([f64; 3], [f64; 9]) {
        #[cfg(has_c_oracle)]
        {
            let mut xpos = [0.0_f64; 3];
            let mut xmat = [0.0_f64; 9];
            unsafe {
                ffi::mj_local2Global(
                    self.ptr,
                    xpos.as_mut_ptr(),
                    xmat.as_mut_ptr(),
                    pos.as_ptr(),
                    quat.as_ptr(),
                    body,
                    sameframe,
                );
            }
            (xpos, xmat)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (pos, quat, body, sameframe);
            ([0.0; 3], [0.0; 9])
        }
    }

    /// Evaluate `mj_tendonCable(m, d, i, frc, frc_spring, frc_damper, dtdx, dtdv)`.
    #[must_use]
    pub fn tendon_cable(&self, tendon_id: i32) -> (bool, f64, f64, f64, f64, f64) {
        #[cfg(has_c_oracle)]
        {
            let mut frc = 0.0;
            let mut frc_spring = 0.0;
            let mut frc_damper = 0.0;
            let mut dtdx = 0.0;
            let mut dtdv = 0.0;
            let is_cable = unsafe {
                ffi::mj_tendonCable(
                    self.model.ptr,
                    self.ptr,
                    tendon_id,
                    &raw mut frc,
                    &raw mut frc_spring,
                    &raw mut frc_damper,
                    &raw mut dtdx,
                    &raw mut dtdv,
                ) != 0
            };
            (is_cable, frc, frc_spring, frc_damper, dtdx, dtdv)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = tendon_id;
            (false, 0.0, 0.0, 0.0, 0.0, 0.0)
        }
    }

    /// Gather `J * vec` in world coordinates for flex `flex_id` via `mj_flexGather`.
    pub fn flex_gather(&mut self, flex_id: i32, res: &mut [f64], vec: &[f64]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_flexGather(
                self.model.ptr,
                self.ptr,
                flex_id,
                res.as_mut_ptr(),
                vec.as_ptr(),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (flex_id, res, vec);
    }

    /// Scatter `scale * J' * vec` into `res` (`nv`) for flex `flex_id` via `mj_flexScatter`.
    pub fn flex_scatter(&mut self, flex_id: i32, res: &mut [f64], vec: &[f64], scale: f64) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_flexScatter(
                self.model.ptr,
                self.ptr,
                flex_id,
                res.as_mut_ptr(),
                vec.as_ptr(),
                scale,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (flex_id, res, vec, scale);
    }

    /// Gather global node positions and velocities for flex `flex_id` via `mju_flexGatherState`.
    pub fn flex_gather_state(&self, flex_id: i32, xpos: &mut [f64], vel: &mut [f64]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mju_flexGatherState(
                self.model.ptr,
                self.ptr,
                flex_id,
                xpos.as_mut_ptr(),
                vel.as_mut_ptr(),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (flex_id, xpos, vel);
    }

    /// Compute global position of lattice node `node_global` in interpolated flex `flex_id`.
    #[must_use]
    pub fn flex_node_pos(&self, flex_id: i32, node_global: i32) -> [f64; 3] {
        #[cfg(has_c_oracle)]
        {
            let mut pos = [0.0_f64; 3];
            unsafe {
                ffi::mj_flexNodePos(
                    self.model.ptr,
                    self.ptr,
                    flex_id,
                    node_global,
                    pos.as_mut_ptr(),
                );
            }
            pos
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (flex_id, node_global);
            [0.0; 3]
        }
    }
}

#[cfg(has_c_oracle)]
#[inline]
unsafe fn ptr_slice<'a, T>(ptr: *const T, count: i64) -> &'a [T] {
    let len = usize::try_from(count).unwrap_or(0);
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        // SAFETY: caller guarantees `ptr` points to `len` initialized `T` elements inside `d->buffer`.
        unsafe { core::slice::from_raw_parts(ptr, len) }
    }
}

#[cfg(has_c_oracle)]
#[inline]
unsafe fn ptr_slice_mut<'a, T>(ptr: *mut T, count: i64) -> &'a mut [T] {
    let len = usize::try_from(count).unwrap_or(0);
    if len == 0 || ptr.is_null() {
        &mut []
    } else {
        // SAFETY: caller guarantees `ptr` points to `len` initialized `T` elements inside `d->buffer`.
        unsafe { core::slice::from_raw_parts_mut(ptr, len) }
    }
}

/// Direct read/write accessors to C `mjData` buffer fields for differential testing.
#[allow(missing_docs)]
impl OracleData<'_> {
    #[must_use]
    pub fn time(&self) -> f64 {
        #[cfg(has_c_oracle)]
        {
            unsafe { (*self.ptr).time }
        }
        #[cfg(not(has_c_oracle))]
        {
            0.0
        }
    }

    pub fn set_time(&mut self, t: f64) {
        #[cfg(has_c_oracle)]
        unsafe {
            (*self.ptr).time = t;
        }
        #[cfg(not(has_c_oracle))]
        let _ = t;
    }

    #[must_use]
    pub fn energy(&self) -> [f64; 2] {
        #[cfg(has_c_oracle)]
        {
            unsafe { (*self.ptr).energy }
        }
        #[cfg(not(has_c_oracle))]
        {
            [0.0; 2]
        }
    }

    #[must_use]
    pub fn awake_counts(&self) -> (i32, i32, i32, i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            let d = &*self.ptr;
            (d.ntree_awake, d.nbody_awake, d.nparent_awake, d.nv_awake)
        }
        #[cfg(not(has_c_oracle))]
        {
            (0, 0, 0, 0)
        }
    }

    #[must_use]
    pub fn lazy_flags(&self) -> (bool, bool, bool, bool) {
        #[cfg(has_c_oracle)]
        unsafe {
            let d = &*self.ptr;
            (
                d.flg_energypos != 0,
                d.flg_energyvel != 0,
                d.flg_subtreevel != 0,
                d.flg_rnepost != 0,
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            (false, false, false, false)
        }
    }

    #[must_use]
    pub fn qpos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qpos, self.model.c_sizes().nq)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn qpos_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).qpos, self.model.c_sizes().nq)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn qvel(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qvel, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn qvel_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).qvel, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn act(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).act, self.model.c_sizes().na)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn act_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).act, self.model.c_sizes().na)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn history(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).history, self.model.c_sizes().nhistory)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn history_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).history, self.model.c_sizes().nhistory)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn ctrl(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).ctrl, self.model.c_sizes().nu)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn ctrl_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).ctrl, self.model.c_sizes().nu)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn qfrc_applied(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_applied, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn qfrc_applied_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).qfrc_applied, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn xfrc_applied(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).xfrc_applied, self.model.c_sizes().nbody * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn xfrc_applied_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).xfrc_applied, self.model.c_sizes().nbody * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn mocap_pos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).mocap_pos, self.model.c_sizes().nmocap * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn mocap_pos_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).mocap_pos, self.model.c_sizes().nmocap * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn mocap_quat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).mocap_quat, self.model.c_sizes().nmocap * 4)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn mocap_quat_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).mocap_quat, self.model.c_sizes().nmocap * 4)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn qacc(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qacc, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn qacc_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).qacc, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn act_dot(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).act_dot, self.model.c_sizes().na)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn tree_asleep(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).tree_asleep, self.model.c_sizes().ntree)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    pub fn tree_asleep_mut(&mut self) -> &mut [i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).tree_asleep, self.model.c_sizes().ntree)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn xpos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).xpos, self.model.c_sizes().nbody * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn xquat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).xquat, self.model.c_sizes().nbody * 4)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn xmat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).xmat, self.model.c_sizes().nbody * 9)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn xipos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).xipos, self.model.c_sizes().nbody * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn xiquat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).xiquat, self.model.c_sizes().nbody * 4)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn ximat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).ximat, self.model.c_sizes().nbody * 9)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn xanchor(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).xanchor, self.model.c_sizes().njnt * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn xaxis(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).xaxis, self.model.c_sizes().njnt * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn geom_xpos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).geom_xpos, self.model.c_sizes().ngeom * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn geom_xquat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).geom_xquat, self.model.c_sizes().ngeom * 4)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn geom_xmat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).geom_xmat, self.model.c_sizes().ngeom * 9)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn site_xpos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).site_xpos, self.model.c_sizes().nsite * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn site_xquat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).site_xquat, self.model.c_sizes().nsite * 4)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn site_xmat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).site_xmat, self.model.c_sizes().nsite * 9)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cam_xpos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cam_xpos, self.model.c_sizes().ncam * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cam_xmat(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cam_xmat, self.model.c_sizes().ncam * 9)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn light_xpos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).light_xpos, self.model.c_sizes().nlight * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn light_xdir(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).light_xdir, self.model.c_sizes().nlight * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn subtree_com(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).subtree_com, self.model.c_sizes().nbody * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cdof(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cdof, self.model.c_sizes().nv * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cinert(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cinert, self.model.c_sizes().nbody * 10)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn flexvert_xpos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice(
                (*self.ptr).flexvert_xpos,
                self.model.c_sizes().nflexvert * 3,
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn flexelem_aabb(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice(
                (*self.ptr).flexelem_aabb,
                self.model.c_sizes().nflexelem * 6,
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn flexedge_j(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).flexedge_J, self.model.c_sizes().nJfe)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn flexedge_length(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).flexedge_length, self.model.c_sizes().nflexedge)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn bvh_aabb_dyn(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice(
                (*self.ptr).bvh_aabb_dyn,
                self.model.c_sizes().nbvhdynamic * 6,
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn ten_wrapadr(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).ten_wrapadr, self.model.c_sizes().ntendon)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn ten_wrapnum(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).ten_wrapnum, self.model.c_sizes().ntendon)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn ten_j(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).ten_J, self.model.c_sizes().nJten)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn ten_length(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).ten_length, self.model.c_sizes().ntendon)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn wrap_obj(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).wrap_obj, self.model.c_sizes().nwrap * 2)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn wrap_xpos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).wrap_xpos, self.model.c_sizes().nwrap * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn actuator_length(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).actuator_length, self.model.c_sizes().nout)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn moment_rownnz(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).moment_rownnz, self.model.c_sizes().nout)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn moment_rowadr(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).moment_rowadr, self.model.c_sizes().nout)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn moment_colind(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).moment_colind, self.model.c_sizes().nJmom)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn actuator_moment(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).actuator_moment, self.model.c_sizes().nJmom)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn crb_slice(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).crb, self.model.c_sizes().nbody * 10)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn m_csr(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).M, self.model.c_sizes().nC)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn q_ld(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qLD, self.model.c_sizes().nC)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn q_ldiag_inv(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qLDiagInv, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn tree_awake(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).tree_awake, self.model.c_sizes().ntree)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn body_awake(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).body_awake, self.model.c_sizes().nbody)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn body_awake_ind(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).body_awake_ind, self.model.c_sizes().nbody)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn parent_awake_ind(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).parent_awake_ind, self.model.c_sizes().nbody)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn dof_awake_ind(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).dof_awake_ind, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn flexedge_velocity(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice(
                (*self.ptr).flexedge_velocity,
                self.model.c_sizes().nflexedge,
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn ten_velocity(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).ten_velocity, self.model.c_sizes().ntendon)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn actuator_velocity(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).actuator_velocity, self.model.c_sizes().nout)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cvel(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cvel, self.model.c_sizes().nbody * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cdof_dot(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cdof_dot, self.model.c_sizes().nv * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_bias(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_bias, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_spring(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_spring, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_damper(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_damper, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_gravcomp(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_gravcomp, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_fluid(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_fluid, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_adhesion(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_adhesion, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_passive(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_passive, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn subtree_linvel(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).subtree_linvel, self.model.c_sizes().nbody * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn subtree_angmom(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).subtree_angmom, self.model.c_sizes().nbody * 3)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn actuator_force(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).actuator_force, self.model.c_sizes().nout)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_actuator(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_actuator, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_smooth(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_smooth, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qacc_smooth(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qacc_smooth, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cacc(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cacc, self.model.c_sizes().nbody * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cfrc_int(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cfrc_int, self.model.c_sizes().nbody * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn cfrc_ext(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).cfrc_ext, self.model.c_sizes().nbody * 6)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    /// Run `mj_collision(m, d)`.
    pub fn collision(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_collision(self.model.ptr, self.ptr);
        }
    }

    #[must_use]
    pub fn ncon(&self) -> i32 {
        #[cfg(has_c_oracle)]
        {
            unsafe { (*self.ptr).ncon }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    #[must_use]
    pub fn maxuse_con(&self) -> i32 {
        #[cfg(has_c_oracle)]
        {
            unsafe { (*self.ptr).maxuse_con }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    #[must_use]
    pub fn parena(&self) -> usize {
        #[cfg(has_c_oracle)]
        {
            unsafe { (*self.ptr).parena }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    #[must_use]
    pub fn maxuse_arena(&self) -> i64 {
        #[cfg(has_c_oracle)]
        {
            unsafe { (*self.ptr).maxuse_arena }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    #[must_use]
    pub fn warning_number(&self, warn_idx: usize) -> i32 {
        #[cfg(has_c_oracle)]
        {
            unsafe { (*self.ptr).warning[warn_idx].number }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = warn_idx;
            0
        }
    }

    #[must_use]
    pub fn contacts(&self) -> &[CContact] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).contact, i64::from((*self.ptr).ncon))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn bvh_active(&self) -> &[u8] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).bvh_active, self.model.c_sizes().nbvh)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    /// Invoke `mj_addContact(m, d, con)`.
    pub fn add_contact(&mut self, con: &CContact) -> i32 {
        #[cfg(has_c_oracle)]
        {
            unsafe { ffi::mj_addContact(self.model.ptr, self.ptr, core::ptr::from_ref(con)) }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = con;
            0
        }
    }

    pub fn plane_sphere(
        &mut self,
        con: &mut [CPreContact],
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_PlaneSphere(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn plane_capsule(
        &mut self,
        con: &mut [CPreContact],
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_PlaneCapsule(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn plane_cylinder(
        &mut self,
        con: &mut [CPreContact],
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_PlaneCylinder(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn plane_box(&mut self, con: &mut [CPreContact], g1: i32, g2: i32, margin: f64) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_PlaneBox(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn sphere_sphere(
        &mut self,
        con: &mut [CPreContact],
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_SphereSphere(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn sphere_capsule(
        &mut self,
        con: &mut [CPreContact],
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_SphereCapsule(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn sphere_cylinder(
        &mut self,
        con: &mut [CPreContact],
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_SphereCylinder(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn capsule_capsule(
        &mut self,
        con: &mut [CPreContact],
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_CapsuleCapsule(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn sphere_box(&mut self, con: &mut [CPreContact], g1: i32, g2: i32, margin: f64) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_SphereBox(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn capsule_box(&mut self, con: &mut [CPreContact], g1: i32, g2: i32, margin: f64) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_CapsuleBox(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn box_box(&mut self, con: &mut [CPreContact], g1: i32, g2: i32, margin: f64) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_BoxBox(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn convex(&mut self, con: &mut [CPreContact], g1: i32, g2: i32, margin: f64) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_Convex(self.model.ptr, self.ptr, con.as_mut_ptr(), g1, g2, margin)
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    pub fn advance_geom_pair(
        &self,
        con: &mut [CPreContact],
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe {
                ffi::mjc_advanceGeomPair(
                    self.model.ptr,
                    self.ptr,
                    g1,
                    g2,
                    margin,
                    con.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (con, g1, g2, margin);
            0
        }
    }

    #[must_use]
    pub fn hfield_subgrid_geom(
        &self,
        g1: i32,
        g2: i32,
        margin: f64,
    ) -> Option<(i32, i32, i32, i32, f64)> {
        #[cfg(has_c_oracle)]
        {
            let (mut rmin, mut rmax, mut cmin, mut cmax, mut zmin) = (0, 0, 0, 0, 0.0);
            let ok = unsafe {
                ffi::mjc_hfieldSubgridGeom(
                    self.model.ptr,
                    self.ptr,
                    g1,
                    g2,
                    margin,
                    &raw mut rmin,
                    &raw mut rmax,
                    &raw mut cmin,
                    &raw mut cmax,
                    &raw mut zmin,
                )
            };
            if ok != 0 {
                Some((rmin, rmax, cmin, cmax, zmin))
            } else {
                None
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (g1, g2, margin);
            None
        }
    }

    #[must_use]
    pub fn hfield_subgrid_elem(
        &self,
        g: i32,
        f: i32,
        e: i32,
        margin: f64,
    ) -> Option<(i32, i32, i32, i32, f64)> {
        #[cfg(has_c_oracle)]
        {
            let (mut rmin, mut rmax, mut cmin, mut cmax, mut zmin) = (0, 0, 0, 0, 0.0);
            let ok = unsafe {
                ffi::mjc_hfieldSubgridElem(
                    self.model.ptr,
                    self.ptr,
                    g,
                    f,
                    e,
                    margin,
                    &raw mut rmin,
                    &raw mut rmax,
                    &raw mut cmin,
                    &raw mut cmax,
                    &raw mut zmin,
                )
            };
            if ok != 0 {
                Some((rmin, rmax, cmin, cmax, zmin))
            } else {
                None
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (g, f, e, margin);
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ray(
        &self,
        pnt: &[f64; 3],
        vec: &[f64; 3],
        geomgroup: Option<&[u8]>,
        flg_static: bool,
        bodyexclude: i32,
        geomid: &mut i32,
        normal: Option<&mut [f64; 3]>,
    ) -> f64 {
        #[cfg(has_c_oracle)]
        {
            unsafe {
                ffi::mj_ray(
                    self.model.ptr,
                    self.ptr,
                    pnt.as_ptr(),
                    vec.as_ptr(),
                    geomgroup.map_or(core::ptr::null(), <[u8]>::as_ptr),
                    u8::from(flg_static),
                    bodyexclude,
                    core::ptr::from_mut(geomid),
                    normal.map_or(core::ptr::null_mut(), |a| a.as_mut_ptr()),
                )
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (pnt, vec, geomgroup, flg_static, bodyexclude, geomid, normal);
            -1.0
        }
    }

    #[allow(clippy::too_many_arguments, clippy::missing_panics_doc)]
    pub fn multi_ray(
        &mut self,
        pnt: &[f64; 3],
        vec: &[f64],
        geomgroup: Option<&[u8]>,
        flg_static: bool,
        bodyexclude: i32,
        geomid: &mut [i32],
        dist: &mut [f64],
        normal: Option<&mut [f64]>,
        nray: usize,
        cutoff: f64,
    ) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_multiRay(
                self.model.ptr,
                self.ptr,
                pnt.as_ptr(),
                vec.as_ptr(),
                geomgroup.map_or(core::ptr::null(), <[u8]>::as_ptr),
                u8::from(flg_static),
                bodyexclude,
                geomid.as_mut_ptr(),
                dist.as_mut_ptr(),
                normal.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                c_int::try_from(nray).expect("nray fits c_int"),
                cutoff,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (
            pnt,
            vec,
            geomgroup,
            flg_static,
            bodyexclude,
            geomid,
            dist,
            normal,
            nray,
            cutoff,
        );
    }

    pub fn ray_hfield(
        &self,
        geomid: i32,
        pnt: &[f64; 3],
        vec: &[f64; 3],
        normal: Option<&mut [f64; 3]>,
    ) -> f64 {
        #[cfg(has_c_oracle)]
        {
            unsafe {
                ffi::mj_rayHfield(
                    self.model.ptr,
                    self.ptr,
                    geomid,
                    pnt.as_ptr(),
                    vec.as_ptr(),
                    normal.map_or(core::ptr::null_mut(), |a| a.as_mut_ptr()),
                )
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (geomid, pnt, vec, normal);
            -1.0
        }
    }

    pub fn ray_mesh(
        &self,
        geomid: i32,
        pnt: &[f64; 3],
        vec: &[f64; 3],
        normal: Option<&mut [f64; 3]>,
    ) -> f64 {
        #[cfg(has_c_oracle)]
        {
            unsafe {
                ffi::mj_rayMesh(
                    self.model.ptr,
                    self.ptr,
                    geomid,
                    pnt.as_ptr(),
                    vec.as_ptr(),
                    normal.map_or(core::ptr::null_mut(), |a| a.as_mut_ptr()),
                )
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (geomid, pnt, vec, normal);
            -1.0
        }
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn ray_flex(
        &self,
        flex_layer: i32,
        flg_vert: bool,
        flg_edge: bool,
        flg_face: bool,
        flg_skin: bool,
        flexid: i32,
        pnt: &[f64; 3],
        vec: &[f64; 3],
        vertid: Option<&mut i32>,
        normal: Option<&mut [f64; 3]>,
    ) -> f64 {
        #[cfg(has_c_oracle)]
        {
            unsafe {
                ffi::mj_rayFlex(
                    self.model.ptr,
                    self.ptr,
                    flex_layer,
                    u8::from(flg_vert),
                    u8::from(flg_edge),
                    u8::from(flg_face),
                    u8::from(flg_skin),
                    flexid,
                    pnt.as_ptr(),
                    vec.as_ptr(),
                    vertid.map_or(core::ptr::null_mut(), core::ptr::from_mut),
                    normal.map_or(core::ptr::null_mut(), |a| a.as_mut_ptr()),
                )
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (
                flex_layer, flg_vert, flg_edge, flg_face, flg_skin, flexid, pnt, vec, vertid,
                normal,
            );
            -1.0
        }
    }

    // ------------------------------ Phase 4 execution & accessors ------------------------------

    pub fn step_skip(&mut self, skipstage: i32, skipsensor: bool) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_stepSkip(self.model.ptr, self.ptr, skipstage, c_int::from(skipsensor));
        }
        #[cfg(not(has_c_oracle))]
        let _ = (skipstage, skipsensor);
    }

    pub fn euler(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_Euler(self.model.ptr, self.ptr);
        }
    }

    pub fn runge_kutta(&mut self, n: i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_RungeKutta(self.model.ptr, self.ptr, n);
        }
        #[cfg(not(has_c_oracle))]
        let _ = n;
    }

    pub fn implicit(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_implicit(self.model.ptr, self.ptr);
        }
    }

    pub fn fwd_constraint(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_fwdConstraint(self.model.ptr, self.ptr);
        }
    }

    pub fn make_constraint(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_makeConstraint(self.model.ptr, self.ptr);
        }
    }

    pub fn project_constraint(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_projectConstraint(self.model.ptr, self.ptr);
        }
    }

    pub fn reference_constraint(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_referenceConstraint(self.model.ptr, self.ptr);
        }
    }

    pub fn constraint_update(&mut self, jar: &[f64], cost: Option<&mut f64>) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_constraintUpdate(
                self.model.ptr,
                self.ptr,
                jar.as_ptr(),
                cost.map_or(core::ptr::null_mut(), core::ptr::from_mut),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jar, cost);
    }

    pub fn jdotv(&mut self, result: &mut [f64]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_Jdotv(self.model.ptr, self.ptr, result.as_mut_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = result;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contact_jacobian(
        &mut self,
        con: &CContact,
        dim: i32,
        jacdifp: &mut [f64],
        jacdifr: Option<&mut [f64]>,
        jac1p: Option<&mut [f64]>,
        jac2p: Option<&mut [f64]>,
        jac1r: Option<&mut [f64]>,
        jac2r: Option<&mut [f64]>,
        chain: Option<&mut [i32]>,
    ) -> usize {
        #[cfg(has_c_oracle)]
        {
            let nv = unsafe {
                ffi::mj_contactJacobian(
                    self.model.ptr,
                    self.ptr,
                    core::ptr::from_ref(con),
                    dim,
                    jacdifp.as_mut_ptr(),
                    jacdifr.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                    jac1p.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                    jac2p.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                    jac1r.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                    jac2r.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                    chain.map_or(core::ptr::null_mut(), <[i32]>::as_mut_ptr),
                )
            };
            usize::try_from(nv).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (
                con, dim, jacdifp, jacdifr, jac1p, jac2p, jac1r, jac2r, chain,
            );
            0
        }
    }

    pub fn island(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_island(self.model.ptr, self.ptr);
        }
    }

    pub fn inverse_skip(&mut self, skipstage: i32, skipsensor: bool) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_inverseSkip(self.model.ptr, self.ptr, skipstage, c_int::from(skipsensor));
        }
        #[cfg(not(has_c_oracle))]
        let _ = (skipstage, skipsensor);
    }

    pub fn inv_position(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_invPosition(self.model.ptr, self.ptr);
        }
    }

    pub fn inv_velocity(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_invVelocity(self.model.ptr, self.ptr);
        }
    }

    pub fn inv_constraint(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_invConstraint(self.model.ptr, self.ptr);
        }
    }

    pub fn compare_fwd_inv(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_compareFwdInv(self.model.ptr, self.ptr);
        }
    }

    pub fn sensor_pos(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_sensorPos(self.model.ptr, self.ptr);
        }
    }

    pub fn sensor_vel(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_sensorVel(self.model.ptr, self.ptr);
        }
    }

    pub fn sensor_acc(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_sensorAcc(self.model.ptr, self.ptr);
        }
    }

    pub fn smooth_vel(&mut self, flg_bias: bool) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_smooth_vel(self.model.ptr, self.ptr, c_int::from(flg_bias));
        }
        #[cfg(not(has_c_oracle))]
        let _ = flg_bias;
    }

    pub fn actuator_vel(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_actuator_vel(self.model.ptr, self.ptr);
        }
    }

    pub fn passive_vel(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_passive_vel(self.model.ptr, self.ptr);
        }
    }

    pub fn rne_vel_dense(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_rne_vel_dense(self.model.ptr, self.ptr);
        }
    }

    #[allow(clippy::missing_panics_doc)]
    pub fn free_bias_vel(&self, jnt: usize, b_out: &mut [f64; 36]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_freeBias_vel(
                self.model.ptr,
                self.ptr,
                c_int::try_from(jnt).expect("jnt"),
                b_out.as_mut_ptr(),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (jnt, b_out);
    }

    #[allow(clippy::missing_panics_doc)]
    pub fn free_mhat(&self, jnt: usize, h: f64, a_out: &mut [f64; 36], flg_discrete: bool) -> bool {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_freeMhat(
                self.model.ptr,
                self.ptr,
                c_int::try_from(jnt).expect("jnt"),
                h,
                a_out.as_mut_ptr(),
                c_int::from(flg_discrete),
            ) != 0
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (jnt, h, a_out, flg_discrete);
            false
        }
    }

    pub fn free_gyro_joints(&mut self, jnts: &mut [i32]) -> usize {
        #[cfg(has_c_oracle)]
        {
            let n = unsafe { ffi::mjd_freeGyroJoints(self.model.ptr, self.ptr, jnts.as_mut_ptr()) };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = jnts;
            0
        }
    }

    pub fn flex_interp_cache_krot(&mut self, k_rot_out: &mut [f64]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_flexInterp_cacheKrot(self.model.ptr, self.ptr, k_rot_out.as_mut_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = k_rot_out;
    }

    pub fn flex_interp_mul(
        &mut self,
        res: &mut [f64],
        vec: &[f64],
        s1: f64,
        s2: f64,
        k_rot_cache: Option<&[f64]>,
    ) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_flexInterp_mul(
                self.model.ptr,
                self.ptr,
                res.as_mut_ptr(),
                vec.as_ptr(),
                s1,
                s2,
                k_rot_cache.map_or(core::ptr::null(), <[f64]>::as_ptr),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (res, vec, s1, s2, k_rot_cache);
    }

    pub fn flex_bend_mul(&mut self, res: &mut [f64], vec: &[f64], s1: f64, s2: f64) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_flexBend_mul(
                self.model.ptr,
                self.ptr,
                res.as_mut_ptr(),
                vec.as_ptr(),
                s1,
                s2,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (res, vec, s1, s2);
    }

    pub fn flex_stretch_mul(&mut self, res: &mut [f64], vec: &[f64], s1: f64, s2: f64) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_flexStretch_mul(
                self.model.ptr,
                self.ptr,
                res.as_mut_ptr(),
                vec.as_ptr(),
                s1,
                s2,
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (res, vec, s1, s2);
    }

    pub fn passive_vel_fd(&mut self, eps: f64) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_passive_velFD(self.model.ptr, self.ptr, eps);
        }
        #[cfg(not(has_c_oracle))]
        let _ = eps;
    }

    pub fn smooth_vel_fd(&mut self, eps: f64) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_smooth_velFD(self.model.ptr, self.ptr, eps);
        }
        #[cfg(not(has_c_oracle))]
        let _ = eps;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn transition_fd(
        &mut self,
        eps: f64,
        flg_centered: bool,
        a: Option<&mut [f64]>,
        b: Option<&mut [f64]>,
        c: Option<&mut [f64]>,
        d: Option<&mut [f64]>,
    ) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_transitionFD(
                self.model.ptr,
                self.ptr,
                eps,
                u8::from(flg_centered),
                a.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                b.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                c.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                d.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (eps, flg_centered, a, b, c, d);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inverse_fd(
        &mut self,
        eps: f64,
        flg_actuation: bool,
        df_dq: Option<&mut [f64]>,
        df_dv: Option<&mut [f64]>,
        df_da: Option<&mut [f64]>,
        ds_dq: Option<&mut [f64]>,
        ds_dv: Option<&mut [f64]>,
        ds_da: Option<&mut [f64]>,
        dm_dq: Option<&mut [f64]>,
    ) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjd_inverseFD(
                self.model.ptr,
                self.ptr,
                eps,
                u8::from(flg_actuation),
                df_dq.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                df_dv.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                df_da.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                ds_dq.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                ds_dv.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                ds_da.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                dm_dq.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (
            eps,
            flg_actuation,
            df_dq,
            df_dv,
            df_da,
            ds_dq,
            ds_dv,
            ds_da,
            dm_dq,
        );
    }

    pub fn eff_shift(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_effShift(self.model.ptr, self.ptr);
        }
    }

    pub fn eff_mul_add(&mut self, res: &mut [f64], vec: &[f64], flg_contact: bool) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_effMulAdd(
                self.model.ptr,
                self.ptr,
                res.as_mut_ptr(),
                vec.as_ptr(),
                c_int::from(flg_contact),
            );
        }
        #[cfg(not(has_c_oracle))]
        let _ = (res, vec, flg_contact);
    }

    pub fn eff_solve(&mut self, x: &mut [f64], b: &[f64]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_effSolve(self.model.ptr, self.ptr, x.as_mut_ptr(), b.as_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = (x, b);
    }

    pub fn eff_prec(&mut self, x: &mut [f64], b: &[f64]) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_effPrec(self.model.ptr, self.ptr, x.as_mut_ptr(), b.as_ptr());
        }
        #[cfg(not(has_c_oracle))]
        let _ = (x, b);
    }

    pub fn eff_lower_cap(&mut self, island: i32, flg_add_m: bool) -> (i32, i32, i32, i32) {
        #[cfg(has_c_oracle)]
        {
            let mut nr1 = 0_i32;
            let mut n_r = 0_i32;
            let mut flg_con_k = 0_i32;
            let cap = unsafe {
                ffi::mj_effLowerCap(
                    self.model.ptr,
                    self.ptr,
                    island,
                    c_int::from(flg_add_m),
                    &raw mut nr1,
                    &raw mut n_r,
                    &raw mut flg_con_k,
                )
            };
            (cap, nr1, n_r, flg_con_k)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (island, flg_add_m);
            (0, 0, 0, 0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eff_lower(
        &mut self,
        island: i32,
        flg_add_m: bool,
        nr1: i32,
        n_r: i32,
        flg_con_k: i32,
        s_rownnz: &mut [i32],
        s_rowadr: &mut [i32],
        s_colind: &mut [i32],
        s_val: &mut [f64],
    ) -> i32 {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mj_effLower(
                self.model.ptr,
                self.ptr,
                island,
                c_int::from(flg_add_m),
                nr1,
                n_r,
                flg_con_k,
                s_rownnz.as_mut_ptr(),
                s_rowadr.as_mut_ptr(),
                s_colind.as_mut_ptr(),
                s_val.as_mut_ptr(),
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (
                island, flg_add_m, nr1, n_r, flg_con_k, s_rownnz, s_rowadr, s_colind, s_val,
            );
            0
        }
    }

    #[allow(clippy::missing_panics_doc)]
    pub fn ipc_count_distinct(&mut self, cand: &[CFlexPair], old: Option<&[CFlexPair]>) -> usize {
        #[cfg(has_c_oracle)]
        {
            let (old_ptr, nold) = old.map_or((core::ptr::null(), 0), |s| {
                (s.as_ptr(), c_int::try_from(s.len()).expect("nold"))
            });
            let n = unsafe {
                ffi::mj_ipcCountDistinct(
                    self.ptr,
                    cand.as_ptr(),
                    c_int::try_from(cand.len()).expect("ncand"),
                    old_ptr,
                    nold,
                )
            };
            usize::try_from(n).unwrap_or(0)
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (cand, old);
            0
        }
    }

    #[must_use]
    pub fn constraint_counts(&self) -> (i32, i32, i32, i32, i32, i32, i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            let d = &*self.ptr;
            (d.ne, d.nf, d.nl, d.nefc, d.nJ, d.nY, d.nA)
        }
        #[cfg(not(has_c_oracle))]
        {
            (0, 0, 0, 0, 0, 0, 0)
        }
    }

    #[must_use]
    pub fn nefc(&self) -> i32 {
        #[cfg(has_c_oracle)]
        unsafe {
            (*self.ptr).nefc
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    #[must_use]
    pub fn nisland(&self) -> i32 {
        #[cfg(has_c_oracle)]
        unsafe {
            (*self.ptr).nisland
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    #[must_use]
    pub fn nidof(&self) -> i32 {
        #[cfg(has_c_oracle)]
        unsafe {
            (*self.ptr).nidof
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    /// Whether the last `mj_effBuild` allocated `efm_fluid` (the metric's fluid drag blocks).
    #[must_use]
    pub fn efm_fluid_allocated(&self) -> bool {
        #[cfg(has_c_oracle)]
        unsafe {
            !(*self.ptr).efm_fluid.is_null()
        }
        #[cfg(not(has_c_oracle))]
        {
            false
        }
    }

    #[must_use]
    pub fn efm_counts(&self) -> (i32, i32, i32, i32, i32, i32, i32, i32) {
        #[cfg(has_c_oracle)]
        unsafe {
            let d = &*self.ptr;
            (
                d.efm_active,
                d.nefmK,
                d.nefmcon,
                d.nefmconK,
                d.nefmT,
                d.nefmA,
                d.nefmdof,
                d.nefmL,
            )
        }
        #[cfg(not(has_c_oracle))]
        {
            (0, 0, 0, 0, 0, 0, 0, 0)
        }
    }

    #[must_use]
    pub fn maxuse_efc(&self) -> i32 {
        #[cfg(has_c_oracle)]
        unsafe {
            (*self.ptr).maxuse_efc
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    #[must_use]
    pub fn solver_niter(&self) -> [i32; 20] {
        #[cfg(has_c_oracle)]
        unsafe {
            (*self.ptr).solver_niter
        }
        #[cfg(not(has_c_oracle))]
        {
            [0; 20]
        }
    }

    #[must_use]
    pub fn solver_nnz(&self) -> [i32; 20] {
        #[cfg(has_c_oracle)]
        unsafe {
            (*self.ptr).solver_nnz
        }
        #[cfg(not(has_c_oracle))]
        {
            [0; 20]
        }
    }

    #[must_use]
    pub fn solver_fwdinv(&self) -> [f64; 2] {
        #[cfg(has_c_oracle)]
        unsafe {
            (*self.ptr).solver_fwdinv
        }
        #[cfg(not(has_c_oracle))]
        {
            [0.0; 2]
        }
    }

    #[must_use]
    pub fn qacc_warmstart(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qacc_warmstart, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_constraint(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_constraint, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn qfrc_inverse(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qfrc_inverse, self.model.c_sizes().nv)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn q_deriv(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).qDeriv, self.model.c_sizes().nD)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn q_deriv_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice_mut((*self.ptr).qDeriv, self.model.c_sizes().nD)
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    #[must_use]
    pub fn efm_c(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            if (*self.ptr).efm_active == 0 {
                &[]
            } else {
                ptr_slice((*self.ptr).efm_c, self.model.c_sizes().nv)
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn sensordata(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).sensordata, self.model.c_sizes().nsensordata)
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_type(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_type, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_id(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_id, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_pos(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_pos, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_margin(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_margin, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_diag_a(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_diagA, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_d(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_D, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_r(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_R, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_vel(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_vel, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_aref(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_aref, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_force(&self) -> &[f64] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_force, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn efc_state(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).efc_state, i64::from((*self.ptr).nefc))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn iefc_state(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            if (*self.ptr).nisland <= 0 {
                &[]
            } else {
                ptr_slice((*self.ptr).iefc_state, i64::from((*self.ptr).nefc))
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn island_nefc(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).island_nefc, i64::from((*self.ptr).nisland))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    #[must_use]
    pub fn island_nv(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        unsafe {
            ptr_slice((*self.ptr).island_nv, i64::from((*self.ptr).nisland))
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }
}

impl Drop for OracleData<'_> {
    fn drop(&mut self) {
        #[cfg(has_c_oracle)]
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is uniquely owned by `OracleData`.
            unsafe { ffi::mj_deleteData(self.ptr) };
        }
    }
}

/// Safe `f64` wrappers around exported C `mju_*` and `mj_*` math, spatial, sparse, and solver kernels.
#[cfg(has_c_oracle)]
#[allow(missing_docs, clippy::missing_panics_doc)]
pub mod c_ops {
    use std::ffi::{CString, c_int, c_void};

    use super::ffi;

    #[inline]
    fn ci(n: usize) -> c_int {
        c_int::try_from(n).expect("dimension fits c_int")
    }

    /// Raw `312`-byte C `mj_defaultOption` buffer (`f64` ABI).
    #[must_use]
    pub fn default_option_bytes() -> [u8; 312] {
        let mut buf = [0_u8; 312];
        // SAFETY: `sizeof(mjOption) == 312` in `f64` mode.
        unsafe { ffi::mj_defaultOption(buf.as_mut_ptr().cast::<c_void>()) };
        buf
    }

    /// Raw `632`-byte C `mj_defaultVisual` buffer.
    #[must_use]
    pub fn default_visual_bytes() -> [u8; 632] {
        let mut buf = [0_u8; 632];
        // SAFETY: `sizeof(mjVisual) == 632`.
        unsafe { ffi::mj_defaultVisual(buf.as_mut_ptr().cast::<c_void>()) };
        buf
    }

    #[must_use]
    pub fn round(x: f64) -> i32 {
        unsafe { ffi::mju_round(x) }
    }

    #[must_use]
    pub fn sum(vec: &[f64]) -> f64 {
        unsafe { ffi::mju_sum(vec.as_ptr(), ci(vec.len())) }
    }

    #[must_use]
    pub fn l1(vec: &[f64]) -> f64 {
        unsafe { ffi::mju_L1(vec.as_ptr(), ci(vec.len())) }
    }

    #[must_use]
    pub fn dot(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        unsafe { ffi::mju_dot(a.as_ptr(), b.as_ptr(), ci(n)) }
    }

    pub fn mul_mat_vec(res: &mut [f64], mat: &[f64], vec: &[f64], nr: usize, nc: usize) {
        assert!(res.len() >= nr && mat.len() >= nr * nc && vec.len() >= nc);
        unsafe { ffi::mju_mulMatVec(res.as_mut_ptr(), mat.as_ptr(), vec.as_ptr(), ci(nr), ci(nc)) };
    }

    pub fn mul_mat_t_vec(res: &mut [f64], mat: &[f64], vec: &[f64], nr: usize, nc: usize) {
        assert!(res.len() >= nc && mat.len() >= nr * nc && vec.len() >= nr);
        unsafe {
            ffi::mju_mulMatTVec(res.as_mut_ptr(), mat.as_ptr(), vec.as_ptr(), ci(nr), ci(nc));
        }
    }

    pub fn mul_mat_mat(
        res: &mut [f64],
        mat1: &[f64],
        mat2: &[f64],
        r1: usize,
        c1: usize,
        c2: usize,
    ) {
        assert!(res.len() >= r1 * c2 && mat1.len() >= r1 * c1 && mat2.len() >= c1 * c2);
        unsafe {
            ffi::mju_mulMatMat(
                res.as_mut_ptr(),
                mat1.as_ptr(),
                mat2.as_ptr(),
                ci(r1),
                ci(c1),
                ci(c2),
            );
        }
    }

    pub fn sqr_mat_td(res: &mut [f64], mat: &[f64], diag: Option<&[f64]>, nr: usize, nc: usize) {
        assert!(res.len() >= nc * nc && mat.len() >= nr * nc);
        if let Some(d) = diag {
            assert!(d.len() >= nr);
        }
        unsafe {
            ffi::mju_sqrMatTD(
                res.as_mut_ptr(),
                mat.as_ptr(),
                diag.map_or(core::ptr::null(), <[f64]>::as_ptr),
                ci(nr),
                ci(nc),
            );
        }
    }

    // Spatial
    #[must_use]
    pub fn rot_vec_quat(vec: &[f64; 3], quat: &[f64; 4]) -> [f64; 3] {
        let mut res = [0.0; 3];
        unsafe { ffi::mju_rotVecQuat(res.as_mut_ptr(), vec.as_ptr(), quat.as_ptr()) };
        res
    }

    #[must_use]
    pub fn mul_quat(qa: &[f64; 4], qb: &[f64; 4]) -> [f64; 4] {
        let mut res = [0.0; 4];
        unsafe { ffi::mju_mulQuat(res.as_mut_ptr(), qa.as_ptr(), qb.as_ptr()) };
        res
    }

    #[must_use]
    pub fn mul_quat_axis(quat: &[f64; 4], axis: &[f64; 3]) -> [f64; 4] {
        let mut res = [0.0; 4];
        unsafe { ffi::mju_mulQuatAxis(res.as_mut_ptr(), quat.as_ptr(), axis.as_ptr()) };
        res
    }

    #[must_use]
    pub fn quat_2_vel(quat: &[f64; 4], dt: f64) -> [f64; 3] {
        let mut res = [0.0; 3];
        unsafe { ffi::mju_quat2Vel(res.as_mut_ptr(), quat.as_ptr(), dt) };
        res
    }

    #[must_use]
    pub fn sub_quat(qa: &[f64; 4], qb: &[f64; 4]) -> [f64; 3] {
        let mut res = [0.0; 3];
        unsafe { ffi::mju_subQuat(res.as_mut_ptr(), qa.as_ptr(), qb.as_ptr()) };
        res
    }

    #[must_use]
    pub fn quat_2_mat(quat: &[f64; 4]) -> [f64; 9] {
        let mut res = [0.0; 9];
        unsafe { ffi::mju_quat2Mat(res.as_mut_ptr(), quat.as_ptr()) };
        res
    }

    #[must_use]
    pub fn mat_2_quat(mat: &[f64; 9]) -> [f64; 4] {
        let mut res = [0.0; 4];
        unsafe { ffi::mju_mat2Quat(res.as_mut_ptr(), mat.as_ptr()) };
        res
    }

    #[must_use]
    pub fn deriv_quat(quat: &[f64; 4], vel: &[f64; 3]) -> [f64; 4] {
        let mut res = [0.0; 4];
        unsafe { ffi::mju_derivQuat(res.as_mut_ptr(), quat.as_ptr(), vel.as_ptr()) };
        res
    }

    #[must_use]
    pub fn deriv_expmap(expmap: &[f64; 3], vel: &[f64; 3]) -> [f64; 3] {
        let mut res = [0.0; 3];
        unsafe { ffi::mju_derivExpmap(res.as_mut_ptr(), expmap.as_ptr(), vel.as_ptr()) };
        res
    }

    pub fn quat_integrate(quat: &mut [f64; 4], vel: &[f64; 3], scale: f64) {
        unsafe { ffi::mju_quatIntegrate(quat.as_mut_ptr(), vel.as_ptr(), scale) };
    }

    #[must_use]
    pub fn quat_z_2_vec(vec: &[f64; 3]) -> [f64; 4] {
        let mut res = [0.0; 4];
        unsafe { ffi::mju_quatZ2Vec(res.as_mut_ptr(), vec.as_ptr()) };
        res
    }

    pub fn eig3(
        eigval: &mut [f64; 3],
        eigvec: &mut [f64; 9],
        quat: &mut [f64; 4],
        mat: &[f64; 9],
    ) -> i32 {
        unsafe {
            ffi::mju_eig3(
                eigval.as_mut_ptr(),
                eigvec.as_mut_ptr(),
                quat.as_mut_ptr(),
                mat.as_ptr(),
            )
        }
    }

    pub fn mat_2_rot(quat: &mut [f64; 4], mat: &[f64; 9]) -> i32 {
        unsafe { ffi::mju_mat2Rot(quat.as_mut_ptr(), mat.as_ptr()) }
    }

    #[must_use]
    pub fn euler_2_quat(euler: &[f64; 3], seq: &str) -> [f64; 4] {
        assert_eq!(seq.len(), 3);
        let c_seq = CString::new(seq).expect("valid seq");
        let mut quat = [0.0; 4];
        unsafe { ffi::mju_euler2Quat(quat.as_mut_ptr(), euler.as_ptr(), c_seq.as_ptr()) };
        quat
    }

    #[must_use]
    pub fn mul_pose(
        pos1: &[f64; 3],
        quat1: &[f64; 4],
        pos2: &[f64; 3],
        quat2: &[f64; 4],
    ) -> ([f64; 3], [f64; 4]) {
        let mut p = [0.0; 3];
        let mut q = [0.0; 4];
        unsafe {
            ffi::mju_mulPose(
                p.as_mut_ptr(),
                q.as_mut_ptr(),
                pos1.as_ptr(),
                quat1.as_ptr(),
                pos2.as_ptr(),
                quat2.as_ptr(),
            );
        }
        (p, q)
    }

    #[must_use]
    pub fn neg_pose(pos: &[f64; 3], quat: &[f64; 4]) -> ([f64; 3], [f64; 4]) {
        let mut p = [0.0; 3];
        let mut q = [0.0; 4];
        unsafe { ffi::mju_negPose(p.as_mut_ptr(), q.as_mut_ptr(), pos.as_ptr(), quat.as_ptr()) };
        (p, q)
    }

    #[must_use]
    pub fn trn_vec_pose(pos: &[f64; 3], quat: &[f64; 4], vec: &[f64; 3]) -> [f64; 3] {
        let mut res = [0.0; 3];
        unsafe { ffi::mju_trnVecPose(res.as_mut_ptr(), pos.as_ptr(), quat.as_ptr(), vec.as_ptr()) };
        res
    }

    #[must_use]
    pub fn cross_motion(vel: &[f64; 6], v: &[f64; 6]) -> [f64; 6] {
        let mut res = [0.0; 6];
        unsafe { ffi::mju_crossMotion(res.as_mut_ptr(), vel.as_ptr(), v.as_ptr()) };
        res
    }

    #[must_use]
    pub fn cross_force(vel: &[f64; 6], f: &[f64; 6]) -> [f64; 6] {
        let mut res = [0.0; 6];
        unsafe { ffi::mju_crossForce(res.as_mut_ptr(), vel.as_ptr(), f.as_ptr()) };
        res
    }

    #[must_use]
    pub fn mul_inert_vec(inert: &[f64; 10], vec: &[f64; 6]) -> [f64; 6] {
        let mut res = [0.0; 6];
        unsafe { ffi::mju_mulInertVec(res.as_mut_ptr(), inert.as_ptr(), vec.as_ptr()) };
        res
    }

    #[must_use]
    pub fn transform_spatial(
        vec: &[f64; 6],
        flg_force: bool,
        newpos: &[f64; 3],
        oldpos: &[f64; 3],
        rot_new2old: Option<&[f64; 9]>,
    ) -> [f64; 6] {
        let mut res = [0.0; 6];
        unsafe {
            ffi::mju_transformSpatial(
                res.as_mut_ptr(),
                vec.as_ptr(),
                c_int::from(flg_force),
                newpos.as_ptr(),
                oldpos.as_ptr(),
                rot_new2old.map_or(core::ptr::null(), |m| m.as_ptr()),
            );
        }
        res
    }

    pub fn make_frame(frame: &mut [f64; 9]) {
        unsafe { ffi::mju_makeFrame(frame.as_mut_ptr()) };
    }

    // Sparse
    pub fn dense2sparse(
        res: &mut [f64],
        mat: &[f64],
        nr: usize,
        nc: usize,
        rownnz: &mut [i32],
        rowadr: &mut [i32],
        colind: &mut [i32],
    ) -> i32 {
        let cap = res.len().min(colind.len());
        unsafe {
            ffi::mju_dense2sparse(
                res.as_mut_ptr(),
                mat.as_ptr(),
                ci(nr),
                ci(nc),
                rownnz.as_mut_ptr(),
                rowadr.as_mut_ptr(),
                colind.as_mut_ptr(),
                ci(cap),
            )
        }
    }

    pub fn sparse2dense(
        res: &mut [f64],
        mat: &[f64],
        nr: usize,
        nc: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
    ) {
        unsafe {
            ffi::mju_sparse2dense(
                res.as_mut_ptr(),
                mat.as_ptr(),
                ci(nr),
                ci(nc),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
            );
        }
    }

    pub fn sym2dense(
        res: &mut [f64],
        mat: &[f64],
        n: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
    ) {
        unsafe {
            ffi::mju_sym2dense(
                res.as_mut_ptr(),
                mat.as_ptr(),
                ci(n),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mul_mat_vec_sparse(
        res: &mut [f64],
        mat: &[f64],
        vec: &[f64],
        nr: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
        rowsuper: Option<&[i32]>,
    ) {
        unsafe {
            ffi::mju_mulMatVecSparse(
                res.as_mut_ptr(),
                mat.as_ptr(),
                vec.as_ptr(),
                ci(nr),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                rowsuper.map_or(core::ptr::null(), <[i32]>::as_ptr),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mul_mat_t_vec_sparse(
        res: &mut [f64],
        mat: &[f64],
        vec: &[f64],
        nr: usize,
        nc: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
    ) {
        unsafe {
            ffi::mju_mulMatTVecSparse(
                res.as_mut_ptr(),
                mat.as_ptr(),
                vec.as_ptr(),
                ci(nr),
                ci(nc),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
            );
        }
    }

    pub fn mul_sym_vec_sparse(
        res: &mut [f64],
        mat: &[f64],
        vec: &[f64],
        n: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
    ) {
        unsafe {
            ffi::mju_mulSymVecSparse(
                res.as_mut_ptr(),
                mat.as_ptr(),
                vec.as_ptr(),
                ci(n),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
            );
        }
    }

    pub fn super_sparse(
        nr: usize,
        rowsuper: &mut [i32],
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
    ) {
        unsafe {
            ffi::mju_superSparse(
                ci(nr),
                rowsuper.as_mut_ptr(),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn transpose_sparse(
        res: Option<&mut [f64]>,
        mat: &[f64],
        nr: usize,
        nc: usize,
        res_rownnz: Option<&mut [i32]>,
        res_rowadr: &mut [i32],
        res_colind: &mut [i32],
        res_rowsuper: Option<&mut [i32]>,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
        rowsuper: Option<&[i32]>,
    ) {
        unsafe {
            ffi::mju_transposeSparse(
                res.map_or(core::ptr::null_mut(), <[f64]>::as_mut_ptr),
                mat.as_ptr(),
                ci(nr),
                ci(nc),
                res_rownnz.map_or(core::ptr::null_mut(), <[i32]>::as_mut_ptr),
                res_rowadr.as_mut_ptr(),
                res_colind.as_mut_ptr(),
                res_rowsuper.map_or(core::ptr::null_mut(), <[i32]>::as_mut_ptr),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                rowsuper.map_or(core::ptr::null(), <[i32]>::as_ptr),
            );
        }
    }

    // Solvers
    pub fn chol_factor(mat: &mut [f64], n: usize, mindiag: f64) -> i32 {
        unsafe { ffi::mju_cholFactor(mat.as_mut_ptr(), ci(n), mindiag) }
    }

    pub fn chol_solve(res: &mut [f64], mat: &[f64], vec: &[f64], n: usize) {
        unsafe { ffi::mju_cholSolve(res.as_mut_ptr(), mat.as_ptr(), vec.as_ptr(), ci(n)) };
    }

    pub fn chol_update(mat: &mut [f64], x: &mut [f64], n: usize, flg_plus: bool) -> i32 {
        unsafe {
            ffi::mju_cholUpdate(
                mat.as_mut_ptr(),
                x.as_mut_ptr(),
                ci(n),
                c_int::from(flg_plus),
            )
        }
    }

    pub fn chol_factor_band(
        mat: &mut [f64],
        ntotal: usize,
        nband: usize,
        ndense: usize,
        diagadd: f64,
        diagmul: f64,
    ) -> f64 {
        unsafe {
            ffi::mju_cholFactorBand(
                mat.as_mut_ptr(),
                ci(ntotal),
                ci(nband),
                ci(ndense),
                diagadd,
                diagmul,
            )
        }
    }

    pub fn chol_solve_band(
        res: &mut [f64],
        mat: &[f64],
        vec: &[f64],
        ntotal: usize,
        nband: usize,
        ndense: usize,
    ) {
        unsafe {
            ffi::mju_cholSolveBand(
                res.as_mut_ptr(),
                mat.as_ptr(),
                vec.as_ptr(),
                ci(ntotal),
                ci(nband),
                ci(ndense),
            );
        }
    }

    pub fn band2dense(
        res: &mut [f64],
        mat: &[f64],
        ntotal: usize,
        nband: usize,
        ndense: usize,
        flg_sym: bool,
    ) {
        unsafe {
            ffi::mju_band2Dense(
                res.as_mut_ptr(),
                mat.as_ptr(),
                ci(ntotal),
                ci(nband),
                ci(ndense),
                u8::from(flg_sym),
            );
        }
    }

    pub fn dense2band(res: &mut [f64], mat: &[f64], ntotal: usize, nband: usize, ndense: usize) {
        unsafe {
            ffi::mju_dense2Band(
                res.as_mut_ptr(),
                mat.as_ptr(),
                ci(ntotal),
                ci(nband),
                ci(ndense),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn band_mul_mat_vec(
        res: &mut [f64],
        mat: &[f64],
        vec: &[f64],
        ntotal: usize,
        nband: usize,
        ndense: usize,
        nvec: usize,
        flg_sym: bool,
    ) {
        unsafe {
            ffi::mju_bandMulMatVec(
                res.as_mut_ptr(),
                mat.as_ptr(),
                vec.as_ptr(),
                ci(ntotal),
                ci(nband),
                ci(ndense),
                ci(nvec),
                u8::from(flg_sym),
            );
        }
    }

    pub fn factor_lu(a: &mut [f64], n: usize, pivot: &mut [i32]) -> bool {
        unsafe { ffi::mju_factorLU(a.as_mut_ptr(), ci(n), pivot.as_mut_ptr()) != 0 }
    }

    pub fn solve_lu(x: &mut [f64], lu: &[f64], b: &[f64], pivot: &[i32], n: usize) {
        unsafe {
            ffi::mju_solveLU(
                x.as_mut_ptr(),
                lu.as_ptr(),
                b.as_ptr(),
                pivot.as_ptr(),
                ci(n),
            );
        }
    }

    pub fn factor_lu6(a: &mut [f64; 36], pivot: &mut [i32; 6]) -> bool {
        unsafe { ffi::mju_factorLU6(a.as_mut_ptr(), pivot.as_mut_ptr()) != 0 }
    }

    #[must_use]
    pub fn solve_lu6(lu: &[f64; 36], b: &[f64; 6], pivot: &[i32; 6]) -> [f64; 6] {
        let mut x = [0.0; 6];
        unsafe { ffi::mju_solveLU6(x.as_mut_ptr(), lu.as_ptr(), b.as_ptr(), pivot.as_ptr()) };
        x
    }

    pub fn chol_factor_sparse(
        mat: &mut [f64],
        n: usize,
        mindiag: f64,
        rownnz: &mut [i32],
        rowadr: &[i32],
        colind: &mut [i32],
    ) -> i32 {
        unsafe {
            ffi::mju_cholFactorSparse(
                mat.as_mut_ptr(),
                ci(n),
                mindiag,
                rownnz.as_mut_ptr(),
                rowadr.as_ptr(),
                colind.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        }
    }

    pub fn chol_solve_sparse(
        res: &mut [f64],
        mat: &[f64],
        vec: &[f64],
        n: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
    ) {
        unsafe {
            ffi::mju_cholSolveSparse(
                res.as_mut_ptr(),
                mat.as_ptr(),
                vec.as_ptr(),
                ci(n),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn chol_update_sparse(
        mat: &mut [f64],
        x: &[f64],
        n: usize,
        flg_plus: bool,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
        x_nnz: usize,
        x_ind: &[i32],
        scratch: &mut [f64],
    ) -> i32 {
        unsafe {
            ffi::mju_cholUpdateSparse(
                mat.as_mut_ptr(),
                x.as_ptr(),
                ci(n),
                c_int::from(flg_plus),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                ci(x_nnz),
                x_ind.as_ptr(),
                scratch.as_mut_ptr(),
            )
        }
    }

    pub fn factor_i(
        mat: &mut [f64],
        diaginv: &mut [f64],
        nv: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
        index: Option<&[i32]>,
    ) -> i32 {
        unsafe {
            ffi::mj_factorI(
                mat.as_mut_ptr(),
                diaginv.as_mut_ptr(),
                ci(nv),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                index.map_or(core::ptr::null(), <[i32]>::as_ptr),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_ld(
        x: &mut [f64],
        q_ld: &[f64],
        q_ldiag_inv: &[f64],
        nv: usize,
        n: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
        index: Option<&[i32]>,
    ) {
        unsafe {
            ffi::mj_solveLD(
                x.as_mut_ptr(),
                q_ld.as_ptr(),
                q_ldiag_inv.as_ptr(),
                ci(nv),
                ci(n),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                index.map_or(core::ptr::null(), <[i32]>::as_ptr),
            );
        }
    }

    pub fn qcqp2(res: &mut [f64; 2], a: &[f64; 4], b: &[f64; 2], d: &[f64; 2], r: f64) -> bool {
        unsafe { ffi::mju_QCQP2(res.as_mut_ptr(), a.as_ptr(), b.as_ptr(), d.as_ptr(), r) != 0 }
    }

    pub fn qcqp3(res: &mut [f64; 3], a: &[f64; 9], b: &[f64; 3], d: &[f64; 3], r: f64) -> bool {
        unsafe { ffi::mju_QCQP3(res.as_mut_ptr(), a.as_ptr(), b.as_ptr(), d.as_ptr(), r) != 0 }
    }

    #[allow(clippy::many_single_char_names)]
    pub fn qcqp(res: &mut [f64], a: &[f64], b: &[f64], d: &[f64], r: f64, n: usize) -> bool {
        unsafe {
            ffi::mju_QCQP(
                res.as_mut_ptr(),
                a.as_ptr(),
                b.as_ptr(),
                d.as_ptr(),
                r,
                ci(n),
            ) != 0
        }
    }

    #[must_use]
    pub fn sleep_cycle(tree_asleep: &[i32], start: i32) -> i32 {
        unsafe { ffi::mj_sleepCycle(tree_asleep.as_ptr(), ci(tree_asleep.len()), start) }
    }

    pub fn wake_island(tree_asleep: &mut [i32], tree: i32, wakeval: i32, time: f64) -> i32 {
        unsafe {
            ffi::mj_wakeIsland(
                tree_asleep.as_mut_ptr(),
                ci(tree_asleep.len()),
                tree,
                wakeval,
                core::ptr::null(),
                time,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collide_obb(
        aabb1: &[f64; 6],
        aabb2: &[f64; 6],
        xpos1: &[f64; 3],
        xmat1: &[f64; 9],
        xpos2: &[f64; 3],
        xmat2: &[f64; 9],
        margin: f64,
        product: &mut [f64; 36],
        offset: &mut [f64; 12],
        initialize: &mut bool,
    ) -> bool {
        let mut init_u8 = u8::from(*initialize);
        let hit = unsafe {
            ffi::mj_collideOBB(
                aabb1.as_ptr(),
                aabb2.as_ptr(),
                xpos1.as_ptr(),
                xmat1.as_ptr(),
                xpos2.as_ptr(),
                xmat2.as_ptr(),
                margin,
                product.as_mut_ptr(),
                offset.as_mut_ptr(),
                &raw mut init_u8,
            ) != 0
        };
        *initialize = init_u8 != 0;
        hit
    }

    #[allow(clippy::many_single_char_names)]
    pub fn pt_tri(
        p: &[f64; 3],
        a: &[f64; 3],
        b: &[f64; 3],
        c: &[f64; 3],
        cp: &mut [f64; 3],
        w: &mut [f64; 3],
    ) -> f64 {
        unsafe {
            ffi::mjc_PtTri(
                p.as_ptr(),
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                cp.as_mut_ptr(),
                w.as_mut_ptr(),
            )
        }
    }

    pub fn seg_seg(
        p1: &[f64; 3],
        p2: &[f64; 3],
        q1: &[f64; 3],
        q2: &[f64; 3],
        cp1: &mut [f64; 3],
        cp2: &mut [f64; 3],
        st: &mut [f64; 2],
    ) -> f64 {
        unsafe {
            ffi::mjc_SegSeg(
                p1.as_ptr(),
                p2.as_ptr(),
                q1.as_ptr(),
                q2.as_ptr(),
                cp1.as_mut_ptr(),
                cp2.as_mut_ptr(),
                st.as_mut_ptr(),
            )
        }
    }

    #[must_use]
    pub fn geom_supported(geom_type: i32) -> bool {
        unsafe { ffi::mjc_GeomSupported(geom_type) != 0 }
    }

    pub fn ray_geom(
        pos: &[f64; 3],
        mat: &[f64; 9],
        size: &[f64; 3],
        pnt: &[f64; 3],
        vec: &[f64; 3],
        geomtype: i32,
        normal: Option<&mut [f64; 3]>,
    ) -> f64 {
        unsafe {
            ffi::mju_rayGeom(
                pos.as_ptr(),
                mat.as_ptr(),
                size.as_ptr(),
                pnt.as_ptr(),
                vec.as_ptr(),
                geomtype,
                normal.map_or(core::ptr::null_mut(), |a| a.as_mut_ptr()),
            )
        }
    }

    pub fn ray_triangle(
        v: &[[f64; 3]; 3],
        lpnt: &[f64; 3],
        lvec: &[f64; 3],
        b0: &[f64; 3],
        b1: &[f64; 3],
        normal: Option<&mut [f64; 3]>,
    ) -> f64 {
        unsafe {
            ffi::mju_rayTriangle(
                v.as_ptr(),
                lpnt.as_ptr(),
                lvec.as_ptr(),
                b0.as_ptr(),
                b1.as_ptr(),
                normal.map_or(core::ptr::null_mut(), |a| a.as_mut_ptr()),
            )
        }
    }

    pub fn ray_skin(
        nface: usize,
        nvert: usize,
        face: &[i32],
        vert: &[f32],
        pnt: &[f64; 3],
        vec: &[f64; 3],
        vertid: Option<&mut i32>,
    ) -> f64 {
        unsafe {
            ffi::mju_raySkin(
                ci(nface),
                ci(nvert),
                face.as_ptr(),
                vert.as_ptr(),
                pnt.as_ptr(),
                vec.as_ptr(),
                vertid.map_or(core::ptr::null_mut(), core::ptr::from_mut),
            )
        }
    }

    pub fn dsu_merge(parent: &mut [i32], tree1: i32, tree2: i32) {
        unsafe { ffi::mj_dsuMerge(parent.as_mut_ptr(), tree1, tree2) };
    }

    pub fn dsu_root(parent: &mut [i32], tree: usize) -> usize {
        let r = unsafe { ffi::mj_dsuRoot(parent.as_mut_ptr(), ci(tree)) };
        usize::try_from(r).unwrap_or(0)
    }

    pub fn dsu_assign(
        island: &mut [i32],
        parent: &mut [i32],
        tree_dofnum: &[i32],
        ntree: usize,
        nidof: &mut usize,
    ) -> usize {
        let mut c_nidof = 0_i32;
        let n = unsafe {
            ffi::mj_dsuAssign(
                island.as_mut_ptr(),
                parent.as_mut_ptr(),
                tree_dofnum.as_ptr(),
                ci(ntree),
                core::ptr::from_mut(&mut c_nidof),
            )
        };
        *nidof = usize::try_from(c_nidof).unwrap_or(0);
        usize::try_from(n).unwrap_or(0)
    }

    pub fn flood_fill(
        island: &mut [i32],
        nr: usize,
        rownnz: &[i32],
        rowadr: &[i32],
        colind: &[i32],
        stack: &mut [i32],
    ) -> usize {
        let n = unsafe {
            ffi::mj_floodFill(
                island.as_mut_ptr(),
                ci(nr),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                stack.as_mut_ptr(),
            )
        };
        usize::try_from(n).unwrap_or(0)
    }

    pub fn sub_quat_deriv(
        qa: &[f64; 4],
        qb: &[f64; 4],
        da: Option<&mut [f64; 9]>,
        db: Option<&mut [f64; 9]>,
    ) {
        unsafe {
            ffi::mjd_subQuat(
                qa.as_ptr(),
                qb.as_ptr(),
                da.map_or(core::ptr::null_mut(), |a| a.as_mut_ptr()),
                db.map_or(core::ptr::null_mut(), |b| b.as_mut_ptr()),
            );
        }
    }

    pub fn quat_integrate_deriv(
        vel: &[f64; 3],
        scale: f64,
        dquat: &mut [f64; 9],
        dvel: &mut [f64; 9],
        dscale: &mut [f64; 3],
    ) {
        unsafe {
            ffi::mjd_quatIntegrate(
                vel.as_ptr(),
                scale,
                dquat.as_mut_ptr(),
                dvel.as_mut_ptr(),
                dscale.as_mut_ptr(),
            );
        }
    }
}

#[cfg(has_c_oracle)]
fn read_c_err_buf(buf: &[u8]) -> String {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..nul_pos]).into_owned()
}

#[cfg(all(test, has_c_oracle))]
mod tests {
    use mujoco_types::StateSpec;

    use super::{OracleModel, c_ops};

    #[test]
    fn mjdata_layout_and_phase2_symbols_align_with_c_oracle() {
        let xml = r#"
        <mujoco>
          <option><flag energy="enable"/></option>
          <worldbody>
            <body name="b1" pos="0 0 1">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="2.0"/>
              <site name="s1" pos="0.1 0 0"/>
            </body>
            <body name="b2" pos="0.5 0 1">
              <joint name="h1" type="hinge" axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.05" mass="1.5"/>
              <site name="s2" pos="0 0 -0.4"/>
            </body>
          </worldbody>
          <tendon>
            <spatial name="t1">
              <site site="s1"/>
              <site site="s2"/>
            </spatial>
          </tendon>
          <actuator>
            <motor joint="h1" gear="3.0"/>
          </actuator>
        </mujoco>
        "#;
        let mut model = OracleModel::from_xml(xml).expect("compile xml");
        model.set_const().expect("setConst");
        let mut data = model.make_data().expect("makeData");

        unsafe {
            let raw = &*data.ptr;
            assert!(!raw.buffer.is_null());
            let buf_start = raw.buffer as usize;
            let buf_end = buf_start + usize::try_from(raw.nbuffer).expect("nbuffer > 0");
            let qpos_addr = raw.qpos as usize;
            let cfrc_ext_addr = raw.cfrc_ext as usize;
            assert_eq!(qpos_addr, buf_start, "qpos is first buffer pointer");
            assert!(
                cfrc_ext_addr >= buf_start && cfrc_ext_addr < buf_end,
                "cfrc_ext lies inside d->buffer"
            );
        }

        data.set_state(StateSpec::TIME, &[1.25]).expect("set TIME");
        assert_eq!(data.time().to_bits(), 1.25_f64.to_bits());
        data.qvel_mut()[0] = 0.4;
        data.ctrl_mut()[0] = -0.7;
        data.fwd_position();
        data.fwd_velocity();
        data.fwd_actuation();
        data.fwd_acceleration();
        data.energy_pos();
        data.energy_vel();
        data.rne_post_constraint();

        assert_eq!(data.xpos().len(), 3 * 3);
        assert_eq!(data.ten_length().len(), 1);
        assert!(data.energy()[1] > 0.0);
        assert_eq!(c_ops::sleep_cycle(&[1, 0], 0), 0);
    }
}

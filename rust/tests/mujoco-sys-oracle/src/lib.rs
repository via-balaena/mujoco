//! Safe RAII test-only wrapper around the in-tree C MuJoCo 4.1+ oracle (`build/lib/libmujoco`).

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

#[cfg(has_c_oracle)]
pub(crate) mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C)]
    pub struct mjSpec {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct mjModel {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct mjData {
        _private: [u8; 0],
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
        pub fn mj_resetDataKeyframe(m: *const mjModel, d: *mut mjData, key: c_int);

        pub fn mj_forward(m: *const mjModel, d: *mut mjData);
        pub fn mj_step(m: *const mjModel, d: *mut mjData);
        pub fn mj_step1(m: *const mjModel, d: *mut mjData);
        pub fn mj_step2(m: *const mjModel, d: *mut mjData);
        pub fn mj_inverse(m: *const mjModel, d: *mut mjData);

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
    ptr: *mut ffi::mjModel,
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
}

#[cfg(has_c_oracle)]
fn read_c_err_buf(buf: &[u8]) -> String {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..nul_pos]).into_owned()
}

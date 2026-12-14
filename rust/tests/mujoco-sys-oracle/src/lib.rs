//! Safe RAII test-only wrapper around the in-tree C MuJoCo 4.1+ oracle (`build/lib/libmujoco`).

use core::fmt;
#[cfg(has_c_oracle)]
use std::ffi::{CStr, CString, c_char, c_int, c_void};

use mujoco_types::StateSpec;

/// Errors returned by the in-process C MuJoCo oracle wrapper.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OracleError {
    /// `build/lib/libmujoco` was not found at build time (run `cmake -B build && cmake --build build`).
    LibraryNotBuilt,
    /// Input XML or identifier contained an interior NUL byte.
    InteriorNul,
    /// `mj_parseXMLString` or `mj_compile` rejected the input document.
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
mod ffi {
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

        pub fn mj_parseXMLString(
            xml: *const c_char,
            vfs: *const mjVFS,
            error: *mut c_char,
            error_sz: c_int,
        ) -> *mut mjSpec;
        pub fn mj_compile(s: *mut mjSpec, vfs: *const mjVFS) -> *mut mjModel;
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
            unsafe { ffi::mj_deleteSpec(spec) };
            if model.is_null() {
                return Err(OracleError::CompileFailed(
                    "mj_compile returned NULL".to_owned(),
                ));
            }
            Ok(Self { ptr: model })
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = xml;
            Err(OracleError::LibraryNotBuilt)
        }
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

#[cfg(has_c_oracle)]
fn read_c_err_buf(buf: &[u8]) -> String {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..nul_pos]).into_owned()
}

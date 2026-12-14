//! Safe test-only RAII wrapper around C MuJoCo 4.1.1's batched simulator (`include/mujoco/mjbatch.h`).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

#[cfg(has_c_oracle)]
use std::ffi::{CStr, CString, c_char, c_int, c_void};

use mujoco_types::StateSpec;

use crate::{OracleError, OracleModel};

#[cfg(has_c_oracle)]
mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    use crate::ffi::mjModel;

    #[repr(C)]
    pub struct mjBatch {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct mjBatchConfig {
        pub nthread: c_int,
        pub persistent: u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct mjBatchRecord {
        pub field: *const c_char,
        pub spec: c_int,
        pub buf: *mut c_void,
    }

    unsafe extern "C" {
        pub fn mjb_makeBatch(
            m: *const mjModel,
            nsim: c_int,
            config: *const mjBatchConfig,
            error: *mut c_char,
            error_sz: c_int,
        ) -> *mut mjBatch;
        pub fn mjb_deleteBatch(b: *mut mjBatch);
        pub fn mjb_nsim(b: *const mjBatch) -> c_int;
        pub fn mjb_nthread(b: *const mjBatch) -> c_int;
        pub fn mjb_persistent(b: *const mjBatch) -> c_int;
        pub fn mjb_nstate(b: *const mjBatch) -> c_int;
        pub fn mjb_state(b: *mut mjBatch) -> *mut f64;
        pub fn mjb_status(b: *const mjBatch) -> *const c_int;
        pub fn mjb_error(b: *const mjBatch, sim: c_int) -> *const c_char;
        pub fn mjb_output(
            b: *mut mjBatch,
            name: *const c_char,
            size: *mut c_int,
            elemsize: *mut c_int,
        ) -> *mut c_void;
        pub fn mjb_expand(
            b: *mut mjBatch,
            name: *const c_char,
            size: *mut c_int,
            elemsize: *mut c_int,
        ) -> *mut c_void;
        pub fn mjb_expanded(
            b: *mut mjBatch,
            name: *const c_char,
            size: *mut c_int,
            elemsize: *mut c_int,
        ) -> *const c_void;
        pub fn mjb_step(
            b: *mut mjBatch,
            ids: *const c_int,
            nid: c_int,
            nstep: c_int,
            stage: c_int,
        ) -> c_int;
        pub fn mjb_forward(b: *mut mjBatch, ids: *const c_int, nid: c_int, stage: c_int) -> c_int;
        pub fn mjb_reset(
            b: *mut mjBatch,
            ids: *const c_int,
            nid: c_int,
            key: *const c_int,
            stage: c_int,
        ) -> c_int;
        pub fn mjb_setConst(b: *mut mjBatch, ids: *const c_int, nid: c_int) -> c_int;
        pub fn mjb_rollout(
            b: *mut mjBatch,
            ids: *const c_int,
            nid: c_int,
            nstep: c_int,
            control: *const f64,
            control_spec: c_int,
            record: *const mjBatchRecord,
            nrecord: c_int,
        ) -> c_int;
    }
}

/// Safe RAII wrapper around C MuJoCo 4.1.1's `mjBatch`.
pub struct OracleBatch {
    #[cfg(has_c_oracle)]
    ptr: *mut ffi::mjBatch,
    #[cfg(not(has_c_oracle))]
    _unbuilt: (),
}

impl OracleBatch {
    /// Allocate a C `mjBatch` of `nsim` simulations of `model`.
    ///
    /// # Errors
    /// Returns [`OracleError`] if `libmujoco` is unbuilt or `mjb_makeBatch` rejects the request.
    pub fn new(
        model: &OracleModel,
        nsim: usize,
        nthread: i32,
        persistent: bool,
    ) -> Result<Self, OracleError> {
        #[cfg(has_c_oracle)]
        {
            let cfg = ffi::mjBatchConfig {
                nthread,
                persistent: u8::from(persistent),
            };
            let mut err_buf = vec![0_u8; 1024];
            let ptr = unsafe {
                ffi::mjb_makeBatch(
                    model.ptr,
                    nsim as c_int,
                    &raw const cfg,
                    err_buf.as_mut_ptr().cast::<c_char>(),
                    err_buf.len() as c_int,
                )
            };
            if ptr.is_null() {
                let end = err_buf
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(err_buf.len());
                let msg = String::from_utf8_lossy(&err_buf[..end]).into_owned();
                return Err(OracleError::CompileFailed(msg));
            }
            Ok(Self { ptr })
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (model, nsim, nthread, persistent);
            Err(OracleError::LibraryNotBuilt)
        }
    }

    /// Number of simulations (`mjb_nsim`).
    #[must_use]
    pub fn nsim(&self) -> usize {
        #[cfg(has_c_oracle)]
        {
            unsafe { ffi::mjb_nsim(self.ptr) as usize }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    /// Number of threads (`mjb_nthread`).
    #[must_use]
    pub fn nthread(&self) -> usize {
        #[cfg(has_c_oracle)]
        {
            unsafe { ffi::mjb_nthread(self.ptr) as usize }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    /// Persistent flag (`mjb_persistent`).
    #[must_use]
    pub fn persistent(&self) -> bool {
        #[cfg(has_c_oracle)]
        {
            unsafe { ffi::mjb_persistent(self.ptr) != 0 }
        }
        #[cfg(not(has_c_oracle))]
        {
            false
        }
    }

    /// State row scalar length (`mjb_nstate`).
    #[must_use]
    pub fn nstate(&self) -> usize {
        #[cfg(has_c_oracle)]
        {
            unsafe { ffi::mjb_nstate(self.ptr) as usize }
        }
        #[cfg(not(has_c_oracle))]
        {
            0
        }
    }

    /// Borrow flat `(nsim, nstate)` state buffer (`mjb_state`).
    #[must_use]
    pub fn state(&mut self) -> &[f64] {
        #[cfg(has_c_oracle)]
        {
            let len = self.nsim() * self.nstate();
            if len == 0 {
                return &[];
            }
            unsafe { std::slice::from_raw_parts(ffi::mjb_state(self.ptr), len) }
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    /// Mutably borrow flat `(nsim, nstate)` state buffer (`mjb_state`).
    #[must_use]
    pub fn state_mut(&mut self) -> &mut [f64] {
        #[cfg(has_c_oracle)]
        {
            let len = self.nsim() * self.nstate();
            if len == 0 {
                return &mut [];
            }
            unsafe { std::slice::from_raw_parts_mut(ffi::mjb_state(self.ptr), len) }
        }
        #[cfg(not(has_c_oracle))]
        {
            &mut []
        }
    }

    /// Per-simulation status (`mjb_status`).
    #[must_use]
    pub fn status(&self) -> &[i32] {
        #[cfg(has_c_oracle)]
        {
            let len = self.nsim();
            unsafe { std::slice::from_raw_parts(ffi::mjb_status(self.ptr), len) }
        }
        #[cfg(not(has_c_oracle))]
        {
            &[]
        }
    }

    /// Per-simulation error message (`mjb_error`).
    #[must_use]
    pub fn error(&self, sim: usize) -> String {
        #[cfg(has_c_oracle)]
        {
            let p = unsafe { ffi::mjb_error(self.ptr, sim as c_int) };
            if p.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = sim;
            String::new()
        }
    }

    /// Register an `f64` `mjData` output field and return its `(row_len, flat_slice)` (`mjb_output`).
    #[must_use]
    pub fn output_f64(&mut self, name: &str) -> Option<(usize, &[f64])> {
        #[cfg(has_c_oracle)]
        {
            let cname = CString::new(name).ok()?;
            let mut sz: c_int = 0;
            let mut esz: c_int = 0;
            let ptr =
                unsafe { ffi::mjb_output(self.ptr, cname.as_ptr(), &raw mut sz, &raw mut esz) };
            if ptr.is_null() || esz != 8 {
                return None;
            }
            let row = sz as usize;
            let total = row * self.nsim();
            let slice = if total == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.cast::<f64>(), total) }
            };
            Some((row, slice))
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = name;
            None
        }
    }

    /// Register an `i32` `mjData` output field and return its `(row_len, flat_slice)` (`mjb_output`).
    #[must_use]
    pub fn output_i32(&mut self, name: &str) -> Option<(usize, &[i32])> {
        #[cfg(has_c_oracle)]
        {
            let cname = CString::new(name).ok()?;
            let mut sz: c_int = 0;
            let mut esz: c_int = 0;
            let ptr =
                unsafe { ffi::mjb_output(self.ptr, cname.as_ptr(), &raw mut sz, &raw mut esz) };
            if ptr.is_null() || esz != 4 {
                return None;
            }
            let row = sz as usize;
            let total = row * self.nsim();
            let slice = if total == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.cast::<i32>(), total) }
            };
            Some((row, slice))
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = name;
            None
        }
    }

    /// Expand an `f64` `mjModel` / `opt.*` field and return mutable `(row_len, flat_slice)` (`mjb_expand`).
    #[must_use]
    pub fn expand_f64_mut(&mut self, name: &str) -> Option<(usize, &mut [f64])> {
        #[cfg(has_c_oracle)]
        {
            let cname = CString::new(name).ok()?;
            let mut sz: c_int = 0;
            let mut esz: c_int = 0;
            let ptr =
                unsafe { ffi::mjb_expand(self.ptr, cname.as_ptr(), &raw mut sz, &raw mut esz) };
            if ptr.is_null() || esz != 8 {
                return None;
            }
            let row = sz as usize;
            let total = row * self.nsim();
            let slice = if total == 0 {
                &mut []
            } else {
                unsafe { std::slice::from_raw_parts_mut(ptr.cast::<f64>(), total) }
            };
            Some((row, slice))
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = name;
            None
        }
    }

    /// Read an already-expanded `f64` `mjModel` field without expanding it (`mjb_expanded`).
    #[must_use]
    pub fn expanded_f64(&mut self, name: &str) -> Option<(usize, &[f64])> {
        #[cfg(has_c_oracle)]
        {
            let cname = CString::new(name).ok()?;
            let mut sz: c_int = 0;
            let mut esz: c_int = 0;
            let ptr =
                unsafe { ffi::mjb_expanded(self.ptr, cname.as_ptr(), &raw mut sz, &raw mut esz) };
            if ptr.is_null() || esz != 8 {
                return None;
            }
            let row = sz as usize;
            let total = row * self.nsim();
            let slice = if total == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.cast::<f64>(), total) }
            };
            Some((row, slice))
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = name;
            None
        }
    }

    /// Advance simulations by `nstep` steps (`mjb_step`).
    pub fn step(&mut self, ids: Option<&[i32]>, nstep: i32, stage: i32) -> i32 {
        #[cfg(has_c_oracle)]
        {
            let (ptr, nid) = match ids {
                Some(s) => (s.as_ptr(), s.len() as c_int),
                None => (core::ptr::null(), 0),
            };
            unsafe { ffi::mjb_step(self.ptr, ptr, nid, nstep, stage) }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (ids, nstep, stage);
            0
        }
    }

    /// Forward stages (`mjb_forward`).
    pub fn forward(&mut self, ids: Option<&[i32]>, stage: i32) -> i32 {
        #[cfg(has_c_oracle)]
        {
            let (ptr, nid) = match ids {
                Some(s) => (s.as_ptr(), s.len() as c_int),
                None => (core::ptr::null(), 0),
            };
            unsafe { ffi::mjb_forward(self.ptr, ptr, nid, stage) }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (ids, stage);
            0
        }
    }

    /// Reset simulations (`mjb_reset`).
    pub fn reset(&mut self, ids: Option<&[i32]>, keys: Option<&[i32]>, stage: i32) -> i32 {
        #[cfg(has_c_oracle)]
        {
            let (ptr, nid) = match ids {
                Some(s) => (s.as_ptr(), s.len() as c_int),
                None => (core::ptr::null(), 0),
            };
            let kptr = keys.map_or(core::ptr::null(), <[i32]>::as_ptr);
            unsafe { ffi::mjb_reset(self.ptr, ptr, nid, kptr, stage) }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (ids, keys, stage);
            0
        }
    }

    /// Recompute `mj_setConst` (`mjb_setConst`).
    pub fn set_const(&mut self, ids: Option<&[i32]>) -> i32 {
        #[cfg(has_c_oracle)]
        {
            let (ptr, nid) = match ids {
                Some(s) => (s.as_ptr(), s.len() as c_int),
                None => (core::ptr::null(), 0),
            };
            unsafe { ffi::mjb_setConst(self.ptr, ptr, nid) }
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = ids;
            0
        }
    }

    /// Run `mjb_rollout` recording an optional `f64` field (`field_name`, `field_buf`) and an
    /// optional state slice (`state_spec`, `state_buf`).
    ///
    /// # Panics
    /// Panics if a provided `field_rec` name contains an interior NUL byte.
    pub fn rollout_f64(
        &mut self,
        ids: Option<&[i32]>,
        nstep: i32,
        control: Option<(&[f64], StateSpec)>,
        field_rec: Option<(&str, &mut [f64])>,
        state_rec: Option<(StateSpec, &mut [f64])>,
    ) -> i32 {
        #[cfg(has_c_oracle)]
        {
            let (id_ptr, nid) = match ids {
                Some(s) => (s.as_ptr(), s.len() as c_int),
                None => (core::ptr::null(), 0),
            };
            let (ctrl_ptr, ctrl_spec) = match control {
                Some((buf, spec)) => (buf.as_ptr(), spec.bits() as c_int),
                None => (core::ptr::null(), 0),
            };
            let mut c_names: Vec<CString> = Vec::new();
            let mut recs: Vec<ffi::mjBatchRecord> = Vec::new();
            if let Some((fname, buf)) = field_rec {
                let cname = CString::new(fname).expect("valid C field name");
                let ptr = cname.as_ptr();
                c_names.push(cname);
                recs.push(ffi::mjBatchRecord {
                    field: ptr,
                    spec: 0,
                    buf: buf.as_mut_ptr().cast::<c_void>(),
                });
            }
            if let Some((spec, buf)) = state_rec {
                recs.push(ffi::mjBatchRecord {
                    field: core::ptr::null(),
                    spec: spec.bits() as c_int,
                    buf: buf.as_mut_ptr().cast::<c_void>(),
                });
            }
            let rec_ptr = if recs.is_empty() {
                core::ptr::null()
            } else {
                recs.as_ptr()
            };
            let nfail = unsafe {
                ffi::mjb_rollout(
                    self.ptr,
                    id_ptr,
                    nid,
                    nstep,
                    ctrl_ptr,
                    ctrl_spec,
                    rec_ptr,
                    recs.len() as c_int,
                )
            };
            drop(c_names);
            nfail
        }
        #[cfg(not(has_c_oracle))]
        {
            let _ = (ids, nstep, control, field_rec, state_rec);
            0
        }
    }
}

impl Drop for OracleBatch {
    fn drop(&mut self) {
        #[cfg(has_c_oracle)]
        unsafe {
            ffi::mjb_deleteBatch(self.ptr);
        }
    }
}
